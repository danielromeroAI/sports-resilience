"""Download NBA regular-season data (2020-21 to 2023-24) with nba_api.

1. LeagueGameFinder: season game logs, used for pregame win percentage and point
   differential (cached as nba_cache/gamelog_<season>.json).
2. ScoreboardV2: quarter-by-quarter scores, one call per game date
   (cached as nba_cache/sb_<date>.json).
3. LeagueDashTeamClutch: team clutch net rating per season
   (cached as nba_cache/clutch_advanced.json).

Writes nba_resilience_full.csv (one row per team per game). Responses are cached, so the
script can be stopped and restarted. stats.nba.com rate-limits heavily: an empty
response usually means "slow down", so the script waits and retries.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import leaguedashteamclutch, leaguegamefinder, scoreboardv2

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
CACHE = HERE / "nba_cache"
CACHE.mkdir(exist_ok=True)
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24"]
DELAY = 1.5              # seconds between calls
RATE_LIMIT_SLEEP = 90    # seconds to wait after an empty response
API_TIMEOUT = 20


def safe_int(val):
    try:
        v = int(val)
        return v if v > 0 else 0
    except (TypeError, ValueError):
        return 0


def ht_state(tm, op):
    return "LOSING" if tm < op else ("WINNING" if tm > op else "DRAWING")


def game_logs():
    frames = []
    for season in SEASONS:
        cf = CACHE / f"gamelog_{season}.json"
        if cf.exists():
            gl = pd.read_json(cf)
        else:
            for attempt in range(3):
                try:
                    gl = leaguegamefinder.LeagueGameFinder(
                        season_nullable=season, season_type_nullable="Regular Season",
                        league_id_nullable="00", timeout=API_TIMEOUT).get_data_frames()[0]
                    gl.to_json(cf, orient="records", date_format="iso")
                    time.sleep(DELAY)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5)
        print(f"{season}: {gl['GAME_ID'].nunique()} games")
        gl["SEASON"] = season
        frames.append(gl)
    gl = pd.concat(frames, ignore_index=True)
    gl["GAME_ID"] = gl["GAME_ID"].astype(str).str.zfill(10)
    gl["TEAM_ID"] = gl["TEAM_ID"].astype(str)
    gl["GAME_DATE"] = pd.to_datetime(gl["GAME_DATE"])
    gl = gl.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)
    # win percentage before each game, within the season
    gl["IS_WIN"] = (gl["WL"] == "W").astype(int)
    wins_before = gl.groupby(["TEAM_ID", "SEASON"])["IS_WIN"].transform(lambda x: x.shift(1).cumsum().fillna(0))
    games_before = gl.groupby(["TEAM_ID", "SEASON"]).cumcount()
    gl["WIN_PCT"] = np.where(games_before > 0, wins_before / games_before.replace(0, 1), np.nan)
    return gl


def scoreboard(date_str):
    """Line scores for every game on one date, from the cache or the API."""
    cf = CACHE / f"sb_{date_str}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    for attempt in range(5):
        try:
            sb = scoreboardv2.ScoreboardV2(game_date=date_str, league_id="00", day_offset=0, timeout=API_TIMEOUT)
            rows = sb.line_score.get_data_frame().to_dict(orient="records")
        except Exception:
            rows = []
            time.sleep(10 * (attempt + 1))
            continue
        if not rows and attempt < 4:
            print(f"{date_str}: empty response, waiting {RATE_LIMIT_SLEEP}s")
            time.sleep(RATE_LIMIT_SLEEP)
            continue
        cf.write_text(json.dumps(rows))
        time.sleep(DELAY)
        return rows
    print(f"{date_str}: skipped after 5 attempts")
    return []


def clutch():
    """Team clutch net rating (last five minutes, margin within five points) for each season."""
    cf = CACHE / "clutch_advanced.json"
    if cf.exists():
        return
    out = {}
    for season in SEASONS:
        df = leaguedashteamclutch.LeagueDashTeamClutch(
            season=season, season_type_all_star="Regular Season",
            measure_type_detailed_defense="Advanced", clutch_time="Last 5 Minutes",
            ahead_behind="Ahead or Behind", point_diff=5, timeout=API_TIMEOUT).get_data_frames()[0]
        out[season] = df[["TEAM_ID", "TEAM_NAME", "GP", "W_PCT", "NET_RATING"]].to_dict(orient="records")
        time.sleep(DELAY)
    cf.write_text(json.dumps(out))


def main():
    gl = game_logs()
    meta = gl.set_index(["GAME_ID", "TEAM_ID"])[["SEASON", "WIN_PCT"]].to_dict(orient="index")
    dates = sorted(gl["GAME_DATE"].dt.strftime("%Y-%m-%d").unique())
    print(f"{len(dates)} game dates")
    rows = []
    for i, d in enumerate(dates, 1):
        rows.extend(scoreboard(d))
        if i % 100 == 0:
            print(f"{i}/{len(dates)} dates")
    ls = pd.DataFrame(rows)
    ls["GAME_ID"] = ls["GAME_ID"].astype(str).str.zfill(10)
    ls["TEAM_ID"] = ls["TEAM_ID"].astype(str)

    records = []
    for gid, grp in ls.groupby("GAME_ID"):
        grp = grp.sort_values("GAME_SEQUENCE").reset_index(drop=True)
        if len(grp) < 2:
            continue
        away, home = grp.iloc[0], grp.iloc[1]          # GAME_SEQUENCE 1 is the visiting team
        ht = {"h": safe_int(home.get("PTS_QTR1")) + safe_int(home.get("PTS_QTR2")),
              "a": safe_int(away.get("PTS_QTR1")) + safe_int(away.get("PTS_QTR2"))}
        ft = {"h": safe_int(home.get("PTS")), "a": safe_int(away.get("PTS"))}
        if ft["h"] == 0 and ft["a"] == 0:
            continue
        for side, other in (("h", "a"), ("a", "h")):
            tm, op = (home, away) if side == "h" else (away, home)
            tm_meta = meta.get((gid, str(tm["TEAM_ID"])), {})
            op_meta = meta.get((gid, str(op["TEAM_ID"])), {})
            records.append({
                "game_id": gid, "season": tm_meta.get("SEASON", ""),
                "game_date": str(tm.get("GAME_DATE_EST", ""))[:10],
                "team": str(tm.get("TEAM_ABBREVIATION", "")), "opponent": str(op.get("TEAM_ABBREVIATION", "")),
                "home_away": int(side == "h"),
                "team_win_pct": tm_meta.get("WIN_PCT", np.nan), "opp_win_pct": op_meta.get("WIN_PCT", np.nan),
                "ht_team": ht[side], "ht_opp": ht[other], "state_HT": ht_state(ht[side], ht[other]),
                "deficit_at_HT": max(0, ht[other] - ht[side]),
                "ft_team": ft[side], "ft_opp": ft[other],
                "ft_result": "WIN" if ft[side] > ft[other] else "LOSS",
            })
    df = pd.DataFrame(records)
    df.to_csv(HERE / "nba_resilience_full.csv", index=False)
    clutch()
    print(f"{len(df) // 2} games written to nba_resilience_full.csv")


if __name__ == "__main__":
    main()
