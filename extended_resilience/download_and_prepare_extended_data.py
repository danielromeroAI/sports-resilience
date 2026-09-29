"""Download and prepare MLB (2023, 2024) and NHL (2023-24, 2024-25) regular-season data.

MLB: the StatsAPI schedule with line scores gives runs by inning. NHL: the gamecenter
landing endpoint gives goals by period. Raw responses are cached in raw/; the processed
files processed/baseball_cumulative_states.csv and processed/hockey_cumulative_states.csv
(one row per team per game, with the score state and deficit at every checkpoint) are
what code/resilience_framework.py reads.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"
FIG_DIR = BASE_DIR / "figures"

MLB_SEASONS = [2023, 2024]
NHL_SEASONS = ["20232024", "20242025"]
NHL_SEASON_STARTS = {"20232024": "2023-10-01", "20242025": "2024-10-01"}
NHL_SEASON_ENDS = {"20232024": "2024-07-01", "20242025": "2025-07-01"}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "sports-resilience research script"})


def ensure_dirs():
    for path in [BASE_DIR, RAW_DIR, PROCESSED_DIR, FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str, params=None, sleep: float = 0.0):
    if sleep:
        time.sleep(sleep)
    resp = SESSION.get(url, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


def fetch_bytes(url: str):
    resp = SESSION.get(url, timeout=120)
    resp.raise_for_status()
    return resp.content


def classify_state(team_score: int, opp_score: int) -> str:
    if team_score < opp_score:
        return "LOSING"
    if team_score > opp_score:
        return "WINNING"
    return "TIED"


def determine_result(team_score: int, opp_score: int) -> str:
    if team_score > opp_score:
        return "WIN"
    if team_score < opp_score:
        return "LOSS"
    return "TIE"


def download_mlb_schedule(season: int) -> dict:
    cache_path = RAW_DIR / f"mlb_schedule_{season}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    params = {
        "sportId": 1,
        "season": season,
        "gameType": "R",
        "hydrate": "linescore,team",
    }
    data = fetch_json("https://statsapi.mlb.com/api/v1/schedule", params=params)
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def build_baseball_dataset() -> pd.DataFrame:
    records = []
    for season in MLB_SEASONS:
        data = download_mlb_schedule(season)
        for date_block in data.get("dates", []):
            for game in date_block.get("games", []):
                # "Completed Early" is an official result shortened by weather. Suspended games that
                # were resumed appear on both dates with identical line scores; the analysis keeps one.
                if game.get("status", {}).get("detailedState") not in ("Final", "Completed Early"):
                    continue

                linescore = game.get("linescore") or {}
                innings = linescore.get("innings") or []
                if len(innings) < 6:
                    continue

                home_team = game.get("teams", {}).get("home", {}).get("team", {})
                away_team = game.get("teams", {}).get("away", {}).get("team", {})
                home_runs = int(game.get("teams", {}).get("home", {}).get("score", 0) or 0)
                away_runs = int(game.get("teams", {}).get("away", {}).get("score", 0) or 0)
                game_id = int(game["gamePk"])

                home_cum = []
                away_cum = []
                h_total = 0
                a_total = 0
                for inning in innings[:9]:
                    h_total += int((inning.get("home") or {}).get("runs", 0) or 0)
                    a_total += int((inning.get("away") or {}).get("runs", 0) or 0)
                    home_cum.append(h_total)
                    away_cum.append(a_total)

                for perspective in ("home", "away"):
                    is_home = int(perspective == "home")
                    team_name = home_team.get("name") if is_home else away_team.get("name")
                    opp_name = away_team.get("name") if is_home else home_team.get("name")
                    tm_cum = home_cum if is_home else away_cum
                    op_cum = away_cum if is_home else home_cum
                    tm_final = home_runs if is_home else away_runs
                    op_final = away_runs if is_home else home_runs

                    rec = {
                        "sport": "baseball",
                        "season": season,
                        "game_id": game_id,
                        "game_date": date_block.get("date"),
                        "team": team_name,
                        "opponent": opp_name,
                        "home_away": is_home,
                        "final_team_score": tm_final,
                        "final_opp_score": op_final,
                        "ft_result": determine_result(tm_final, op_final),
                    }
                    for inning_idx in range(1, len(tm_cum) + 1):
                        tm_score = int(tm_cum[inning_idx - 1])
                        op_score = int(op_cum[inning_idx - 1])
                        rec[f"state_I{inning_idx}"] = classify_state(tm_score, op_score)
                        rec[f"deficit_I{inning_idx}"] = max(0, op_score - tm_score)
                    records.append(rec)

    df = pd.DataFrame(records).sort_values(["season", "game_date", "game_id", "team"]).reset_index(drop=True)
    df.to_csv(PROCESSED_DIR / "baseball_cumulative_states.csv", index=False)
    return df


def download_nhl_schedule(season: str) -> list[dict]:
    cache_path = RAW_DIR / f"nhl_schedule_{season}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    all_games = []
    seen_ids = set()
    next_date = NHL_SEASON_STARTS[season]
    season_end = NHL_SEASON_ENDS[season]

    while next_date and next_date < season_end:
        payload = fetch_json(f"https://api-web.nhle.com/v1/schedule/{next_date}")
        for week in payload.get("gameWeek", []):
            for game in week.get("games", []):
                if str(game.get("season")) != season:
                    continue
                gid = int(game.get("id", 0) or 0)
                if gid and gid not in seen_ids:
                    all_games.append(game)
                    seen_ids.add(gid)
        candidate = payload.get("nextStartDate")
        if not candidate or candidate == next_date:
            break
        next_date = candidate

    cache_path.write_text(json.dumps(all_games, indent=2), encoding="utf-8")
    return all_games


def download_nhl_landing(game_id: int) -> dict:
    cache_path = RAW_DIR / f"nhl_game_{game_id}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    data = fetch_json(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/landing")
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def period_scores_from_landing(landing: dict) -> tuple[list[int], list[int]]:
    by_period = landing.get("summary", {}).get("scoring", [])
    away_abbrev = landing.get("awayTeam", {}).get("abbrev")
    home_abbrev = landing.get("homeTeam", {}).get("abbrev")
    away_periods = []
    home_periods = []
    for period in by_period[:3]:
        away_goals = 0
        home_goals = 0
        for goal in period.get("goals", []):
            team_abbrev = goal.get("teamAbbrev", {}).get("default")
            if team_abbrev == away_abbrev:
                away_goals += 1
            elif team_abbrev == home_abbrev:
                home_goals += 1
        away_periods.append(away_goals)
        home_periods.append(home_goals)
    return away_periods, home_periods


def build_hockey_dataset() -> pd.DataFrame:
    records = []
    for season in NHL_SEASONS:
        schedule = download_nhl_schedule(season)
        for game_stub in schedule:
            game_id = int(game_stub.get("id", 0) or 0)
            if not game_id:
                continue
            game_state = game_stub.get("gameState") or game_stub.get("gameScheduleState")
            if game_state not in {"OFF", "FINAL", "OVER"}:
                continue
            if int(game_stub.get("gameType", 0) or 0) != 2:
                continue
            landing = download_nhl_landing(game_id)
            away_team = landing.get("awayTeam", {})
            home_team = landing.get("homeTeam", {})
            away_periods, home_periods = period_scores_from_landing(landing)
            if len(away_periods) < 3:
                continue

            away_cum = list(np.cumsum(away_periods[:3]))
            home_cum = list(np.cumsum(home_periods[:3]))
            away_score = int(away_team.get("score", 0) or 0)
            home_score = int(home_team.get("score", 0) or 0)

            for perspective in ("home", "away"):
                is_home = int(perspective == "home")
                team_abbrev = home_team.get("abbrev") if is_home else away_team.get("abbrev")
                opp_abbrev = away_team.get("abbrev") if is_home else home_team.get("abbrev")
                tm_cum = home_cum if is_home else away_cum
                op_cum = away_cum if is_home else home_cum
                tm_final = home_score if is_home else away_score
                op_final = away_score if is_home else home_score

                rec = {
                    "sport": "hockey",
                    "season": season,
                    "game_id": game_id,
                    "game_date": landing.get("gameDate"),
                    "team": team_abbrev,
                    "opponent": opp_abbrev,
                    "home_away": is_home,
                    "final_team_score": tm_final,
                    "final_opp_score": op_final,
                    "ft_result": determine_result(tm_final, op_final),
                }
                for period_idx in range(1, 4):
                    tm_score = int(tm_cum[period_idx - 1])
                    op_score = int(op_cum[period_idx - 1])
                    rec[f"state_P{period_idx}"] = classify_state(tm_score, op_score)
                    rec[f"deficit_P{period_idx}"] = max(0, op_score - tm_score)
                records.append(rec)

    df = pd.DataFrame(records).sort_values(["season", "game_date", "game_id", "team"]).reset_index(drop=True)
    df.to_csv(PROCESSED_DIR / "hockey_cumulative_states.csv", index=False)
    return df


def build_summary(baseball: pd.DataFrame, hockey: pd.DataFrame):
    summary = pd.DataFrame(
        [
            {"sport": "baseball", "observations": len(baseball), "games_or_matches": len(baseball) // 2, "seasons": ",".join(map(str, MLB_SEASONS))},
            {"sport": "hockey", "observations": len(hockey), "games_or_matches": len(hockey) // 2, "seasons": ",".join(NHL_SEASONS)},
        ]
    )
    summary.to_csv(PROCESSED_DIR / "dataset_summary.csv", index=False)


def main():
    ensure_dirs()
    print("Preparing baseball data...")
    baseball = build_baseball_dataset()
    print(f"Baseball rows: {len(baseball):,}")
    print("Preparing hockey data...")
    hockey = build_hockey_dataset()
    print(f"Hockey rows: {len(hockey):,}")
    build_summary(baseball, hockey)
    print("Saved processed datasets in", PROCESSED_DIR)


if __name__ == "__main__":
    main()
