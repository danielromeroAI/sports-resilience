"""Download Premier League and La Liga results (2019/20 to 2023/24) from openfootball/football.json.

The analysis takes soccer data from Football-Data.co.uk (download_football_data.py); this
second source is used only to cross-check half-time and full-time scores. Responses are
cached in ob_cache/. Writes soccer_resilience_full.csv (one row per team per match), with
pre-match league position from a rolling table of points, goal difference and goals scored.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE / "ob_cache"
CACHE.mkdir(exist_ok=True)
BASE = "https://raw.githubusercontent.com/openfootball/football.json/master"
SEASONS = [("2019-20", "2019/20"), ("2020-21", "2020/21"), ("2021-22", "2021/22"),
           ("2022-23", "2022/23"), ("2023-24", "2023/24")]
LEAGUES = [("en.1", "Premier League"), ("es.1", "La Liga")]


def get_json(url, cache_file):
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    r = requests.get(url, headers={"User-Agent": "sports-resilience research script"}, timeout=20)
    r.raise_for_status()
    data = r.json()
    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.3)
    return data


def rolling_positions(matches):
    """League position of both teams before each match (index -> {team: position})."""
    pts, gd, gf = Counter(), Counter(), Counter()
    positions = {}
    for i, m in enumerate(matches):
        h, a = m["team1"], m["team2"]
        ft = m["score"].get("ft", [None, None])
        if None in ft:
            continue
        hg, ag = int(ft[0]), int(ft[1])
        teams = set(pts) | {h, a}
        ranked = sorted(teams, key=lambda t: (-pts[t], -gd[t], -gf[t], t))   # ties broken by name
        pos = {t: ranked.index(t) + 1 for t in ranked}
        positions[i] = {h: pos[h], a: pos[a]}
        ph, pa = (3, 0) if hg > ag else ((0, 3) if hg < ag else (1, 1))
        pts[h] += ph
        pts[a] += pa
        gd[h] += hg - ag
        gd[a] += ag - hg
        gf[h] += hg
        gf[a] += ag
    return positions


def state(tm, op):
    return "LOSING" if tm < op else ("WINNING" if tm > op else "DRAWING")


def main():
    records = []
    for slug, label in SEASONS:
        for code, league in LEAGUES:
            try:
                data = get_json(f"{BASE}/{slug}/{code}.json", CACHE / f"{slug}_{code}.json")
            except Exception as e:
                print(f"skipped {league} {label}: {e}")
                continue
            matches = data.get("matches", [])
            positions = rolling_positions(matches)
            n = 0
            for i, m in enumerate(matches):
                ft, ht = m["score"].get("ft"), m["score"].get("ht")
                if not ft or None in ft:
                    continue                       # not played
                score_ft = {"h": int(ft[0]), "a": int(ft[1])}
                score_ht = {"h": int(ht[0]), "a": int(ht[1])} if ht else None
                pos = positions.get(i, {})
                for side, other in (("h", "a"), ("a", "h")):
                    team = m["team1"] if side == "h" else m["team2"]
                    opp = m["team2"] if side == "h" else m["team1"]
                    tf, of = score_ft[side], score_ft[other]
                    th = score_ht[side] if score_ht else None
                    oh = score_ht[other] if score_ht else None
                    deficit_ht = max(0, oh - th) if score_ht else None
                    records.append({
                        "match_index": i, "league": league, "season": label, "perspective": side,
                        "team": team, "opponent": opp, "home_away": int(side == "h"),
                        "team_position": pos.get(team, np.nan), "opponent_position": pos.get(opp, np.nan),
                        "ht_team": th, "ht_opp": oh, "state_HT": state(th, oh) if score_ht else None,
                        "deficit_at_HT": deficit_ht,
                        "ft_team": tf, "ft_opp": of,
                        "ft_result": "WIN" if tf > of else ("DRAW" if tf == of else "LOSS"),
                        "max_deficit": max(deficit_ht, max(0, of - tf)) if score_ht else max(0, of - tf),
                    })
                    n += 1
            print(f"{league} {label}: {n // 2} matches")
    pd.DataFrame(records).to_csv(HERE / "soccer_resilience_full.csv", index=False)


if __name__ == "__main__":
    main()
