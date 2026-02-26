"""
download_openfootball.py
------------------------
Downloads match data (HT + FT scores) from openfootball/football.json on GitHub.
Covers English Premier League and Spanish La Liga, seasons 2019/20 – 2023/24.

Outputs (saved to current folder):
  soccer_resilience_full.csv        — all 7,600 team-match observations
  soccer_resilience_model_data.csv  — teams LOSING at half-time + resilience label

No API key required. Cached in ob_cache/ to avoid re-downloading.
"""

import json, time
from pathlib import Path
from collections import Counter
import requests
import numpy as np
import pandas as pd

# ── Config ─────────────────────────────────────────────────────────────────────
SEASONS = [
    ("2019-20", "2019/20"),
    ("2020-21", "2020/21"),
    ("2021-22", "2021/22"),
    ("2022-23", "2022/23"),
    ("2023-24", "2023/24"),
]
LEAGUES = [
    ("en.1", "Premier League"),
    ("es.1", "La Liga"),
]
BASE    = "https://raw.githubusercontent.com/openfootball/football.json/master"
CACHE   = Path("ob_cache"); CACHE.mkdir(exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (academic research)"}

# ── HTTP helper ────────────────────────────────────────────────────────────────
def get_json(url: str, cache_file: Path) -> dict:
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    data = r.json()
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    time.sleep(0.3)
    return data

# ── Rolling league standings ───────────────────────────────────────────────────
def compute_rolling_positions(matches_sorted: list) -> dict:
    """
    Returns {match_index: {home_team: pos, away_team: pos}}
    Position = rank BEFORE the match (rolling cumulative standings).
    """
    pts, gd, gf = Counter(), Counter(), Counter()
    positions = {}

    for i, m in enumerate(matches_sorted):
        h, a   = m["team1"], m["team2"]
        ft     = m["score"].get("ft", [None, None])
        if None in ft:
            continue
        hg, ag = int(ft[0]), int(ft[1])

        all_teams = set(pts.keys()) | {h, a}
        ranked    = sorted(all_teams, key=lambda t: (-pts[t], -gd[t], -gf[t]))
        pos_map   = {t: ranked.index(t) + 1 for t in ranked}
        for t in (h, a):
            if t not in pos_map:
                pos_map[t] = len(all_teams)
        positions[i] = {h: pos_map[h], a: pos_map[a]}

        if   hg > ag: pts_h, pts_a = 3, 0
        elif hg < ag: pts_h, pts_a = 0, 3
        else:         pts_h = pts_a = 1
        pts[h] += pts_h;  pts[a]  += pts_a
        gd[h]  += hg - ag; gd[a]  += ag - hg
        gf[h]  += hg;      gf[a]  += ag

    return positions

# ── State helper ───────────────────────────────────────────────────────────────
def state(tm_score, op_score):
    d = tm_score - op_score
    return "LOSING" if d < 0 else ("WINNING" if d > 0 else "DRAWING")

# ── Main loop ──────────────────────────────────────────────────────────────────
all_records = []

for (season_slug, season_label) in SEASONS:
    for (league_code, league_name) in LEAGUES:
        url        = f"{BASE}/{season_slug}/{league_code}.json"
        cache_file = CACHE / f"{season_slug}_{league_code}.json"

        try:
            data = get_json(url, cache_file)
        except Exception as e:
            print(f"  SKIP {league_name} {season_label}: {e}")
            continue

        matches   = data.get("matches", [])
        positions = compute_rolling_positions(matches)

        n_added = 0
        for i, m in enumerate(matches):
            ft_raw = m["score"].get("ft")
            ht_raw = m["score"].get("ht")

            if not ft_raw or None in ft_raw:
                continue            # skip unplayed / postponed

            h_team = m["team1"]
            a_team = m["team2"]
            h_ft   = int(ft_raw[0]);  a_ft = int(ft_raw[1])
            h_ht   = int(ht_raw[0]) if ht_raw else None
            a_ht   = int(ht_raw[1]) if ht_raw else None

            pos_map = positions.get(i, {})

            for persp, opp in [("h", "a"), ("a", "h")]:
                tm_name  = h_team if persp == "h" else a_team
                op_name  = a_team if persp == "h" else h_team

                tm_ft2   = h_ft if persp == "h" else a_ft
                op_ft2   = a_ft if persp == "h" else h_ft

                ft_state = state(tm_ft2, op_ft2)
                ft_result = ("WIN"  if tm_ft2 > op_ft2 else
                             "DRAW" if tm_ft2 == op_ft2 else "LOSS")

                # HT-based variables (only if HT data present)
                if h_ht is not None:
                    tm_ht = h_ht if persp == "h" else a_ht
                    op_ht = a_ht if persp == "h" else h_ht
                    ht_state_val    = state(tm_ht, op_ht)
                    deficit_at_ht   = max(0, op_ht - tm_ht)
                else:
                    tm_ht = op_ht = None
                    ht_state_val  = None
                    deficit_at_ht = None

                # Best proxy for max_deficit: max of HT and FT deficits
                ft_deficit = max(0, op_ft2 - tm_ft2)
                if deficit_at_ht is not None:
                    max_deficit = max(deficit_at_ht, ft_deficit)
                else:
                    max_deficit = ft_deficit

                all_records.append({
                    "match_index":       i,
                    "league":            league_name,
                    "season":            season_label,
                    "perspective":       persp,
                    "team":              tm_name,
                    "opponent":          op_name,
                    "home_away":         1 if persp == "h" else 0,
                    "team_position":     pos_map.get(tm_name, np.nan),
                    "opponent_position": pos_map.get(op_name, np.nan),
                    # HT checkpoint
                    "ht_team":           tm_ht,
                    "ht_opp":            op_ht,
                    "state_HT":          ht_state_val,
                    "deficit_at_HT":     deficit_at_ht,
                    # FT
                    "ft_team":           tm_ft2,
                    "ft_opp":            op_ft2,
                    "ft_result":         ft_result,
                    # Derived
                    "max_deficit":       max_deficit,
                })
                n_added += 1

        print(f"  {league_name} {season_label}: {n_added//2} matches, "
              f"{n_added} observations")

# ── Save full dataset ──────────────────────────────────────────────────────────
df = pd.DataFrame(all_records)
df.to_csv("soccer_resilience_full.csv", index=False)

# ── Model dataset: teams LOSING at half-time ──────────────────────────────────
# Core resilience question: given the team was behind at the break,
# did they recover to draw or win?
df_risk = df[
    (df["state_HT"] == "LOSING") &
    (df["deficit_at_HT"].notna())
].copy()
df_risk["resilient"] = df_risk["ft_result"].isin(["WIN", "DRAW"]).astype(int)
df_risk.to_csv("soccer_resilience_model_data.csv", index=False)

# ── Summary ────────────────────────────────────────────────────────────────────
n_matches = len(df) // 2
n_risk    = len(df_risk)
n_resil   = df_risk["resilient"].sum()

print()
print("=" * 58)
print("DATASET SUMMARY")
print("=" * 58)
print(f"Leagues  : Premier League & La Liga")
print(f"Seasons  : 2019/20 to 2023/24  (5 seasons)")
print(f"Matches  : {n_matches}")
print(f"Full obs : {len(df)}  (2 per match)")
print(f"  Teams LOSING at HT       : {n_risk}")
print(f"    Resilient (drew/won)   : {n_resil}  ({100*n_resil/n_risk:.1f}%)")
print(f"    Non-resilient (lost)   : {n_risk-n_resil}  ({100*(n_risk-n_resil)/n_risk:.1f}%)")
print("=" * 58)
print()
print(df_risk.groupby(["league", "resilient"]).size().unstack(fill_value=0))
print()
print("Full dataset saved   : soccer_resilience_full.csv")
print("Model dataset saved  : soccer_resilience_model_data.csv")
