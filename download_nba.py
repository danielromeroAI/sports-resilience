"""
download_nba.py
---------------
Downloads NBA Regular Season data via nba_api.
Covers 4 seasons: 2020-21 through 2023-24.

Strategy: ScoreboardV2 (one call per game DATE) returns ALL games on that date
with quarter-by-quarter scores.  ~720 API calls vs 4,770 per-game calls.

Step 1: LeagueGameFinder  — build game log + rolling win% (cached per season).
Step 2: ScoreboardV2      — fetch quarter scores per date (cached per date).

Outputs:
  nba_resilience_full.csv        — all team-game observations (2 per game)
  nba_resilience_model_data.csv  — teams LOSING at halftime + resilience label
"""

import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2

warnings.filterwarnings('ignore')

SEASONS     = ['2020-21', '2021-22', '2022-23', '2023-24']
CACHE       = Path('nba_cache'); CACHE.mkdir(exist_ok=True)
DELAY       = 1.5      # seconds between API calls
RATE_LIMIT_SLEEP = 90  # seconds to sleep when API returns empty (rate-limit signal)
API_TIMEOUT = 20

# ── Helper ─────────────────────────────────────────────────────────────────────
def safe_int(val):
    try:
        v = int(val)
        return v if v > 0 else 0
    except:
        return 0

def ht_state(tm, op):
    return 'LOSING' if tm < op else ('WINNING' if tm > op else 'DRAWING')

# ── Step 1: Game log + rolling win% ───────────────────────────────────────────
print("=" * 58)
print("STEP 1  –  Game logs (cached per season)")
print("=" * 58)

frames = []
for season in SEASONS:
    cf = CACHE / f"gamelog_{season}.json"
    if cf.exists():
        gl = pd.read_json(cf)
        print(f"  {season}: loaded from cache ({gl['GAME_ID'].nunique()} games)")
    else:
        for attempt in range(3):
            try:
                gf = leaguegamefinder.LeagueGameFinder(
                    season_nullable=season,
                    season_type_nullable='Regular Season',
                    league_id_nullable='00',
                    timeout=API_TIMEOUT
                )
                gl = gf.get_data_frames()[0]
                gl.to_json(cf, orient='records', date_format='iso')
                time.sleep(DELAY)
                print(f"  {season}: downloaded  ({gl['GAME_ID'].nunique()} games)")
                break
            except Exception as e:
                if attempt == 2: raise
                time.sleep(5)
    gl['SEASON'] = season
    frames.append(gl)

game_log = pd.concat(frames, ignore_index=True)
game_log['GAME_ID']   = game_log['GAME_ID'].astype(str).str.zfill(10)
game_log['TEAM_ID']   = game_log['TEAM_ID'].astype(str)
game_log['GAME_DATE'] = pd.to_datetime(game_log['GAME_DATE'])
game_log.sort_values(['TEAM_ID', 'GAME_DATE'], inplace=True)
game_log.reset_index(drop=True, inplace=True)

# Rolling pre-game win% per team per season
game_log['IS_WIN']      = (game_log['WL'] == 'W').astype(int)
game_log['WINS_BEFORE'] = (game_log
    .groupby(['TEAM_ID', 'SEASON'])['IS_WIN']
    .transform(lambda x: x.shift(1).cumsum().fillna(0)))
game_log['GAMES_BEFORE'] = game_log.groupby(['TEAM_ID', 'SEASON']).cumcount()
game_log['WIN_PCT'] = np.where(
    game_log['GAMES_BEFORE'] > 0,
    game_log['WINS_BEFORE'] / game_log['GAMES_BEFORE'],
    np.nan
)
game_log['IS_HOME'] = game_log['MATCHUP'].str.contains(r' vs\. ').astype(int)

# Lookup: (GAME_ID, TEAM_ID) → {season, win_pct, is_home}
win_pct_lookup = (game_log
    .set_index(['GAME_ID', 'TEAM_ID'])
    [['SEASON', 'WIN_PCT', 'IS_HOME', 'TEAM_ABBREVIATION']]
    .to_dict(orient='index'))

# All unique game dates to fetch
unique_dates = sorted(game_log['GAME_DATE'].dt.strftime('%Y-%m-%d').unique())
print(f"\nUnique game dates : {len(unique_dates)}")

# ── Step 2: ScoreboardV2 per date ─────────────────────────────────────────────
print("\n" + "=" * 58)
print("STEP 2  –  Quarter scores via ScoreboardV2 (per date)")
print(f"  ~{len(unique_dates)} API calls  |  delay {DELAY}s  |  ETA ~{len(unique_dates)*DELAY/60:.0f} min")
print("=" * 58)

all_ls_rows = []   # all LineScore rows across all dates
skip_count  = 0

for i, date_str in enumerate(unique_dates):
    cf = CACHE / f"sb_{date_str}.json"

    if cf.exists():
        with open(cf) as f:
            ls_data = json.load(f)
    else:
        ls_data = []
        for attempt in range(5):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sb = scoreboardv2.ScoreboardV2(
                        game_date=date_str,
                        league_id='00',
                        day_offset=0,
                        timeout=API_TIMEOUT
                    )
                ls = sb.line_score.get_data_frame()
                ls_data = ls.to_dict(orient='records')
            except Exception as e:
                ls_data = []
                if attempt < 4:
                    time.sleep(10 * (attempt + 1))
                    continue

            # Empty response = rate-limit signal; wait and retry
            if len(ls_data) == 0 and attempt < 4:
                print(f"  [{i+1}/{len(unique_dates)}] {date_str}: empty response "
                      f"(attempt {attempt+1}), sleeping {RATE_LIMIT_SLEEP}s ...")
                time.sleep(RATE_LIMIT_SLEEP)
                continue

            # Got data (or exhausted retries): cache and move on
            with open(cf, 'w') as f:
                json.dump(ls_data, f)
            time.sleep(DELAY)
            break
        else:
            # All 5 attempts failed/empty — skip this date
            skip_count += 1
            print(f"  SKIP {date_str} after 5 attempts")

    all_ls_rows.extend(ls_data)

    if (i + 1) % 100 == 0:
        pct = 100 * (i + 1) / len(unique_dates)
        print(f"  [{i+1:3d}/{len(unique_dates)}]  {pct:.0f}%  |  cached dates: {len(list(CACHE.glob('sb_*.json')))}")

print(f"\n  Skipped dates : {skip_count}")

# ── Build records from LineScore rows ─────────────────────────────────────────
print("\nBuilding records...")
ls_df = pd.DataFrame(all_ls_rows)
ls_df['GAME_ID'] = ls_df['GAME_ID'].astype(str).str.zfill(10)
ls_df['TEAM_ID'] = ls_df['TEAM_ID'].astype(str)

all_records = []

for gid, grp in ls_df.groupby('GAME_ID'):
    grp = grp.sort_values('GAME_SEQUENCE').reset_index(drop=True)
    if len(grp) < 2:
        continue

    away_row = grp.iloc[0]   # GAME_SEQUENCE=1 → visiting team
    home_row = grp.iloc[1]   # GAME_SEQUENCE=2 → home team

    home_q1 = safe_int(home_row.get('PTS_QTR1'))
    home_q2 = safe_int(home_row.get('PTS_QTR2'))
    away_q1 = safe_int(away_row.get('PTS_QTR1'))
    away_q2 = safe_int(away_row.get('PTS_QTR2'))

    home_ht = home_q1 + home_q2
    away_ht = away_q1 + away_q2
    home_ft = safe_int(home_row.get('PTS'))
    away_ft = safe_int(away_row.get('PTS'))

    if home_ft == 0 and away_ft == 0:
        continue

    for persp in ('h', 'a'):
        tm_row = home_row if persp == 'h' else away_row
        op_row = away_row if persp == 'h' else home_row
        tm_id  = str(tm_row['TEAM_ID'])
        op_id  = str(op_row['TEAM_ID'])

        tm_ht = home_ht if persp == 'h' else away_ht
        op_ht = away_ht if persp == 'h' else home_ht
        tm_ft = home_ft if persp == 'h' else away_ft
        op_ft = away_ft if persp == 'h' else home_ft

        st_ht   = ht_state(tm_ht, op_ht)
        deficit = max(0, op_ht - tm_ht)
        ft_res  = 'WIN' if tm_ft > op_ft else 'LOSS'

        tm_meta = win_pct_lookup.get((gid, tm_id), {})
        op_meta = win_pct_lookup.get((gid, op_id), {})

        all_records.append({
            'game_id':       gid,
            'season':        tm_meta.get('SEASON', ''),
            'game_date':     str(tm_row.get('GAME_DATE_EST', ''))[:10],
            'team':          str(tm_row.get('TEAM_ABBREVIATION', '')),
            'opponent':      str(op_row.get('TEAM_ABBREVIATION', '')),
            'home_away':     1 if persp == 'h' else 0,
            'team_win_pct':  tm_meta.get('WIN_PCT', np.nan),
            'opp_win_pct':   op_meta.get('WIN_PCT', np.nan),
            'ht_team':       tm_ht,
            'ht_opp':        op_ht,
            'state_HT':      st_ht,
            'deficit_at_HT': deficit,
            'ft_team':       tm_ft,
            'ft_opp':        op_ft,
            'ft_result':     ft_res,
            'max_deficit':   deficit,
        })

# ── Save ───────────────────────────────────────────────────────────────────────
df = pd.DataFrame(all_records)
df.to_csv('nba_resilience_full.csv', index=False)

df_risk = df[(df['state_HT'] == 'LOSING') & (df['deficit_at_HT'].notna())].copy()
df_risk['resilient'] = (df_risk['ft_result'] == 'WIN').astype(int)
df_risk.to_csv('nba_resilience_model_data.csv', index=False)

# ── Summary ────────────────────────────────────────────────────────────────────
n_games = len(df) // 2
n_risk  = len(df_risk)
n_resil = df_risk['resilient'].sum()

print()
print("=" * 58)
print("DATASET SUMMARY  –  NBA")
print("=" * 58)
print(f"Seasons  : 2020-21 to 2023-24  (4 seasons)")
print(f"Games    : {n_games}")
print(f"Full obs : {len(df)}  (2 per game)")
print(f"  Teams LOSING at HT    : {n_risk}")
print(f"    Resilient (won)      : {n_resil}  ({100*n_resil/max(n_risk,1):.1f}%)")
print(f"    Non-resilient (lost) : {n_risk-n_resil}  ({100*(n_risk-n_resil)/max(n_risk,1):.1f}%)")
print("=" * 58)
print()
if n_risk > 0:
    print(df_risk.groupby(['season', 'resilient']).size().unstack(fill_value=0))
print()
print("Full dataset saved   : nba_resilience_full.csv")
print("Model dataset saved  : nba_resilience_model_data.csv")
