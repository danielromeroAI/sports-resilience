"""Performance-based team resilience in soccer, basketball, baseball and ice hockey.

Reproduces every number, table and figure in the paper from partial and final scores.

  Level 1  Baseline recovery probabilities
           - recovery rate at every checkpoint, with Wilson 95% CIs, and by deficit
             at the focal checkpoint
           - recovery against the deficit scaled by the SD of the rest-of-contest margin
           - focal-checkpoint expectation models (logistic regression): standardised
             effects, likelihood-ratio tests, cluster-robust SEs, bootstrap AUC,
             calibration, leave-one-season-out and walk-forward validation, and
             sensitivity checks (early season, scoring differential, regulation only)

  Level 2  Recovery trajectories
           - does the route to a deficit add to the current margin? (NBA, MLB, NHL)
           - NBA recovery pathways and a margin-band Markov chain checked on held-out seasons

  Level 3  Team resilience index (observed minus expected recoveries when trailing)
           - heterogeneity (Cochran's Q, I^2) and empirical-Bayes shrinkage
           - carry-over from earlier to later seasons
           - joint log-odds model separating general from trailing-specific team effects,
             with a simulation of the effect sizes the design can detect
           - NBA clutch check on shared and on disjoint games

Inputs are read from code/ and extended_resilience/processed/ (see README.md).
Outputs: code/outputs/results.json and fig_*.png in the repository root.
Run time is about four minutes on a multi-core machine.
"""
from __future__ import annotations

import glob
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXT = ROOT / "extended_resilience"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)
R: dict = {}


# =============================================================================
# Helpers
# =============================================================================
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (c - h, c + h)


def rate(y):
    y = np.asarray(y)
    lo, hi = wilson(y.sum(), len(y))
    return {"n": int(len(y)), "k": int(y.sum()), "rate": float(y.mean()), "lo": lo, "hi": hi}


def boot_auc(y, p, B=1000):
    y, p = np.asarray(y), np.asarray(p)
    a = roc_auc_score(y, p)
    bs = []
    for _ in range(B):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        bs.append(roc_auc_score(y[i], p[i]))
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def hosmer_lemeshow(y, p, g=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["b"] = pd.qcut(d.p, g, duplicates="drop")
    t = d.groupby("b", observed=True).agg(o=("y", "sum"), n=("y", "size"), e=("p", "sum"))
    hl = (((t.o - t.e) ** 2) / (t.e * (1 - t.e / t.n))).sum()
    return float(hl), float(stats.chi2.sf(hl, g - 2))


def prior_mean(df, group, order, col):
    """Mean of `col` over the rows before each row within `group` (NaN for first)."""
    d = df.sort_values(order)
    g = d.groupby(group)[col]
    cs = g.cumsum() - d[col]
    cnt = g.cumcount()
    out = (cs / cnt.replace(0, np.nan))
    return out.reindex(df.index), cnt.reindex(df.index)


# =============================================================================
# Data builders: one long table per sport, team perspective, both teams per game
# columns: season, game_id, team, opponent, home, m_<cp> (cumulative margin at
#          each checkpoint), m_final, result (WIN/DRAW/LOSS), q_team, q_opp,
#          d_team, d_opp (pregame scoring-differential quality), gnum
# =============================================================================
# openfootball spells some clubs differently across seasons; map them to the
# football-data.co.uk names (used only to cross-check the two sources)
OF_TO_FD = [("Athletic Club", "Ath Bilbao"), ("Atl", "Ath Madrid"), ("Vallecano", "Vallecano"),
            ("Real Madrid", "Real Madrid"), ("Bournemouth", "Bournemouth"), ("Arsenal", "Arsenal"),
            ("Aston Villa", "Aston Villa"), ("Brentford", "Brentford"), ("Brighton", "Brighton"),
            ("Burnley", "Burnley"), ("Osasuna", "Osasuna"), ("Alav", "Alaves"), ("Legan", "Leganes"),
            ("Chelsea", "Chelsea"), ("Crystal Palace", "Crystal Palace"), ("diz CF", "Cadiz"), ("Elche", "Elche"),
            ("Espanyol", "Espanol"), ("Everton", "Everton"), ("FC Barcelona", "Barcelona"), ("Fulham", "Fulham"),
            ("Getafe", "Getafe"), ("Girona", "Girona"), ("Granada", "Granada"), ("Leeds", "Leeds"),
            ("Leicester", "Leicester"), ("Levante", "Levante"), ("Liverpool", "Liverpool"), ("Luton", "Luton"),
            ("Manchester City", "Man City"), ("Manchester United", "Man United"), ("Newcastle", "Newcastle"),
            ("Norwich", "Norwich"), ("Nottingham", "Nott'm Forest"), ("Celta", "Celta"), ("Mallorca", "Mallorca"),
            ("Betis", "Betis"), ("Sociedad", "Sociedad"), ("Valladolid", "Valladolid"), ("Eibar", "Eibar"),
            ("Huesca", "Huesca"), ("Sevilla", "Sevilla"), ("Sheffield", "Sheffield United"),
            ("Southampton", "Southampton"), ("Tottenham", "Tottenham"), ("Almer", "Almeria"),
            ("Las Palmas", "Las Palmas"), ("Valencia", "Valencia"), ("Villarreal", "Villarreal"),
            ("Watford", "Watford"), ("West Brom", "West Brom"), ("West Ham", "West Ham"), ("Wolverhampton", "Wolves")]


def _of_name(x):
    for frag, fd in OF_TO_FD:
        if frag in x:
            return fd
    raise KeyError(x)


def _positions(ms):
    """Pre-match league position from a rolling table (points, goal difference, goals for)."""
    teams = sorted(set(ms.HomeTeam) | set(ms.AwayTeam))
    tab = {t: [0, 0, 0] for t in teams}
    ph, pa = [], []
    for _, r in ms.iterrows():
        order = sorted(teams, key=lambda t: (-tab[t][0], -tab[t][1], -tab[t][2], t))
        pos = {t: i + 1 for i, t in enumerate(order)}
        ph.append(pos[r.HomeTeam]); pa.append(pos[r.AwayTeam])
        h, a = r.FTHG, r.FTAG
        tab[r.HomeTeam][0] += 3 if h > a else (1 if h == a else 0)
        tab[r.AwayTeam][0] += 3 if a > h else (1 if h == a else 0)
        tab[r.HomeTeam][1] += h - a; tab[r.AwayTeam][1] += a - h
        tab[r.HomeTeam][2] += h; tab[r.AwayTeam][2] += a
    return ph, pa


def build_soccer():
    """Soccer from football-data.co.uk: complete half-time scores, dates and closing odds."""
    ms = []
    for f in sorted(glob.glob(str(HERE / "odds_cache" / "*.csv"))):
        lg, ss = Path(f).stem.split("_")
        d = pd.read_csv(f, encoding="latin1").dropna(subset=["HomeTeam"])
        d["league"] = "Premier League" if lg == "E0" else "La Liga"
        d["season"] = f"20{ss[:2]}/{ss[2:]}"
        d["date"] = pd.to_datetime(d.Date, dayfirst=True)
        d = d.sort_values(["date", "Time"] if "Time" in d else ["date"]).reset_index(drop=True)
        d["pos_h"], d["pos_a"] = _positions(d)
        # closing implied probabilities: Pinnacle closing, else market-average closing
        for o in "HDA":
            d[f"odd{o}"] = d[f"PSC{o}"].fillna(d.get(f"AvgC{o}")).fillna(d.get(f"B365C{o}"))
        inv = 1 / d[["oddH", "oddD", "oddA"]]
        pr = inv.div(inv.sum(axis=1), axis=0)
        d["pH"], d["pD"], d["pA"] = pr.oddH, pr.oddD, pr.oddA
        ms.append(d)
    ms = pd.concat(ms, ignore_index=True)
    ms["game_id"] = ms.league + "_" + ms.season + "_" + ms.index.astype(str)
    # cross-check against openfootball
    of = pd.read_csv(HERE / "soccer_resilience_full.csv")
    of = of[of.perspective == "h"].copy()
    of["h"] = of.team.map(_of_name); of["a"] = of.opponent.map(_of_name)
    cmp_ = of.merge(ms, left_on=["season", "h", "a"], right_on=["season", "HomeTeam", "AwayTeam"])
    ht = cmp_.dropna(subset=["ht_team"])
    R["soccer_source"] = {"matches": int(len(ms)), "matched_to_openfootball": int(len(cmp_)),
                          "ft_agree": float(((cmp_.ft_team == cmp_.FTHG) & (cmp_.ft_opp == cmp_.FTAG)).mean()),
                          "ht_agree": float(((ht.ht_team == ht.HTHG) & (ht.ht_opp == ht.HTAG)).mean()),
                          "openfootball_missing_ht": int(of.ht_team.isna().sum()),
                          "fd_missing_ht": int(ms.HTHG.isna().sum()),
                          "odds_missing": int(ms.pH.isna().sum()),
                          "openfootball_team_names": int(pd.concat([of.team, of.opponent]).nunique()),
                          "clubs": int(pd.concat([ms.HomeTeam, ms.AwayTeam]).nunique())}
    rows = []
    for side in ("h", "a"):
        o = "a" if side == "h" else "h"
        rows.append(pd.DataFrame({
            "game_id": ms.game_id, "league": ms.league, "season": ms.season, "date": ms.date,
            "team": ms.HomeTeam if side == "h" else ms.AwayTeam,
            "opponent": ms.AwayTeam if side == "h" else ms.HomeTeam,
            "home": int(side == "h"),
            "m_HT": (ms.HTHG - ms.HTAG) * (1 if side == "h" else -1),
            "m_final": (ms.FTHG - ms.FTAG) * (1 if side == "h" else -1),
            "q_team": ms[f"pos_{side}"], "q_opp": ms[f"pos_{o}"],
            "p_win": ms.pH if side == "h" else ms.pA, "p_lose": ms.pA if side == "h" else ms.pH}))
    s = pd.concat(rows, ignore_index=True)
    s["result"] = np.where(s.m_final > 0, "WIN", np.where(s.m_final < 0, "LOSS", "DRAW"))
    # market strength: log-odds of winning vs losing implied by closing prices
    s["mkt"] = np.log(s.p_win / s.p_lose)
    s = s.sort_values(["league", "season", "team", "date"]).reset_index(drop=True)
    s["gnum"] = s.groupby(["league", "season", "team"]).cumcount()
    s["d_team"], _ = prior_mean(s, ["league", "season", "team"], ["league", "season", "team", "date"], "m_final")
    look = s[["game_id", "team", "d_team"]].rename(columns={"team": "opponent", "d_team": "d_opp"})
    s = s.merge(look, on=["game_id", "opponent"], how="left")
    s["season_i"] = s.season.astype("category").cat.codes
    s["league_i"] = (s.league == "Premier League").astype(int)
    return s


def build_nba():
    rows = []
    for f in glob.glob(str(HERE / "nba_cache" / "sb_*.json")):
        j = json.load(open(f, encoding="utf8"))

        def walk(o):
            if isinstance(o, dict):
                if "PTS_QTR1" in o and "GAME_ID" in o:
                    rows.append({k: o[k] for k in ["GAME_ID", "TEAM_ABBREVIATION", "PTS_QTR1",
                                                   "PTS_QTR2", "PTS_QTR3", "PTS_QTR4"]})
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(j)
    q = pd.DataFrame(rows).drop_duplicates(["GAME_ID", "TEAM_ABBREVIATION"])
    q["game_id"] = q.GAME_ID.astype(str).str.zfill(10)
    q = q.rename(columns={"TEAM_ABBREVIATION": "team"})
    q["c1"] = q.PTS_QTR1
    q["c2"] = q.c1 + q.PTS_QTR2
    q["c3"] = q.c2 + q.PTS_QTR3
    q["c4"] = q.c3 + q.PTS_QTR4
    q = q[["game_id", "team", "c1", "c2", "c3", "c4"]]

    n = pd.read_csv(HERE / "nba_resilience_full.csv", dtype={"game_id": str})
    n = n.merge(q, on=["game_id", "team"]).merge(
        q.rename(columns={"team": "opponent", "c1": "o1", "c2": "o2", "c3": "o3", "c4": "o4"}),
        on=["game_id", "opponent"])
    assert (n.c2 == n.ht_team).all(), "Q1+Q2 must equal the half-time score"
    n["home"] = n.home_away
    n["m_Q1"], n["m_Q2"], n["m_Q3"] = n.c1 - n.o1, n.c2 - n.o2, n.c3 - n.o3
    n["m_Q4"] = n.c4 - n.o4                       # end of regulation
    n["m_final"] = n.ft_team - n.ft_opp
    n["result"] = n.ft_result
    n["q_team"] = n.team_win_pct.fillna(0.5)
    n["q_opp"] = n.opp_win_pct.fillna(0.5)
    # pregame point differential per game from the season game logs
    gl = pd.concat([pd.read_json(f, dtype={"GAME_ID": str})
                    for f in glob.glob(str(HERE / "nba_cache" / "gamelog_*.json"))], ignore_index=True)
    gl = gl.rename(columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "team"})
    gl["game_id"] = gl.game_id.astype(str).str.zfill(10)
    gl["GAME_DATE"] = pd.to_datetime(gl.GAME_DATE)
    gl["season_id"] = gl.SEASON_ID
    gl["d_team"], gl["gnum"] = prior_mean(gl, ["season_id", "team"], ["season_id", "team", "GAME_DATE"], "PLUS_MINUS")
    gl = gl[["game_id", "team", "d_team", "gnum"]]
    n = n.merge(gl, on=["game_id", "team"], how="left")
    n = n.merge(gl[["game_id", "team", "d_team"]].rename(columns={"team": "opponent", "d_team": "d_opp"}),
                on=["game_id", "opponent"], how="left")
    n["season_i"] = n.season.astype("category").cat.codes
    return n


def _wide_from_states(df, cps, prefix):
    """Cumulative margin at each checkpoint from the per-team state files."""
    df = df.drop_duplicates(["season", "team", "game_id"], keep="first").copy()
    opp = df[["season", "game_id", "team"] + [f"deficit_{prefix}{c}" for c in cps]].rename(
        columns={"team": "opponent", **{f"deficit_{prefix}{c}": f"od_{c}" for c in cps}})
    df = df.merge(opp, on=["season", "game_id", "opponent"], how="inner")
    for c in cps:
        df[f"m_{prefix}{c}"] = df[f"od_{c}"] - df[f"deficit_{prefix}{c}"]
    df["m_final"] = df.final_team_score - df.final_opp_score
    df["result"] = df.ft_result
    df["home"] = df.home_away
    df["game_date"] = pd.to_datetime(df.game_date)
    df["win"] = (df.result == "WIN").astype(int)
    df["q_team"], df["gnum"] = prior_mean(df, ["season", "team"], ["season", "team", "game_date", "game_id"], "win")
    df["q_team"] = df.q_team.fillna(0.5)
    df["d_team"], _ = prior_mean(df, ["season", "team"], ["season", "team", "game_date", "game_id"], "m_final")
    look = df[["season", "game_id", "team", "q_team", "d_team"]].rename(
        columns={"team": "opponent", "q_team": "q_opp", "d_team": "d_opp"})
    df = df.merge(look, on=["season", "game_id", "opponent"], how="left")
    df["season_i"] = df.season.astype("category").cat.codes
    return df


def build_mlb():
    b = pd.read_csv(EXT / "processed" / "baseball_cumulative_states.csv")
    return _wide_from_states(b, range(1, 10), "I")


def build_nhl():
    h = pd.read_csv(EXT / "processed" / "hockey_cumulative_states.csv")
    return _wide_from_states(h, [1, 2, 3], "P")


# =============================================================================
# Level 1: baselines
# =============================================================================
def level1_baselines(S):
    cps = {"soccer": [("m_HT", 0.5)],
           "nba": [("m_Q1", .25), ("m_Q2", .5), ("m_Q3", .75)],
           "mlb": [(f"m_I{i}", i / 9) for i in range(1, 9)],
           "nhl": [("m_P1", 1 / 3), ("m_P2", 2 / 3)]}
    out, zbins = {}, {}
    for sp, lst in cps.items():
        d = S[sp]
        rem_col = "m_P3" if sp == "nhl" else ("m_Q4" if sp == "nba" else "m_final")
        out[sp] = []
        for col, frac in lst:
            at = d[d[col] < 0]
            y = (at.result != "LOSS").astype(int)
            rr = rate(y)
            rr.update({"checkpoint": col[2:], "frac_elapsed": frac})
            if sp == "soccer":
                rr["win_only"] = rate((at.result == "WIN").astype(int))
            out[sp].append(rr)
            # remaining-volatility scale: SD of the rest-of-regulation margin change
            sd_rem = float((d[rem_col] - d[col]).std())
            z = -at[col] / sd_rem
            bins = [0, .1, .2, .3, .45, .6, .8, 1.0, 1.3, 1.7, 5]
            g = pd.DataFrame({"z": z, "y": y}).assign(b=lambda x: pd.cut(x.z, bins))
            gg = g.groupby("b", observed=True).agg(z=("z", "mean"), r=("y", "mean"), n=("y", "size"))
            zbins[f"{sp}_{col[2:]}"] = {"sd_rem": sd_rem, "z": gg.z.tolist(), "r": gg.r.tolist(),
                                        "n": gg.n.tolist(), "frac": frac}
    # NHL: split recoveries into regulation wins and OT/shootout wins
    h = S["nhl"]
    at = h[h.m_P2 < 0]
    out["nhl_focal_split"] = {"reg_win": rate(((at.result == "WIN") & (at.m_P3 > 0)).astype(int)),
                              "ot_win": rate(((at.result == "WIN") & (at.m_P3 == 0)).astype(int)),
                              "reached_ot": rate((at.m_P3 == 0).astype(int)),
                              "share_of_recoveries_in_ot": float(((at.result == "WIN") & (at.m_P3 == 0)).sum()
                                                                 / (at.result == "WIN").sum())}
    # practitioner reference: recovery by deficit at the focal checkpoint
    bins = {"soccer": ("m_HT", [(1, 1), (2, 2), (3, 99)]),
            "nba": ("m_Q2", [(1, 5), (6, 10), (11, 15), (16, 99)]),
            "mlb": ("m_I6", [(1, 1), (2, 2), (3, 3), (4, 99)]),
            "nhl": ("m_P2", [(1, 1), (2, 2), (3, 99)])}
    out["by_deficit"] = {}
    for sp, (col, bb) in bins.items():
        d = S[sp]
        out["by_deficit"][sp] = []
        for lo, hi in bb:
            at = d[(-d[col] >= lo) & (-d[col] <= hi)]
            rr = rate((at.result != "LOSS").astype(int))
            rr.update({"lo_def": lo, "hi_def": hi})
            if sp == "soccer":
                rr["win_only"] = float((at.result == "WIN").mean())
            out["by_deficit"][sp].append(rr)
    R["level1_baselines"] = out
    R["level1_zcurves"] = zbins

    # ---- Figure: baselines ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    col = {"soccer": "#1b9e77", "nba": "#d95f02", "mlb": "#7570b3", "nhl": "#e7298a"}
    lab = {"soccer": "Soccer (avoid defeat)", "nba": "Basketball", "mlb": "Baseball", "nhl": "Ice hockey"}
    for sp in ["nba", "mlb", "nhl", "soccer"]:
        xs = [r["frac_elapsed"] for r in out[sp]]
        ys = [r["rate"] for r in out[sp]]
        e = np.array([[r["rate"] - r["lo"], r["hi"] - r["rate"]] for r in out[sp]]).T
        ax[0].errorbar(xs, ys, yerr=e, marker="o", color=col[sp], label=lab[sp], capsize=3, lw=1.6)
    so = out["soccer"][0]["win_only"]
    ax[0].errorbar([0.5], [so["rate"]], yerr=[[so["rate"] - so["lo"]], [so["hi"] - so["rate"]]],
                   marker="s", mfc="white", color=col["soccer"], capsize=3, ls="none", label="Soccer (win only)")
    ax[0].set_xlabel("Fraction of contest elapsed at checkpoint")
    ax[0].set_ylabel("Recovery probability (trailing at checkpoint)")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, .4); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("(a) Recovery baseline by checkpoint", fontsize=10, loc="left")
    for key, v in zbins.items():
        sp = key.split("_")[0]
        keep = np.array(v["n"]) >= 40
        if key in ("soccer_HT", "nba_Q2", "mlb_I6", "nhl_P2", "nba_Q3", "mlb_I4", "nhl_P1"):
            ax[1].plot(np.array(v["z"])[keep], np.array(v["r"])[keep], marker="o", ms=3.5, color=col[sp],
                       alpha=1 if key in ("soccer_HT", "nba_Q2", "mlb_I6", "nhl_P2") else .45,
                       ls="-" if key in ("soccer_HT", "nba_Q2", "mlb_I6", "nhl_P2") else "--",
                       label=f"{lab[sp].split(' (')[0]} {key.split('_')[1]}")
    zz = np.linspace(0.01, 2, 100)
    ax[1].plot(zz, stats.norm.sf(zz), color="k", lw=1, ls=":", label=r"Driftless null $1-\Phi(z)$")
    ax[1].set_xlabel("Deficit in SDs of remaining margin ($z$)")
    ax[1].set_ylabel("Recovery probability")
    ax[1].set_xlim(0, 2); ax[1].set_ylim(0, .55); ax[1].legend(frameon=False, fontsize=7, ncol=2)
    ax[1].set_title("(b) Recovery against volatility-scaled deficit", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "fig_recovery_baselines.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Level 1: expectation models at the focal checkpoint
# =============================================================================
FOCAL = {"soccer": "m_HT", "nba": "m_Q2", "mlb": "m_I6", "nhl": "m_P2"}
FEATS = {"soccer": ["deficit", "home", "q_team", "q_opp", "league_i", "season_i"],
         "nba": ["deficit", "home", "q_team", "q_opp", "season_i"],
         "mlb": ["deficit", "home", "q_team", "q_opp", "season_i"],
         "nhl": ["deficit", "home", "q_team", "q_opp", "season_i"]}
QUAL = ["q_team", "q_opp"]


def focal_frame(sp, d):
    at = d[d[FOCAL[sp]] < 0].copy()
    at["deficit"] = -at[FOCAL[sp]]
    at["y"] = (at.result != "LOSS").astype(int)
    return at.reset_index(drop=True)


def loso_predict(at, feats):
    """Predicted probabilities for each season from a model fitted on the other seasons."""
    p = np.zeros(len(at))
    for s_ in sorted(at.season_i.unique()):
        te = (at.season_i == s_).values
        mm = sm.Logit(at.y[~te], sm.add_constant(at.loc[~te, feats].astype(float), has_constant="add")).fit(disp=0)
        p[te] = mm.predict(sm.add_constant(at.loc[te, feats].astype(float), has_constant="add"))
    return p


def calib_stats(y, p):
    """AUC, calibration intercept (calibration-in-the-large) and slope, Brier and log loss."""
    lp = np.log(p / (1 - p))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    inter = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return {"auc": boot_auc(y, p), "cal_intercept": float(inter), "cal_slope": float(slope),
            "brier": brier_score_loss(y, p), "logloss": log_loss(y, p)}


def fit_logit(at, feats, cluster=True):
    X = sm.add_constant(at[feats].astype(float))
    m = sm.Logit(at.y, X).fit(disp=0)
    res = {"model": m}
    if cluster:
        g = pd.factorize(at.team)[0]
        res["cl"] = sm.Logit(at.y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g})
    return res


def level1_models(S):
    out = {}
    for sp in ["soccer", "nba", "mlb", "nhl"]:
        at = focal_frame(sp, S[sp])
        feats = FEATS[sp]
        f = fit_logit(at, feats)
        m, cl = f["model"], f["cl"]
        coefs = []
        for c in feats:
            coefs.append({"var": c, "beta": m.params[c], "se": m.bse[c], "or": np.exp(m.params[c]),
                          "lo": np.exp(m.conf_int().loc[c, 0]), "hi": np.exp(m.conf_int().loc[c, 1]),
                          "p": m.pvalues[c], "se_cl": cl.bse[c], "p_cl": cl.pvalues[c],
                          "std": abs(m.params[c]) * at[c].std()})
        # block likelihood-ratio tests
        blocks = {"quality": QUAL, "deficit": ["deficit"]}
        lr = {}
        for b, cols in blocks.items():
            keep = [c for c in feats if c not in cols]
            m0 = sm.Logit(at.y, sm.add_constant(at[keep].astype(float))).fit(disp=0)
            chi = 2 * (m.llf - m0.llf)
            lr[b] = {"chi2": chi, "df": len(cols), "p": stats.chi2.sf(chi, len(cols)),
                     "mcf_loss": m.prsquared - m0.prsquared}
        # out-of-fold discrimination and calibration (unweighted LR)
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        X = at[feats].astype(float).values
        oof = cross_val_predict(LogisticRegression(max_iter=2000, C=1e6), X, at.y, cv=cv, method="predict_proba")[:, 1]
        auc = boot_auc(at.y, oof)
        hl, hlp = hosmer_lemeshow(at.y.values, oof)
        # single-block discrimination
        solo = {}
        for b, cols in blocks.items():
            o = cross_val_predict(LogisticRegression(max_iter=2000, C=1e6), at[cols].astype(float).values,
                                  at.y, cv=cv, method="predict_proba")[:, 1]
            solo[b] = roc_auc_score(at.y, o)
        # walk-forward: train on earlier seasons, test on each later season
        wf = []
        seasons = sorted(at.season_i.unique())
        for s in seasons[1:]:
            tr, te = at[at.season_i < s], at[at.season_i == s]
            lrm = LogisticRegression(max_iter=2000, C=1e6).fit(tr[feats].astype(float), tr.y)
            wf.append((int(s), roc_auc_score(te.y, lrm.predict_proba(te[feats].astype(float))[:, 1])))
        entry = {"n": len(at), "rate": at.y.mean(), "coefs": coefs, "lr_blocks": lr, "solo_auc": solo,
                 "auc": auc, "brier": brier_score_loss(at.y, oof),
                 "brier_null": at.y.mean() * (1 - at.y.mean()), "logloss": log_loss(at.y, oof),
                 "logloss_null": log_loss(at.y, np.full(len(at), at.y.mean())),
                 "hl": hl, "hl_p": hlp, "mcfadden": m.prsquared, "walk_forward": wf,
                 "wf_last": wf[-1][1] if wf else None}
        # sensitivity 1: drop early-season games (unstable pregame quality)
        if True:
            cut = {"soccer": 5, "nba": 10, "mlb": 20, "nhl": 10}[sp]
            late = at[at.gnum >= cut]
            ml = fit_logit(late, feats, cluster=False)["model"]
            entry["sens_late_season"] = {"cut_games": cut, "n": len(late),
                                         "std": {c: abs(ml.params[c]) * late[c].std() for c in feats},
                                         "p": {c: ml.pvalues[c] for c in feats}}
            # sensitivity 2: pregame scoring differential as quality
            dd = at.dropna(subset=["d_team", "d_opp"]).copy()
            f2 = [c if c not in QUAL else c.replace("q_", "d_") for c in feats]
            m2 = fit_logit(dd, f2, cluster=False)["model"]
            entry["sens_diff_quality"] = {"n": len(dd), "std": {c: abs(m2.params[c]) * dd[c].std() for c in f2},
                                          "p": {c: m2.pvalues[c] for c in f2}, "mcfadden": m2.prsquared}
        if sp == "nhl":   # regulation-only recovery
            reg = at.assign(y=((at.result == "WIN") & (at.m_P3 > 0)).astype(int))
            mr = fit_logit(reg, feats, cluster=False)["model"]
            entry["sens_regulation_only"] = {"rate": reg.y.mean(),
                                             "std": {c: abs(mr.params[c]) * reg[c].std() for c in feats},
                                             "p": {c: mr.pvalues[c] for c in feats}}
        if sp == "soccer":  # win-only outcome
            wo = at.assign(y=(at.result == "WIN").astype(int))
            mw = fit_logit(wo, feats, cluster=False)["model"]
            entry["sens_win_only"] = {"rate": wo.y.mean(),
                                      "std": {c: abs(mw.params[c]) * wo[c].std() for c in feats},
                                      "p": {c: mw.pvalues[c] for c in feats}}
        # tree models (focal sports only), tuned by inner CV
        if sp in ("soccer", "nba"):
            trees = {}
            for name, est, grid in [
                ("rf_default", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42), None),
                ("rf_tuned", RandomForestClassifier(n_estimators=300, random_state=42),
                 {"max_depth": [3, 5, 8], "min_samples_leaf": [20, 50, 100]}),
                ("xgb_tuned", XGBClassifier(n_estimators=300, learning_rate=0.05, random_state=42,
                                            eval_metric="logloss", verbosity=0),
                 {"max_depth": [2, 3, 4], "min_child_weight": [5, 20], "subsample": [0.8]})]:
                mdl = est if grid is None else GridSearchCV(est, grid, scoring="roc_auc",
                                                            cv=StratifiedKFold(3, shuffle=True, random_state=1))
                o = cross_val_predict(mdl, X, at.y, cv=cv, method="predict_proba")[:, 1]
                a = boot_auc(at.y, o)
                trees[name] = {"auc": a, "brier": brier_score_loss(at.y, o)}
            entry["trees"] = trees
        # leave-one-season-out predictions: season-grouped validation and the basis of the team indices
        f_oos = [c for c in feats if c != "season_i"]
        at["p_oos"] = loso_predict(at, f_oos)
        entry["loso"] = calib_stats(at.y.values, at.p_oos.values)
        if sp == "soccer":   # market (closing odds) quality in place of league position
            f_m = ["deficit", "home", "mkt", "league_i", "season_i"]
            mm = sm.Logit(at.y, sm.add_constant(at[f_m].astype(float))).fit(disp=0)
            chi = {}
            for b, drop in [("deficit", ["deficit"]), ("quality", ["mkt"])]:
                keep = [c for c in f_m if c not in drop]
                chi[b] = 2 * (mm.llf - sm.Logit(at.y, sm.add_constant(at[keep].astype(float))).fit(disp=0).llf)
            at["p_oos_mkt"] = loso_predict(at, [c for c in f_m if c != "season_i"])
            entry["sens_market"] = {"std": {c: abs(mm.params[c]) * at[c].std() for c in f_m},
                                    "or": {c: float(np.exp(mm.params[c])) for c in f_m},
                                    "p": {c: mm.pvalues[c] for c in f_m}, "chi2": chi,
                                    "mcfadden": mm.prsquared, "loso": calib_stats(at.y.values, at.p_oos_mkt.values)}
        out[sp] = entry
        at["p_hat"] = m.predict(sm.add_constant(at[feats].astype(float)))
        S[sp + "_focal"] = at
    R["level1_models"] = out

    # calibration plot from leave-one-season-out predictions
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), sharey=True)
    names = {"soccer": "Soccer", "nba": "Basketball", "mlb": "Baseball", "nhl": "Ice hockey"}
    for ax, sp in zip(axes, names):
        at = S[sp + "_focal"]
        b = pd.qcut(at.p_oos, 10, duplicates="drop")
        g = at.groupby(b, observed=True).agg(p=("p_oos", "mean"), o=("y", "mean"), n=("y", "size"))
        se = np.sqrt(g.o * (1 - g.o) / g.n)
        ax.errorbar(g.p, g.o, yerr=1.96 * se, fmt="o", ms=4, color="#d95f02", capsize=2)
        ax.plot([0, .8], [0, .8], color="grey", lw=.8, ls="--")
        l = out[sp]["loso"]
        ax.set_title(names[sp], fontsize=10)
        ax.text(.03, .72, f"intercept {l['cal_intercept']:+.2f}\nslope {l['cal_slope']:.2f}", fontsize=8)
        ax.set_xlim(0, .8); ax.set_ylim(0, .8); ax.set_xlabel("Predicted (held-out season)")
    axes[0].set_ylabel("Observed recovery")
    fig.tight_layout()
    fig.savefig(ROOT / "fig_calibration.png", dpi=300)
    plt.close(fig)

    # within-sport test: does the weight of quality relative to deficit fall as the contest runs down?
    wq = {}
    for sp, cols in [("nba", ["m_Q1", "m_Q2", "m_Q3"]), ("mlb", ["m_I2", "m_I4", "m_I6", "m_I8"]),
                     ("nhl", ["m_P1", "m_P2"])]:
        for c in cols:
            at = S[sp][S[sp][c] < 0].copy()
            at["deficit"] = -at[c]
            at["y"] = (at.result != "LOSS").astype(int)
            feats = FEATS[sp]
            m = sm.Logit(at.y, sm.add_constant(at[feats].astype(float))).fit(disp=0)
            ll = {}
            for b, drop in [("deficit", ["deficit"]), ("quality", QUAL)]:
                keep = [f for f in feats if f not in drop]
                ll[b] = 2 * (m.llf - sm.Logit(at.y, sm.add_constant(at[keep].astype(float))).fit(disp=0).llf)
            wq[f"{sp}_{c[2:]}"] = {"n": len(at), "std_deficit": abs(m.params.deficit) * at.deficit.std(),
                                   "std_quality": abs(m.params.q_team) * at.q_team.std() + abs(m.params.q_opp) * at.q_opp.std(),
                                   "chi2_deficit": ll["deficit"], "chi2_quality": ll["quality"],
                                   "ratio": ll["quality"] / ll["deficit"]}
    R["quality_by_checkpoint"] = wq


# =============================================================================
# Level 2: trajectories
# =============================================================================
BANDS = [-99, -11, -6, -1, 0, 5, 10, 99]
BLAB = ["<=-11", "-10..-6", "-5..-1", "0", "+1..+5", "+6..+10", ">=+11"]


def band(x):
    return pd.cut(x, [-1000, -10.5, -5.5, -0.5, 0.5, 5.5, 10.5, 1000], labels=BLAB)


def level2(S):
    n = S["nba"]
    out = {}
    # ---- coarse recovery pathways (half-time trailers), empirical shares ----
    at = n[n.m_Q2 < 0].copy()
    sgn = lambda x: np.where(x < 0, "L", np.where(x > 0, "W", "T"))
    at["path"] = [f"{a}_Q1>L_Q2>{b}_Q3" for a, b in zip(sgn(at.m_Q1), sgn(at.m_Q3))]
    at["win"] = (at.result == "WIN").astype(int)
    tot = len(at)
    paths = []
    for p, g in at.groupby("path"):
        k = int(g.win.sum())
        lo, hi = wilson(k, tot)
        paths.append({"path": p, "obs": k, "share": k / tot, "lo": lo, "hi": hi,
                      "n_path": len(g), "conv": g.win.mean()})
    out["pathways"] = sorted(paths, key=lambda r: -r["obs"])
    out["pathways_total"] = {"n": tot, "k": int(at.win.sum())}
    rev = at[at.m_Q3 > 0]
    late = at[at.m_Q3 < 0]
    out["archetypes"] = {"reversal_share": rev.win.sum() / at.win.sum(), "reversal_conv": rev.win.mean(),
                         "reversal_n": len(rev), "late_share": late.win.sum() / at.win.sum(),
                         "late_conv": late.win.mean(), "late_n": len(late)}
    # fallen leader: raw and adjusted
    at["fallen"] = (at.m_Q1 >= 0).astype(int)
    raw = at.groupby("fallen").agg(n=("win", "size"), rate=("win", "mean"), deficit=("m_Q2", "mean"))
    ma = smf.logit("win ~ fallen", at).fit(disp=0)
    mb = smf.logit("win ~ fallen + m_Q2 + home + q_team + q_opp", at).fit(disp=0)
    out["fallen_leader"] = {"raw": raw.to_dict(orient="index"),
                            "or_raw": float(np.exp(ma.params.fallen)),
                            "or_adj": float(np.exp(mb.params.fallen)),
                            "ci_adj": np.exp(mb.conf_int().loc["fallen"]).tolist(),
                            "p_adj": float(mb.pvalues.fallen)}

    # ---- margin-aware Markov chain (NBA) ----
    n = n.copy()
    for c in ["m_Q1", "m_Q2", "m_Q3"]:
        n["b" + c[2:]] = band(n[c])
    n["win"] = (n.result == "WIN").astype(int)
    T = {}
    T["Q1Q2"] = pd.crosstab(n.bQ1, n.bQ2, normalize="index")
    T["Q2Q3"] = pd.crosstab(n.bQ2, n.bQ3, normalize="index")
    pw3 = n.groupby("bQ3", observed=True).win.mean()
    p_from_q2 = T["Q2Q3"].reindex(columns=pw3.index).fillna(0) @ pw3
    p_from_q1 = T["Q1Q2"].reindex(columns=p_from_q2.index).fillna(0) @ p_from_q2
    emp_q2 = n.groupby("bQ2", observed=True).win.agg(["mean", "size"])
    emp_q1 = n.groupby("bQ1", observed=True).win.agg(["mean", "size"])
    out["chain"] = {"Q2": [{"band": b, "n": int(emp_q2.loc[b, "size"]), "emp": emp_q2.loc[b, "mean"],
                            "chain": p_from_q2[b]} for b in BLAB],
                    "Q1": [{"band": b, "n": int(emp_q1.loc[b, "size"]), "emp": emp_q1.loc[b, "mean"],
                            "chain": p_from_q1[b]} for b in BLAB],
                    "Q3": [{"band": b, "n": int((n.bQ3 == b).sum()), "emp": pw3[b]} for b in BLAB],
                    "T_Q2Q3": T["Q2Q3"].round(4).to_dict(orient="index")}
    out["chain"]["mae_Q1"] = float(np.mean([abs(r["emp"] - r["chain"]) for r in out["chain"]["Q1"]]))
    # out-of-sample chain: estimate on three seasons, predict the held-out season
    parts = []
    for s_ in sorted(n.season_i.unique()):
        tr, te = n[n.season_i != s_], n[n.season_i == s_]
        t12 = pd.crosstab(tr.bQ1, tr.bQ2, normalize="index")
        t23 = pd.crosstab(tr.bQ2, tr.bQ3, normalize="index")
        w3 = tr.groupby("bQ3", observed=True).win.mean()
        p2 = t23.reindex(columns=w3.index).fillna(0) @ w3
        p1 = t12.reindex(columns=p2.index).fillna(0) @ p2
        parts.append(te.assign(p_ch1=te.bQ1.astype(str).map(p1.to_dict()).astype(float),
                               p_ch2=te.bQ2.astype(str).map(p2.to_dict()).astype(float)))
    oo = pd.concat(parts)
    oos = {}
    for cp, pc in [("Q1", "p_ch1"), ("Q2", "p_ch2")]:
        g = oo.groupby("b" + cp, observed=True).agg(emp=("win", "mean"), pred=(pc, "mean"), n=("win", "size"))
        oos[cp] = {"mae": float((g.emp - g.pred).abs().mean()),
                   "mae_weighted": float(np.average((g.emp - g.pred).abs(), weights=g.n)),
                   "max_abs": float((g.emp - g.pred).abs().max()),
                   "brier": brier_score_loss(oo.win, oo[pc]), "auc": roc_auc_score(oo.win, oo[pc])}
    out["chain_oos"] = oos

    # ---- Markov property tests: does history add to the current margin? ----
    def lr_test(d, base, extra):
        m0 = smf.logit(f"win ~ {base}", d).fit(disp=0)
        m1 = smf.logit(f"win ~ {base} + {extra}", d).fit(disp=0)
        chi = 2 * (m1.llf - m0.llf)
        dfree = m1.df_model - m0.df_model
        return {"chi2": chi, "df": int(dfree), "p": stats.chi2.sf(chi, dfree)}
    tests = {}
    q = "home + q_team + q_opp"
    nt = n[n.m_Q2 < 0].assign(sQ1=lambda x: np.sign(x.m_Q1))
    tests["nba_Q2_sign_only"] = lr_test(nt, "1", "C(sQ1)")   # coarse chain: history "matters"
    tests["nba_Q2_given_margin"] = lr_test(nt, f"m_Q2 + I(m_Q2**2) + {q}", "m_Q1")
    nt3 = n[n.m_Q3 < 0]
    tests["nba_Q3_given_margin"] = lr_test(nt3, f"m_Q3 + I(m_Q3**2) + {q}", "m_Q1 + m_Q2")
    b = S["mlb"].assign(win=lambda x: (x.result == "WIN").astype(int))
    bt = b[b.m_I6 < 0]
    tests["mlb_I6_given_margin"] = lr_test(bt, f"m_I6 + I(m_I6**2) + {q}", "m_I3")
    h = S["nhl"].assign(win=lambda x: (x.result == "WIN").astype(int))
    ht = h[h.m_P2 < 0]
    tests["nhl_P2_given_margin"] = lr_test(ht, f"m_P2 + {q}", "m_P1")
    out["markov_tests"] = tests

    # ---- state-dependent response: rest-of-contest margin vs checkpoint margin ----
    resp = {}

    def slope(d, y, x, quals, lab, cond=None):
        d = d.drop_duplicates("game_id") if "game_id" in d else d
        if cond is not None:
            d = d[cond(d)]
        m = smf.ols(f"{y} ~ {x} + {quals}", d.assign(**{y: d[y]})).fit(cov_type="HC1")
        resp[lab] = {"slope": m.params[x], "lo": m.conf_int().loc[x, 0], "hi": m.conf_int().loc[x, 1],
                     "n": int(m.nobs)}
    s = S["soccer"].assign(r2=lambda x: x.m_final - x.m_HT)
    slope(s[s.home == 1], "r2", "m_HT", "q_team + q_opp", "soccer_HT")
    nb = S["nba"].assign(r2=lambda x: x.m_Q4 - x.m_Q2)
    nb = nb.sample(frac=1, random_state=0)
    slope(nb, "r2", "m_Q2", "home + q_team + q_opp", "nba_HT")
    slope(nb, "r2", "m_Q2", "home + q_team + q_opp", "nba_HT_close", cond=lambda d: d.m_Q2.abs() <= 10)
    mb_ = S["mlb"].assign(r2=lambda x: x.m_I8 - x.m_I6).sample(frac=1, random_state=0)
    slope(mb_, "r2", "m_I6", "home + q_team + q_opp", "mlb_I6_to_I8")
    mh = S["nhl"].assign(r2=lambda x: x.m_P3 - x.m_P2).sample(frac=1, random_state=0)
    slope(mh, "r2", "m_P2", "home + q_team + q_opp", "nhl_P2_to_P3")
    out["response"] = resp
    R["level2"] = out

    # ---- Figure: NBA recovery surface with chain predictions ----
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    xs = np.arange(len(BLAB))
    for cp, c in [("Q1", "#1b9e77"), ("Q2", "#d95f02"), ("Q3", "#7570b3")]:
        rows = out["chain"][cp]
        e = [r["emp"] for r in rows]
        ax.plot(xs, e, marker="o", color=c, label=f"Empirical, end of {cp}")
        if cp in ("Q1", "Q2"):
            ax.plot(xs, [r["chain"] for r in rows], ls="--", color=c, alpha=.8, label=f"Chain-predicted, {cp}")
    ax.set_xticks(xs); ax.set_xticklabels(BLAB, fontsize=8)
    ax.set_xlabel("Margin band at checkpoint (points, team perspective)")
    ax.set_ylabel("Probability of winning")
    ax.axhline(.5, color="grey", lw=.6, ls=":")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_nba_recovery_surface.png", dpi=300)
    plt.close(fig)

    # ---- Figure: recovery pathways (regenerated to match table) ----
    pw = out["pathways"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    arrow = r" $\rightarrow$ "
    labs = [p["path"].replace("_", " ").replace(">", arrow) + arrow + "WIN" for p in pw]
    colr = ["#d95f02" if p["path"].endswith("W_Q3") else ("#7570b3" if p["path"].endswith("L_Q3") else "#999999")
            for p in pw]
    ax.barh(range(len(pw))[::-1], [p["share"] for p in pw], color=colr,
            xerr=np.array([[p["share"] - p["lo"], p["hi"] - p["share"]] for p in pw]).T, capsize=2)
    ax.set_yticks(range(len(pw))[::-1]); ax.set_yticklabels(labs, fontsize=8)
    ax.set_xlabel("Share of half-time-trailing observations ($n$ = %s)" % f"{tot:,}")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#d95f02", label="Momentum reversal (led at Q3)"),
                       Patch(color="#7570b3", label="Late comeback (trailed at Q3)"),
                       Patch(color="#999999", label="Level at Q3")], frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_nba_recovery_trajectories.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Level 3: team resilience index
# =============================================================================
def dl_tau2(x, se):
    w = 1 / se**2
    xb = np.sum(w * x) / np.sum(w)
    Q = np.sum(w * (x - xb) ** 2)
    k = len(x)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w**2) / np.sum(w)))
    return tau2, Q, stats.chi2.sf(Q, k - 1), xb


def team_index(at, by, col="p_oos"):
    g = at.assign(v=at[col] * (1 - at[col])).groupby(by).agg(
        n=("y", "size"), obs=("y", "sum"), exp=(col, "sum"), var=("v", "sum"))
    g["ri"] = (g.obs - g.exp) / g.n
    g["se"] = np.sqrt(g["var"]) / g.n
    return g


def shrink(g, min_n=20):
    g = g[g.n >= min_n].copy()
    tau2, Q, pQ, xb = dl_tau2(g.ri.values, g.se.values)
    B = tau2 / (tau2 + g.se**2)
    g["B"] = B
    g["ri_eb"] = xb + B * (g.ri - xb)
    g["sd_eb"] = np.sqrt(B) * g.se
    g["lo"], g["hi"] = g.ri_eb - 1.96 * g.sd_eb, g.ri_eb + 1.96 * g.sd_eb
    g["obs_rate"], g["exp_rate"] = g.obs / g.n, g.exp / g.n
    stats_ = {"tau": float(np.sqrt(tau2)), "Q": float(Q), "pQ": float(pQ),
              "I2": float(max(0, (Q - (len(g) - 1)) / Q)), "reliability": float(np.mean(B)), "k": int(len(g))}
    return g.sort_values("ri_eb"), stats_


def heterogeneity_block(sp, S, at, feats, col):
    """Heterogeneity, shrunken team indices and stability measures for one expectation model."""
    g, st = shrink(team_index(at, "team", col))
    # single-season indices
    ts = team_index(at, ["team", "season_i"], col).reset_index()
    ts = ts[ts.n >= 10]
    pairs = ts.merge(ts.assign(season_i=ts.season_i - 1), on=["team", "season_i"], suffixes=("", "_next"))
    r_ss = stats.pearsonr(pairs.ri, pairs.ri_next)
    qd = S[sp].assign(w=lambda x: (x.result == "WIN").astype(int))
    qs = qd.groupby(["team", "season_i"]).w.mean().reset_index()
    qp = qs.merge(qs.assign(season_i=qs.season_i - 1), on=["team", "season_i"], suffixes=("", "_next"))
    at2 = at.sort_values("gnum").copy()
    at2["half"] = at2.groupby(["team", "season_i"]).cumcount() % 2
    sh = team_index(at2, ["team", "season_i", "half"], col).reset_index().pivot_table(
        index=["team", "season_i"], columns="half", values="ri").dropna()
    r_sh = stats.pearsonr(sh[0], sh[1])[0]
    tau2_s, _, pQs, _ = dl_tau2(ts.ri.values, ts.se.values)
    res = {"n_teams": st["k"], **{f"{a}": b for a, b in st.items()},
           "reliability_team_season": float(tau2_s / (tau2_s + np.mean(ts.se**2))),
           "p_team_season": float(pQs),
           "season_to_season_r": float(r_ss[0]), "season_to_season_p": float(r_ss[1]), "n_pairs": int(len(pairs)),
           "quality_season_to_season_r": float(stats.pearsonr(qp.w, qp.w_next)[0]),
           "split_half_r": float(r_sh), "split_half_sb": float(2 * r_sh / (1 + r_sh)),
           "eb_range": [float(g.ri_eb.min()), float(g.ri_eb.max())],
           "raw_range": [float(g.obs_rate.min()), float(g.obs_rate.max())],
           "raw_range_teams": [g.obs_rate.idxmin(), g.obs_rate.idxmax()],
           "excl_zero": g[(g.lo > 0) | (g.hi < 0)].index.tolist(),
           "top": g.tail(3)[["n", "obs_rate", "exp_rate", "ri", "ri_eb", "lo", "hi"]].iloc[::-1].to_dict(orient="index"),
           "bottom": g.head(3)[["n", "obs_rate", "exp_rate", "ri", "ri_eb", "lo", "hi"]].to_dict(orient="index"),
           "all": g[["n", "obs_rate", "exp_rate", "ri", "ri_eb", "lo", "hi"]].to_dict(orient="index")}
    return res, g, ts


HALF = {"soccer": "m_HT", "nba": "m_Q2", "mlb": "m_I6", "nhl": "m_P2"}
# persistence: earlier seasons (season_i < split) against later seasons
SPLIT = {"soccer": 2, "nba": 2, "mlb": 1, "nhl": 1}


def _fisher_ci(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]


def persistence_block(sp, S, at, col):
    """Does a team's index in earlier seasons predict its index in later seasons?

    Reports the correlation across teams (with a Fisher interval), the same correlation for win
    percentage as a benchmark, and the slope of the later index on the earlier shrunken index
    (1 = the earlier estimate carries forward in full, 0 = not at all)."""
    k = SPLIT[sp]
    e = team_index(at[at.season_i < k], "team", col)
    l = team_index(at[at.season_i >= k], "team", col)
    es, _ = shrink(e, min_n=15)
    teams = [t for t in es.index if t in l.index and l.loc[t, "n"] >= 15]
    r = stats.pearsonr(es.loc[teams, "ri"], l.loc[teams, "ri"])
    X = sm.add_constant(es.loc[teams, "ri_eb"].values)
    wls = sm.WLS(l.loc[teams, "ri"].values, X, weights=1 / l.loc[teams, "se"].values ** 2).fit()
    wp = S[sp].assign(w=lambda x: (x.result == "WIN").astype(int))
    we = wp[wp.season_i < k].groupby("team").w.mean()
    wl = wp[wp.season_i >= k].groupby("team").w.mean()
    rw = stats.pearsonr(we.reindex(teams), wl.reindex(teams))
    return {"split": k, "n_teams": len(teams), "r": float(r[0]), "r_ci": _fisher_ci(r[0], len(teams)),
            "p": float(r[1]), "slope": float(wls.params[1]), "slope_ci": wls.conf_int()[1].tolist(),
            "r_winpct": float(rw[0])}


def _design(at, teams):
    """Trailing-team, leading-team design for the joint model (teams outside `teams` are pooled)."""
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(at), len(teams)
    G, T = np.zeros((n, k)), np.zeros((n, k))
    for r_, (tr, ld) in enumerate(zip(at.team.values, at.opponent.values)):
        if tr in idx:
            G[r_, idx[tr]] += 1
            T[r_, idx[tr]] = 1
        if ld in idx:
            G[r_, idx[ld]] -= 1
    return G, T


def _fit(y, X, off):
    return sm.GLM(y, X, family=sm.families.Binomial(), offset=off).fit()


def _lr_p(m1, m0):
    return float(stats.chi2.sf(2 * (m1.llf - m0.llf), m1.df_model - m0.df_model))


def joint_block(sp, S, at, col, n_sim=200, seed=11):
    """General team performance and trailing-specific performance, estimated jointly on the log-odds scale.

    Each trailing situation is modelled as logit P(recover) = logit(p_hat) + a + g[trailer] - g[leader]
    + s[trailer]: g is a team's general over-performance after the checkpoint (it helps when trailing
    and when leading), s is the extra performance that appears only when trailing. The expectation
    enters as an offset; both teams in every game are in the model, so paired outcomes are handled.
    Tests are likelihood-ratio tests; a parametric simulation on the real schedule gives the detection
    rate for trailing-specific spreads of 1, 3 and 5 percentage points."""
    off = np.log(at[col] / (1 - at[col])).values
    y = at.y.values
    nt, nl = at.team.value_counts(), at.opponent.value_counts()
    teams = sorted(t for t in nt.index if nt[t] >= 20 and nl.get(t, 0) >= 20)
    k = len(teams)
    G, T = _design(at, teams)
    one = np.ones((len(at), 1))
    # identification: sum-to-zero coding (drop the last column, it equals minus the sum of the others)
    C = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
    Gc, Tc = G @ C, T @ C
    m0 = _fit(y, one, off)
    mT = _fit(y, np.hstack([one, Tc]), off)                 # trailing-team effects only (the index)
    mG = _fit(y, np.hstack([one, Gc]), off)                 # general effects only
    mGS = _fit(y, np.hstack([one, Gc, Tc]), off)            # general + trailing-specific
    V = mGS.cov_params()[1:, 1:]
    beta = mGS.params[1:]
    L = np.zeros((2 * k, 2 * (k - 1)))
    L[:k, :k - 1], L[k:, k - 1:] = C, C
    est, cov = L @ beta, L @ V @ L.T
    g, s_ = est[:k], est[k:]
    se_g, se_s = np.sqrt(np.diag(cov)[:k]), np.sqrt(np.diag(cov)[k:])
    cov_gs = np.diag(cov[:k, k:])
    se_rec = np.sqrt(se_g**2 + se_s**2 + 2 * cov_gs)
    pbar = float(y.mean())
    pp = 100 * pbar * (1 - pbar)                            # percentage points per logit unit near the base rate
    tau_s = np.sqrt(dl_tau2(s_, se_s)[0])
    tau_g = np.sqrt(dl_tau2(g, se_g)[0])
    # over-performance before the checkpoint (margin above what strength and venue predict)
    d = S[sp].drop_duplicates(["game_id", "team"])
    fr = d.assign(r=smf.ols(f"{HALF[sp]} ~ home + q_team + q_opp", d).fit().resid).groupby("team").r.mean()
    r_gf = stats.pearsonr(g, fr.reindex(teams).values)
    out = {"k": k, "p_trailing": _lr_p(mT, m0), "p_general": _lr_p(mG, m0), "p_specific": _lr_p(mGS, mG),
           "tau_general_pp": float(pp * tau_g), "tau_specific_pp": float(pp * tau_s),
           "r_general_first_part": float(r_gf[0]), "p_general_first_part": float(r_gf[1]),
           "teams": {t: {"general_pp": float(pp * g[i]), "general_se_pp": float(pp * se_g[i]),
                         "recovery_pp": float(pp * (g[i] + s_[i])), "recovery_se_pp": float(pp * se_rec[i]),
                         "specific_pp": float(pp * s_[i]), "specific_se_pp": float(pp * se_s[i])}
                     for i, t in enumerate(teams)}}
    if n_sim:
        from joblib import Parallel, delayed
        rng = np.random.default_rng(seed)
        sg = tau_g                                           # realistic spread of general strength misses
        scen = {"strength_only": (sg, 0.0), "specific_1pp": (sg, 1 / pp),
                "specific_3pp": (sg, 3 / pp), "specific_5pp": (sg, 5 / pp)}
        Xg, Xgs = np.hstack([one, Gc]), np.hstack([one, Gc, Tc])
        jobs = []
        for name, (a_g, a_s) in scen.items():
            for _ in range(n_sim):
                gg, ss = rng.normal(0, a_g, k), rng.normal(0, a_s, k)
                eta = off + G @ gg + T @ ss
                jobs.append((name, rng.binomial(1, 1 / (1 + np.exp(-eta)))))

        def one_sim(ys):
            return _lr_p(_fit(ys, Xgs, off), _fit(ys, Xg, off))
        ps = Parallel(n_jobs=-2)(delayed(one_sim)(ys) for _, ys in jobs)
        out["simulation"] = {"n_sim": n_sim, "tau_general_pp_assumed": float(pp * sg),
                             **{name: float(np.mean([p_ < 0.05 for (nm, _), p_ in zip(jobs, ps) if nm == name]))
                                for name in scen}}
    return out


def level3(S):
    out = {}
    fig, axes = plt.subplots(1, 5, figsize=(18, 7))
    panels = {}
    for sp in ["soccer", "nba", "mlb", "nhl"]:
        at = S[sp + "_focal"]
        feats = FEATS[sp]
        res, g, ts = heterogeneity_block(sp, S, at, feats, "p_oos")
        # comparison with in-sample expectations
        gi, _ = shrink(team_index(at, "team", "p_hat"))
        common = g.index.intersection(gi.index)
        res["insample_vs_oos"] = {"r_raw": float(stats.pearsonr(g.loc[common, "ri"], gi.loc[common, "ri"])[0]),
                                  "rho_rank": float(stats.spearmanr(g.loc[common, "ri_eb"], gi.loc[common, "ri_eb"])[0]),
                                  "tau_insample": float(np.sqrt(dl_tau2(gi.ri.values, gi.se.values)[0]))}
        # robustness: scoring-differential quality
        dd = at.dropna(subset=["d_team", "d_opp"]).copy()
        f2 = [c if c not in QUAL else c.replace("q_", "d_") for c in feats]
        dd["p_d"] = loso_predict(dd, [c for c in f2 if c != "season_i"])
        g2 = team_index(dd, "team", "p_d")
        cm = g.index.intersection(g2.index)
        _, st2 = shrink(g2)
        res["robust_diff_quality"] = {"r_index": float(np.corrcoef(g.loc[cm, "ri"], g2.loc[cm, "ri"])[0, 1]),
                                      "tau": st2["tau"], "pQ": st2["pQ"], "I2": st2["I2"]}
        # carry-over to later seasons, and general vs trailing-specific effects
        res["persistence"] = persistence_block(sp, S, at, "p_oos")
        res["joint"] = joint_block(sp, S, at, "p_oos")
        res["joint_diff_quality"] = {k: v for k, v in joint_block(sp, S, dd, "p_d", n_sim=0).items()
                                     if k != "teams"}
        out[sp] = res
        S[sp + "_teamseason"] = ts
        panels[sp] = g

    # soccer with closing-odds quality: the strongest available control for team strength
    at = S["soccer_focal"]
    f_m = ["deficit", "home", "mkt", "league_i", "season_i"]
    rm, gm, _ = heterogeneity_block("soccer", S, at, f_m, "p_oos_mkt")
    g0 = team_index(at, "team", "p_oos")
    cm = gm.index.intersection(g0.index)
    rm["r_with_position_index"] = float(np.corrcoef(gm.loc[cm, "ri"], g0.loc[cm, "ri"])[0, 1])
    rm["persistence"] = persistence_block("soccer", S, at, "p_oos_mkt")
    rm["joint"] = joint_block("soccer", S, at, "p_oos_mkt")
    out["soccer_market"] = rm
    panels["soccer_market"] = gm
    titles = {"soccer": "Soccer, league position", "soccer_market": "Soccer, closing odds",
              "nba": "Basketball (HT)", "mlb": "Baseball (inning 6)", "nhl": "Ice hockey (period 2)"}
    order = ["soccer", "soccer_market", "nba", "mlb", "nhl"]
    for ax, key in zip(axes, order):
        g = panels[key].sort_values("ri_eb") if key != "soccer_market" else panels[key].reindex(panels["soccer"].index)
        y = np.arange(len(g))
        ax.errorbar(g.ri_eb * 100, y, xerr=1.96 * g.sd_eb * 100, fmt="o", ms=3, color="#333333",
                    ecolor="#999999", capsize=0)
        ax.scatter(g.ri * 100, y, s=8, color="#d95f02", zorder=3, label="Unshrunk")
        ax.axvline(0, color="k", lw=.7)
        ax.set_yticks(y); ax.set_yticklabels([str(i)[:18] for i in g.index], fontsize=5.5)
        ax.set_title(titles[key], fontsize=10)
        ax.set_xlabel("Resilience index (pp above expected)", fontsize=8)
        ax.set_xlim(-25, 25)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "fig_team_resilience_full.png", dpi=300)
    plt.close(fig)

    # NBA convergent check: team-season index vs clutch net rating (NBA Stats, close games late on)
    try:
        from nba_api.stats.static import teams as nba_teams
        idmap = {t["id"]: t["abbreviation"] for t in nba_teams.get_teams()}
        cl = json.load(open(HERE / "nba_cache" / "clutch_advanced.json"))
        seas = sorted(S["nba"].season.unique())
        rows = [{"team": idmap[r["TEAM_ID"]], "season_i": seas.index(s_), "clutch_net": r["NET_RATING"]}
                for s_, lst in cl.items() for r in lst]
        c = pd.DataFrame(rows)
        ts = S["nba_teamseason"].merge(c, on=["team", "season_i"])
        wp = S["nba"].assign(w=lambda x: (x.result == "WIN").astype(int)).groupby(["team", "season_i"]).w.mean()
        ts = ts.merge(wp.rename("win_pct").reset_index(), on=["team", "season_i"])
        r1 = stats.pearsonr(ts.ri, ts.clutch_net)
        # partial correlation controlling for season win percentage
        e1 = sm.OLS(ts.ri, sm.add_constant(ts.win_pct)).fit().resid
        e2 = sm.OLS(ts.clutch_net, sm.add_constant(ts.win_pct)).fit().resid
        r2 = stats.pearsonr(e1, e2)
        out["nba_clutch"] = {"n": int(len(ts)), "r": float(r1[0]), "p": float(r1[1]),
                             "partial_r": float(r2[0]), "partial_p": float(r2[1]),
                             "r_clutch_winpct": float(stats.pearsonr(ts.clutch_net, ts.win_pct)[0])}
    except Exception as e:  # clutch file absent or API mapping changed
        out["nba_clutch"] = {"error": str(e)}
    # the clutch rating shares games with the index (a half-time comeback is often a close finish),
    # so repeat the check on disjoint games: fourth-quarter scoring beyond expectation in games the
    # team did not trail at half-time and that were within five points after Q3
    n = S["nba"]
    c = n[(n.m_Q2 >= 0) & (n.m_Q3.abs() <= 5)].copy()
    c["q4"] = c.m_Q4 - c.m_Q3
    c["res"] = smf.ols("q4 ~ m_Q3 + home + q_team + q_opp", c).fit().resid
    cs = c.groupby(["team", "season_i"]).res.agg(["mean", "size"]).reset_index()
    ts = S["nba_teamseason"].merge(cs, on=["team", "season_i"])
    wp = n.assign(w=lambda x: (x.result == "WIN").astype(int)).groupby(["team", "season_i"]).w.mean()
    ts = ts.merge(wp.rename("win_pct").reset_index(), on=["team", "season_i"])
    e1 = sm.OLS(ts.ri, sm.add_constant(ts.win_pct)).fit().resid
    e2 = sm.OLS(ts["mean"], sm.add_constant(ts.win_pct)).fit().resid
    r1, r2 = stats.pearsonr(ts.ri, ts["mean"]), stats.pearsonr(e1, e2)
    out["nba_close_disjoint"] = {"n": int(len(ts)), "games_median": float(ts["size"].median()),
                                 "r": float(r1[0]), "p": float(r1[1]),
                                 "partial_r": float(r2[0]), "partial_p": float(r2[1])}

    R["level3"] = out


# =============================================================================
def main():
    S = {"soccer": build_soccer(), "nba": build_nba(), "mlb": build_mlb(), "nhl": build_nhl()}
    R["n_rows"] = {k: int(len(v)) for k, v in S.items()}
    level1_baselines(S)
    level1_models(S)
    level2(S)
    level3(S)

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else round(float(o), 5)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    json.dump(conv(R), open(OUT / "results.json", "w"), indent=1)
    import plot_team_resilience
    plot_team_resilience.plot()
    plot_team_resilience.plot_recover_protect()
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()
