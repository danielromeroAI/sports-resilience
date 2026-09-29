"""Main-text team figures (Figures 2 and 3), drawn from code/outputs/results.json.

plot(): raw and shrunken team indices, one column per sport (soccer twice, with league
position and with closing odds as the measure of strength). Lines join each team's pair, so
the figure shows how far raw comeback records overstate team differences.

plot_recover_protect(): general and trailing-specific team effects from the joint model.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

COLS = [("soccer", "Soccer\n(league position)"), ("soccer_market", "Soccer\n(closing odds)"),
        ("nba", "Basketball"), ("mlb", "Baseball"), ("nhl", "Ice hockey")]
LABEL = {"soccer": ["Liverpool", "Norwich"], "soccer_market": [],
         "nba": ["SAS", "BKN"], "mlb": ["Chicago White Sox"], "nhl": []}
SHORT = {"SAS": "San Antonio", "BKN": "Brooklyn", "Chicago White Sox": "Chicago WS"}


def plot(results=None, out=ROOT / "fig_team_resilience.png"):
    R = results or json.load(open(HERE / "outputs" / "results.json"))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    rng = np.random.default_rng(3)
    for x, (key, title) in enumerate(COLS):
        teams = R["level3"][key]["all"]
        for t, v in teams.items():
            jit = rng.uniform(-0.12, 0.12)
            ax.plot([x - 0.18 + jit, x + 0.18 + jit], [100 * v["ri"], 100 * v["ri_eb"]],
                    color="#bbbbbb", lw=0.6, zorder=1)
            ax.scatter(x - 0.18 + jit, 100 * v["ri"], s=12, color="#d95f02", zorder=2)
            ax.scatter(x + 0.18 + jit, 100 * v["ri_eb"], s=12, color="#222222", zorder=3)
            if t in LABEL[key]:
                ax.annotate(SHORT.get(t, t), (x + 0.18 + jit, 100 * v["ri_eb"]), xytext=(6, 0),
                            textcoords="offset points", fontsize=7, va="center")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels([c[1] for c in COLS], fontsize=9)
    ax.set_ylabel("Resilience index (pp above expected)")
    ax.scatter([], [], s=12, color="#d95f02", label="Raw index")
    ax.scatter([], [], s=12, color="#222222", label="Shrunken index")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_xlim(-0.6, len(COLS) - 0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


PANELS = [("soccer_market", "Soccer (closing odds)"), ("nba", "Basketball"),
          ("mlb", "Baseball"), ("nhl", "Ice hockey")]


def plot_recover_protect(results=None, out=ROOT / "fig_recover_protect.png"):
    """Recovery effect against general (lead-protection) effect, team by team, from the joint model.

    Both axes are percentage points above expectation near the base rate, with 95% intervals.
    On the diagonal, a team does as well from behind as from ahead; a trailing-specific ability
    would move teams above it."""
    R = results or json.load(open(HERE / "outputs" / "results.json"))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        J = R["level3"][key]["joint"]
        v = list(J["teams"].values())
        x = np.array([t["general_pp"] for t in v]); xe = 1.96 * np.array([t["general_se_pp"] for t in v])
        y = np.array([t["recovery_pp"] for t in v]); ye = 1.96 * np.array([t["recovery_se_pp"] for t in v])
        ax.axhline(0, color="#999999", lw=0.6); ax.axvline(0, color="#999999", lw=0.6)
        ax.plot([-30, 30], [-30, 30], color="#999999", lw=0.8, ls="--")
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor="#e0b89a", elinewidth=0.5, zorder=1)
        ax.scatter(x, y, s=12, color="#d95f02", edgecolor="white", lw=0.3, zorder=2)
        ax.set_title(title, fontsize=10)
        ax.text(0.04, 0.95, "specific: p = " + (f"{J['p_specific']:.2f}" if J['p_specific'] >= 0.1 else f"{J['p_specific']:.3f}"), transform=ax.transAxes, fontsize=8, va="top")
        ax.set_xlabel("General effect (pp)", fontsize=8)
        ax.set_xlim(-20, 20); ax.set_ylim(-20, 20); ax.set_aspect("equal")
        ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])
    axes[0].set_ylabel("Effect when trailing (pp)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    plot()
    plot_recover_protect()
