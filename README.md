# Sports Resilience: A Performance-Based Framework

This repository contains the code, data, and analysis for the paper:

**"A performance-based framework for resilience assessment in professional sport: a cross-sport analysis of soccer and basketball"**

by Daniel Hernando Romero Rodriguez and Weimar Ardila-Rueda, submitted to the *International Journal of Performance Analysis in Sport*.

---

## What this project is about

We wanted to answer a simple question: when a team is losing at half-time, how often do they come back?

We looked at five seasons of English Premier League and Spanish La Liga soccer (2019/20 through 2023/24) and four seasons of NBA basketball (2020-21 through 2023-24). That gave us 3,800 soccer matches and 4,770 NBA games.

It turns out that in both sports, teams trailing at the break recover about 25% of the time. That number is surprisingly stable across seasons, leagues, and two very different sports. But the reasons behind a comeback are different: in soccer, the size of the goal deficit is what matters most; in basketball, how good the team is (measured by win percentage) matters more than the point gap.

## How the analysis works

The analysis has three parts:

1. **Markov chain model** -- We track how the score state at half-time (losing, drawing, winning) transitions to the final result (loss, draw, win). This gives a set of transition probabilities that tell you, for example, that a soccer team winning at half-time keeps that lead about 75% of the time.

2. **Classification models** -- We train three models (logistic regression, random forest, and XGBoost) to predict whether a team trailing at half-time will recover. Logistic regression works best in both sports, which tells us the relationship between the predictors and recovery is fairly straightforward.

3. **Statistical inference** -- We fit a separate logistic regression with statsmodels to get proper standard errors, confidence intervals, and p-values for each predictor.

## What predicts a comeback

For soccer:
- The half-time goal deficit is the strongest predictor. Each extra goal down cuts the odds of recovery by about 76%.
- Playing at home helps (about 54% better odds).
- Team and opponent quality have a small but real effect.

For basketball:
- Team quality (pre-game win percentage) is the strongest predictor.
- Opponent quality matters in the opposite direction.
- The point deficit matters, but less than in soccer because basketball's high-scoring nature makes large leads easier to overcome.
- Home court advantage is significant here too.

## Repository structure

```
.
├── README.md                          # This file
├── Soccer_Resilience_Analysis.ipynb   # Main analysis notebook (reproduces all results)
├── download_openfootball.py           # Script to download soccer data from openfootball
├── download_nba.py                    # Script to download NBA data via nba_api
├── soccer_resilience_full.csv         # All soccer team-game observations (7,600 rows)
├── soccer_resilience_model_data.csv   # Soccer teams losing at HT (2,197 rows)
├── nba_resilience_full.csv            # All NBA team-game observations (9,540 rows)
├── nba_resilience_model_data.csv      # NBA teams losing at HT (4,645 rows)
├── fig_*.png / fig_*.html             # Generated figures
└── requirements.txt                   # Python dependencies
```

## Data

**Soccer** -- Half-time and full-time scores from the [openfootball](https://github.com/openfootball/football.json) open data repository. Covers the English Premier League and Spanish La Liga.

**NBA** -- Quarter-by-quarter scores from the official NBA statistics platform, accessed through the [nba_api](https://github.com/swar/nba_api) Python package.

Both download scripts cache their data locally so you only hit the APIs once.

### Variables used in the models

| Variable | Description |
|---|---|
| `deficit_at_HT` | How many goals/points the team is trailing at half-time |
| `home_away` | Whether the team is playing at home (1) or away (0) |
| `team_position` / `team_win_pct` | Team strength: league position in soccer, win percentage in NBA |
| `opponent_position` / `opp_win_pct` | Same as above, but for the opponent |
| `season` | Which season the game belongs to |
| `league` | EPL or La Liga (soccer only) |

The raw half-time scores (`ht_team`, `ht_opp`) are in the data files but excluded from the models because they are perfectly collinear with the deficit (`deficit = ht_opp - ht_team`).

## How to reproduce

1. Clone this repo:
   ```
   git clone https://github.com/danielromeroAI/sports-resilience.git
   cd sports-resilience
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. The CSV data files are included, so you can run the notebook directly. If you want to re-download the raw data from scratch:
   ```
   python download_openfootball.py
   python download_nba.py
   ```

4. Open and run `Soccer_Resilience_Analysis.ipynb` in Jupyter or VS Code.

## Requirements

- Python 3.10+
- pandas, numpy, matplotlib, seaborn, plotly
- scikit-learn, xgboost, statsmodels
- nba_api (only needed if re-downloading NBA data)
- requests (only needed if re-downloading soccer data)

## Citation

If you use this framework or data in your work, please cite:

> Romero Rodriguez, D.H. and Ardila-Rueda, W. (2025). A performance-based framework for resilience assessment in professional sport: a cross-sport analysis of soccer and basketball. *International Journal of Performance Analysis in Sport* (submitted).

## License

This project is released under the MIT License.
