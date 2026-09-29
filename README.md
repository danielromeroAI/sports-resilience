# Do teams recover more often than their situations predict?

Code and data for the paper *Do teams recover more often than their situations predict? A
performance-based test of team resilience in four professional sports*.

The analysis asks whether teams recover from deficits more often than the deficit, the time
left, the strength of both teams and the venue predict, and whether any excess is specific
to trailing. It covers 13,187 trailing situations:

| Sport | Competition and seasons | Focal checkpoint |
|---|---|---|
| Soccer | Premier League and La Liga, 2019/20 to 2023/24 | half-time |
| Basketball | NBA regular season, 2020-21 to 2023-24 | half-time |
| Baseball | MLB regular season, 2023 and 2024 | end of the sixth inning |
| Ice hockey | NHL regular season, 2023-24 and 2024-25 | end of the second period |

## Reproducing the results

```
pip install -r requirements.txt
python code/resilience_framework.py
```

This takes about four minutes on a multi-core machine. It writes every number reported in
the paper and supplement to `code/outputs/results.json`, and the figures (`fig_*.png`) to
the repository root. No download is needed: the input data are included.

## Repository layout

```
code/
  resilience_framework.py      the whole analysis (Levels 1-3, tables, figures)
  plot_team_resilience.py      the two main-text team figures
  download_football_data.py    soccer results and closing odds (Football-Data.co.uk)
  download_openfootball.py     second soccer source, used to cross-check the scores
  download_nba.py              NBA quarter scores, game logs and clutch ratings (nba_api)
  odds_cache/                  Football-Data.co.uk files, one per league and season
  ob_cache/                    openfootball files
  nba_cache/                   cached NBA Stats responses
  nba_resilience_full.csv      NBA, one row per team per game
  soccer_resilience_full.csv   openfootball, one row per team per match (cross-check)
  outputs/results.json         all reported numbers
extended_resilience/
  download_and_prepare_extended_data.py   MLB and NHL scores by inning and period
  processed/                               the MLB and NHL files the analysis reads
```

To rebuild the inputs from the original sources, run the download scripts. They cache
every response and skip files that already exist. `download_nba.py` is slow because
stats.nba.com limits the request rate.

## Data sources

- Soccer: [Football-Data.co.uk](https://www.football-data.co.uk) (half-time and full-time
  scores, Pinnacle closing odds) and [openfootball/football.json](https://github.com/openfootball/football.json)
- NBA: NBA Stats via the [`nba_api`](https://github.com/swar/nba_api) package
- MLB: MLB StatsAPI (`statsapi.mlb.com`)
- NHL: NHL gamecenter API (`api-web.nhle.com`)

The data remain subject to the terms of their original providers.

## What the analysis does

- **Level 1.** Recovery rates at every checkpoint, and a logistic expectation model of
  recovery at the focal checkpoint (deficit, venue, strength of both teams). It is validated
  on held-out seasons.
- **Level 2.** Tests whether earlier margins add information once the current margin is
  known.
- **Level 3.** A team resilience index (observed minus expected recoveries when trailing),
  with the following checks:
  - heterogeneity tests and empirical-Bayes shrinkage;
  - carry-over from earlier to later seasons;
  - a joint log-odds model that separates general team performance from performance
    specific to trailing;
  - a simulation of the effect sizes the design can detect.
