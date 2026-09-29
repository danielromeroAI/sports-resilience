# Baseball and ice hockey data

`download_and_prepare_extended_data.py` downloads MLB (2023 and 2024) and NHL (2023-24 and
2024-25) regular-season scores and writes one row per team per game with the score state
and deficit at every checkpoint:

- `processed/baseball_cumulative_states.csv`: runs by inning, from the MLB StatsAPI
  schedule with line scores. Games completed early because of weather are kept when they
  are official results; suspended games that appear on two dates have identical line scores.
- `processed/hockey_cumulative_states.csv`: goals by period, from the NHL gamecenter
  landing endpoint.

Raw API responses are cached in `raw/` (not included in the repository because of its
size; the script downloads them again). The processed files are included, so the main
analysis in `code/resilience_framework.py` runs without downloading anything.
