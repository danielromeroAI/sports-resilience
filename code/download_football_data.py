"""Download Premier League (E0) and La Liga (SP1) results with closing odds from Football-Data.co.uk.

Seasons 2019/20 to 2023/24. Files are saved unchanged as odds_cache/<league>_<season>.csv,
for example odds_cache/E0_1920.csv, which is what resilience_framework.py reads. Files that
are already present are not downloaded again.
"""
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE / "odds_cache"
CACHE.mkdir(exist_ok=True)
LEAGUES = ["E0", "SP1"]
SEASONS = ["1920", "2021", "2122", "2223", "2324"]
URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"


def main():
    for league in LEAGUES:
        for season in SEASONS:
            path = CACHE / f"{league}_{season}.csv"
            if path.exists():
                continue
            r = requests.get(URL.format(season=season, league=league), timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
            print("saved", path.name)
            time.sleep(1)


if __name__ == "__main__":
    main()
