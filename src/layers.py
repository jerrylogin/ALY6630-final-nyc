"""
NYC congestion pricing and Manhattan sale prices - data layers.

The project keeps its data in three layers, from source to presentation:

    bronze  data/bronze/  Public data as pulled from NYC Open Data and NY
                          State Open Data (src/ingest.py); only column types
                          are changed. Not in git: large, and reproducible
                          from the source APIs.
    silver  data/silver/  One row per cleaned residential sale (src/clean.py),
                          then with study groups attached (src/zone.py).
                          Not in git: rebuilt from bronze.
    gold    data/gold/    Small aggregate tables for reporting and the
                          dashboard (src/gold.py). Kept in git, so that CI and
                          the deployed dashboard work without the raw data.

Every module takes its folders from here.
"""

# Standard library imports
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
