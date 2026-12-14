"""
NYC congestion pricing and Manhattan sale prices - model features.

Adds the target and the time columns used by the price model and the
policy models, and fixes the feature lists in one place.

No square footage: gross_square_feet is missing or zero for 93% of
market sales (data profile), so building attributes from MapPLUTO and
the repeat-sales check stand in for size.

Functions:
    quarter_label  - "2025Q1" style labels
    add_features   - target, time, period and building-age columns

Author: Jerry Sun
Course: ALY6630
Date: 2026-11-02
"""

# Third-party imports
import numpy as np
import pandas as pd


TOLL_START = pd.Timestamp("2025-01-05")
FIRST_QUARTER = pd.Period("2019Q1", freq="Q")
REFERENCE_QUARTER = "2024Q3"
# Dates marked on every chart.
KEY_DATES = {
    "Toll paused": pd.Timestamp("2024-06-05"),
    "Toll revived at $9": pd.Timestamp("2024-11-14"),
    "Toll starts": TOLL_START,
}

NUMERIC_FEATURES = ["year_built", "building_age", "residential_units", "building_units",
                    "building_floors", "lot_area", "quarter_index", "covid_2020"]
CATEGORICAL_FEATURES = ["category_code", "tenure", "building_class_at_time_of",
                        "neighborhood", "quarter_of_year"]
TARGET = "log_price"

# Where each numeric feature comes from. Sales-file fields are recorded with
# the sale. MapPLUTO fields come from the snapshot pulled for this project,
# so for older sales they describe the building as it is now, which can
# differ from the building at the time of sale.
PLUTO_FEATURES = ["building_units", "building_floors", "lot_area"]
SALE_TIME_FEATURES = [c for c in NUMERIC_FEATURES if c not in PLUTO_FEATURES]


def quarter_label(dates):
    """Sale dates -> "2025Q1" style strings."""
    return dates.dt.to_period("Q").astype(str)


def add_features(sales):
    """
    Add the target and the time and building columns.

    Columns added:
        log_price        natural log of sale price
        quarter          "2025Q1" label
        quarter_index    quarters since 2019Q1 (0, 1, ...)
        quarter_of_year  "Q1".."Q4", for seasonality
        year             sale year
        post             sale on or after the toll start (2025-01-05)
        covid_2020       1 for 2020 sales (low-volume year)
        building_age     sale year - year built
    """
    sales = sales.copy()
    sales["log_price"] = np.log(sales["sale_price"])
    periods = sales["sale_date"].dt.to_period("Q")
    sales["quarter"] = periods.astype(str)
    sales["quarter_index"] = (periods - FIRST_QUARTER).apply(lambda offset: offset.n)
    sales["quarter_of_year"] = "Q" + sales["sale_date"].dt.quarter.astype(str)
    sales["year"] = sales["sale_date"].dt.year
    sales["post"] = (sales["sale_date"] >= TOLL_START).astype(int)
    sales["covid_2020"] = (sales["year"] == 2020).astype(int)
    sales["building_age"] = (sales["year"] - sales["year_built"]).where(sales["year_built"].notna())
    return sales
