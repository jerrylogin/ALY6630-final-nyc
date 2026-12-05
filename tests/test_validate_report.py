"""Tests for src/validate_report.py — reading rules and helpers only."""

import numpy as np
import pandas as pd

from src import validate_report as vr


def test_year_built_190_is_flagged_impossible():
    sales = pd.DataFrame({
        "year_built": [190.0, 1920.0, 2030.0],
        "pluto_year_built": [np.nan, 1920.0, 2000.0],
        "year": [2025, 2025, 2024],
        "gross_square_feet": [0.0, 800.0, 900.0],
        "building_floors": [10.0, 5.0, 0.0],
        "building_units": [20.0, 8.0, -1.0],
        "lot_area": [5000.0, 2000.0, 0.0],
        "latitude": [40.7, 40.8, 40.75],
        "longitude": [-74.0, -73.9, -74.01],
        "sale_price": [1_000_000, 800_000, 900_000],
    })
    out = vr.validate_numeric_fields(sales)
    year_check = out["checks"][0]
    assert year_check["field"] == "year_built"
    assert year_check["flagged"] == 2  # 190 and 2030
    assert year_check["fillable_from_pluto"] == 1  # only 2030 has usable PLUTO year


def test_threshold_materiality_rule():
    # Stable gaps -> not material
    gaps = [0.02, 0.021, 0.022, 0.025]
    material = (max(gaps) - min(gaps) > 0.10) or (np.sign(gaps[0]) != np.sign(gaps[-1]))
    assert bool(material) is False
    # Sign flip -> material
    gaps2 = [0.05, 0.01, -0.02]
    material2 = (max(gaps2) - min(gaps2) > 0.10) or (np.sign(gaps2[0]) != np.sign(gaps2[-1]))
    assert bool(material2) is True


def test_missing_unit_selection_rule_balanced_not_cheaper():
    n = 100
    sales = pd.DataFrame({
        "group": ["zone"] * 50 + ["comparison"] * 50,
        "tenure": ["coop"] * n,
        "unit_id": [None] * 20 + [f"u{i}" for i in range(80)],
        "sale_price": [800_000] * 20 + [820_000] * 80,
        "year": [2024] * n,
    })
    # Shuffle so missing are not all in one group
    sales.loc[0:9, "group"] = "zone"
    sales.loc[10:19, "group"] = "comparison"
    out = vr.missing_unit_selection(sales)
    assert out["selection_bias_warning"] is False


def test_apply_numeric_corrections_clears_year_190():
    sales = pd.DataFrame({
        "year_built": [190.0, 1920.0],
        "pluto_year_built": [np.nan, 1920.0],
        "year": [2025, 2025],
        "gross_square_feet": [0.0, 800.0],
        "building_floors": [10.0, 5.0],
        "building_units": [20.0, -1.0],
        "lot_area": [5000.0, 2000.0],
        "latitude": [40.7, 40.8],
        "longitude": [-74.0, -73.9],
        "sale_price": [1_000_000, 800_000],
    })
    corrected, log = vr.apply_numeric_corrections(sales)
    assert pd.isna(corrected.loc[0, "year_built"])
    assert corrected.loc[1, "year_built"] == 1920.0
    assert pd.isna(corrected.loc[1, "building_units"])
    assert log["validation_frame_corrected"] is True
    assert log["frozen_clean_table_unchanged"] is True
