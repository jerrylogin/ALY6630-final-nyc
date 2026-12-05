"""Tests for src/validate_report.py — reading rules and helpers only."""

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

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


def test_threshold_uses_pre_screen_data(monkeypatch):
    study = pd.DataFrame({
        "group": ["zone", "zone", "comparison", "comparison"],
        "sale_price": [500, 250_000, 100_000, 200_000],
    })
    monkeypatch.setattr(vr, "_residential_before_price_screen", lambda _: study)
    out = vr.price_threshold_sensitivity()
    assert out["source"] == "pre_price_screen_rebuild_official_polygon"
    assert [r["n"] for r in out["thresholds"]] == [4, 3, 3, 2]
    assert out["threshold_material"] is True


def test_threshold_requires_raw_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="run python -m src.ingest"):
        vr.price_threshold_sensitivity(tmp_path)


def test_descriptive_boundary_uses_buffered_group():
    polygon = box(-74.0, 40.7, -73.98, 40.72)
    df = pd.DataFrame({
        "borough": ["1", "1", "1"],
        "community_board": ["103", "103", "107"],
        "latitude": [40.71, 40.71, 40.73],
        "longitude": [-73.99, -73.978, -73.99],
        "sale_price": [1_000_000, 1_400_000, 1_100_000],
        "tenure": ["condo"] * 3,
    }, index=[2, 4, 8])
    zoned, _ = vr.zone.assign_groups(df, polygon)
    result = vr.boundary_sensitivity(zoned, polygon)
    assert result["polygon_only"]["n_zone"] == 1
    assert result["with_buffer"]["n_zone"] == 2
    assert result["buffer_adds_zone_sales"] == 1
    assert result["edge_buffer_sales"]["poly_group_if_unbuffered"] == {"other": 1}


def test_cpi_rebases_the_published_shelter_series():
    assert vr.CPI_SHELTER_NY[2024] == 100
    assert vr.CPI_SHELTER_NY[2025] == pytest.approx(104.3560207)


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


def test_pooled_balance_does_not_hide_year_specific_selection():
    sales = pd.DataFrame({
        "group": ["zone", "comparison"] * 10,
        "tenure": ["coop"] * 20,
        "unit_id": [None] * 2 + [f"u{i}" for i in range(18)],
        "sale_price": [800_000] * 20,
        "year": [2021] * 2 + [2024] * 18,
    })
    out = vr.missing_unit_selection(sales)
    assert out["selection_bias_warning"] is True
    assert len(out["coop_majority_missing_cells"]) == 2


def test_report_audit_survives_formal_cleaning(tmp_path):
    import json
    from src.clean import correct_numeric_fields

    raw = pd.DataFrame({
        "sale_date": pd.to_datetime(["2025-01-01"] * 3),
        "year": [2025] * 3,
        "year_built": [190., 2030., 1920.],
        "pluto_year_built": [np.nan, 2000., 1920.],
        "gross_square_feet": [0., 800., 900.],
        "building_floors": [10., 5., 0.],
        "building_units": [20., 0., -1.],
        "lot_area": [5000., 0., 0.],
        "latitude": [40.7, 40.8, 40.75],
        "longitude": [-74., -73.9, -74.01],
        "sale_price": [1000000, 800000, 900000],
    })
    cleaned, step = correct_numeric_fields(raw)
    log_path = tmp_path / "cleaning_log.json"
    log_path.write_text(json.dumps([step], default=str))
    assert vr.validate_numeric_fields(cleaned)["checks"][0]["flagged"] == 0
    validity, corrections = vr.numeric_audit_from_cleaning_log(cleaned, log_path)
    flags = {row["field"]: row["flagged"] for row in validity["checks"]}
    assert flags["year_built"] == flags["building_units"] == flags["lot_area"] == 2
    year = corrections["corrections"][0]
    assert year["corrected_to_missing"] == year["filled_from_pluto"] == 1
    assert validity["checks"][0]["examples"][0]["year_built"] == 190.
    with pytest.raises(ValueError, match="row counts differ"):
        vr.numeric_audit_from_cleaning_log(cleaned.iloc[:1], log_path)
