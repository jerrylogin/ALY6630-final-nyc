"""Tests for src/clean.py.

Run from final_nyc/:

    pytest tests/test_clean.py -v

Small hand-made frames only, so no download is needed.
"""
import pandas as pd

from src import clean


def _sales(**columns):
    """Build a raw-sales-like frame; unspecified columns get defaults."""
    n = len(next(iter(columns.values())))
    base = {
        "borough": ["1"] * n,
        "block": ["461"] * n,
        "bbl": ["1004610024"] * n,
        "address": ["232 EAST 6TH STREET, 6D"] * n,
        "apartment_number": [None] * n,
        "building_class_category": ["10 COOPS - ELEVATOR APARTMENTS"] * n,
        "sale_date": pd.to_datetime(["2024-03-01"] * n),
        "sale_price": [500_000] * n,
        "year_built": [1920] * n,
    }
    base.update(columns)
    return pd.DataFrame(base)


def test_category_code_ignores_spacing_variants():
    categories = pd.Series(["13 CONDOS - ELEVATOR APARTMENTS", "13  CONDOS - ELEVATOR APARTMENTS",
                            "47 CONDO NON-BUSINESS STORAGE", None])
    assert clean.category_code(categories).tolist()[:3] == ["13", "13", "47"]
    assert pd.isna(clean.category_code(categories).iloc[3])


def test_market_sales_drop_nominal_transfers():
    kept, summary = clean.keep_market_sales(_sales(sale_price=[0, 10_000, 10_001]))
    assert kept["sale_price"].tolist() == [10_001]
    assert summary["dropped"] == 2


def test_residential_keeps_condo_and_coop_categories():
    sales = _sales(building_class_category=[
        "10 COOPS - ELEVATOR APARTMENTS", "13  CONDOS - ELEVATOR APARTMENTS",
        "17 CONDO COOPS", "47 CONDO NON-BUSINESS STORAGE", "07 RENTALS - WALKUP APARTMENTS"])
    kept, _ = clean.keep_residential(sales)
    assert kept["tenure"].tolist() == ["coop", "condo", "coop"]


def test_package_deals_collapse_to_one_row():
    sales = _sales(
        address=["50 FRANKLIN STREET, 2A", "50 FRANKLIN STREET, 2B", "50 FRANKLIN STREET, 3A"],
        bbl=["1001721001", "1001721002", "1001721003"],
        sale_price=[3_000_000, 3_000_000, 900_000],
    )
    kept, summary = clean.collapse_package_deals(sales)
    assert len(kept) == 2
    assert kept["n_in_deal"].tolist() == [2, 1]
    assert summary["deals"] == 1


def test_apartment_from_field_or_address():
    apartment = pd.Series(["APT 6D", None, " #12b ", ""])
    address = pd.Series(["1 MAIN ST", "232 EAST 6TH STREET, 6D", "X", "10 PARK AVE"])
    assert clean.normalize_apartment(apartment, address).tolist()[:3] == ["6D", "6D", "12B"]
    assert pd.isna(clean.normalize_apartment(apartment, address).iloc[3])


def test_unit_id_uses_bbl_for_condos_and_apartment_for_coops():
    sales = _sales(bbl=["1001721001", "1004610024", "1004610024"],
                   address=["50 FRANKLIN ST, 2A", "232 E 6 ST, 6D", "232 E 6 ST"])
    sales["tenure"] = ["condo", "coop", "coop"]
    parsed, summary = clean.parse_units(sales)
    assert parsed["unit_id"].tolist()[:2] == ["1001721001", "1004610024-6D"]
    assert summary["missing_unit_id"] == 1


def test_condo_units_get_pluto_attributes_through_billing_bbl():
    sales = _sales(bbl=["1001721001", "1004610024"], year_built=[0, 0])
    pluto = pd.DataFrame({"bbl": ["1001727501", "1004610024"], "lotarea": [5000, 2500],
                          "numfloors": [12, 6], "unitsres": [40, 20], "yearbuilt": [2007, 0]})
    units = pd.DataFrame({"unit_bbl": ["1001721001"], "condo_base_bbl_key": ["k1"]})
    billing = pd.DataFrame({"condo_base_bbl_key": ["k1"], "condo_billing_bbl": ["1001727501"]})
    joined, summary = clean.attach_pluto(sales, pluto, units, billing)
    assert joined["lot_area"].tolist() == [5000, 2500]
    assert joined["year_built"].iloc[0] == 2007
    assert pd.isna(joined["year_built"].iloc[1])
    assert summary["year_built_filled"] == 1
    assert joined["year_built_source"].tolist() == ["pluto", "missing"]

def test_formal_numeric_correction_preserves_valid_zero_counts():
    frame = _sales(year_built=[190.,2030.,1920.], sale_date=pd.to_datetime(['2025-01-01']*3))
    frame['pluto_year_built']=[float('nan'),1990.,1920.]
    frame['building_units']=[0.,10.,-2.]
    frame['residential_units']=[0.,1.,-1.]
    fixed, log=clean.correct_numeric_fields(frame)
    assert pd.isna(fixed.year_built.iloc[0])
    assert fixed.year_built.iloc[1]==1990
    assert fixed.residential_units.iloc[0]==0
    assert pd.isna(fixed.residential_units.iloc[2])
    assert log['corrections']['year_built']==2
