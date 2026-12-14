"""
NYC congestion pricing and Manhattan sale prices - cleaning step.

Turns data/bronze/raw_sales.parquet (bronze) into one row per residential market
sale, with building attributes from MapPLUTO attached. Each step returns
(frame, summary) so run_cleaning can write a cleaning log of how many
rows were kept and why.

Steps (PLAN.md, "Clean"):
    1. keep_market_sales      - sale price over $10,000
    2. keep_residential       - condo and co-op categories 09/10/12/13/15/17
    3. collapse_package_deals - one row per building + date + price
    4. flag_low_prices        - below the 1st percentile of price per unit
    5. parse_units            - apartment number and unit_id for repeat sales
    6. attach_pluto           - lot area, floors, units, year built by BBL
                                (condo unit BBLs go through the billing BBL)

Functions:
    category_code, normalize_apartment - small helpers used by the steps
    run_cleaning                       - every step, then write the outputs

Author: Jerry Sun
Course: ALY6630
Date: 2026-11-02
"""

# Standard library imports
import json
import sys
from pathlib import Path

# Third-party imports
import pandas as pd

# Local imports
from src import ingest, layers


PROJECT_DIR = Path(__file__).resolve().parents[1]
CLEAN_PATH = layers.SILVER_DIR / "sales_clean.parquet"
CLEANING_LOG_PATH = PROJECT_DIR / "reports" / "cleaning_log.json"

MIN_MARKET_PRICE = 10_000
LOW_PRICE_QUANTILE = 0.01

# DOF building class category code -> tenure. "17 CONDO COOPS" are
# co-op apartments in buildings organised as condos; they trade as co-ops.
RESIDENTIAL_CATEGORIES = {
    "09": "coop",   # co-ops, walk-up
    "10": "coop",   # co-ops, elevator
    "17": "coop",   # condo co-ops
    "12": "condo",  # condos, walk-up
    "13": "condo",  # condos, elevator
    "15": "condo",  # condos, 2-10 unit residential
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def category_code(categories):
    """
    The two-digit code at the start of building_class_category.

    The published text varies ("13 CONDOS - ELEVATOR APARTMENTS" and
    "13  CONDOS - ELEVATOR APARTMENTS" both occur), the code does not.
    """
    return categories.astype("string").str.extract(r"^\s*(\d{2})", expand=False)


def normalize_apartment(apartment, address):
    """
    Apartment number in one spelling, taken from apartment_number or,
    when that is blank, from the part of the address after the comma.

    "APT 6D", "#6D", " 6d " -> "6D". Blank stays <NA>.
    """
    apt = apartment.astype("string")
    from_address = address.astype("string").str.extract(r",\s*(.+)$", expand=False)
    apt = apt.where(apt.str.strip().fillna("") != "", from_address)
    apt = (apt.str.upper()
              .str.replace(r"^(APT\.?|UNIT|#)\s*", "", regex=True)
              .str.replace(r"[\s#\-]", "", regex=True))
    return apt.where(apt.fillna("") != "", pd.NA)


def _step(name, before, after, **extra):
    return {"step": name, "rows_in": int(before), "rows_out": int(after),
            "dropped": int(before - after), **extra}


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def keep_market_sales(sales, min_price=MIN_MARKET_PRICE):
    """Drop transfers at $10,000 or less (deeds between relatives, etc.)."""
    kept = sales[sales["sale_price"] > min_price].copy()
    return kept, _step("keep_market_sales", len(sales), len(kept))


def keep_residential(sales):
    """Keep condo and co-op apartment categories; add category_code and tenure."""
    sales = sales.copy()
    sales["category_code"] = category_code(sales["building_class_category"])
    kept = sales[sales["category_code"].isin(list(RESIDENTIAL_CATEGORIES))].copy()
    kept["tenure"] = kept["category_code"].map(RESIDENTIAL_CATEGORIES)
    return kept, _step("keep_residential", len(sales), len(kept),
                       by_category=kept["category_code"].value_counts().to_dict())


def collapse_package_deals(sales):
    """
    One record per package deal.

    A package deal is several units sold together on one deed: each unit
    appears with the full deal price. Rows that share borough, block,
    street address (before the comma), sale date and price are collapsed
    to their first row; n_in_deal records how many there were.
    """
    sales = sales.copy()
    sales["street_address"] = (sales["address"].astype("string")
                               .str.split(",").str[0].str.strip().str.upper())
    keys = ["borough", "block", "street_address", "sale_date", "sale_price"]
    sales["n_in_deal"] = sales.groupby(keys, dropna=False)["sale_price"].transform("size")
    kept = sales.drop_duplicates(keys).copy()
    return kept, _step("collapse_package_deals", len(sales), len(kept),
                       deals=int((kept["n_in_deal"] > 1).sum()))


def flag_low_prices(sales, quantile=LOW_PRICE_QUANTILE):
    """
    Flag (do not drop) prices below the 1st percentile of price per unit
    within each building class category.
    """
    sales = sales.copy()
    per_unit = sales["sale_price"] / sales["n_in_deal"].clip(lower=1)
    cutoff = per_unit.groupby(sales["category_code"]).transform(lambda s: s.quantile(quantile))
    sales["low_price_flag"] = per_unit < cutoff
    return sales, _step("flag_low_prices", len(sales), len(sales),
                        flagged=int(sales["low_price_flag"].sum()))


def parse_units(sales):
    """
    Apartment number and unit_id = BBL + apartment.

    For condos the BBL already identifies the unit; for co-ops it is the
    building, so the apartment number is what tells two units apart.
    Co-op sales without an apartment number get no unit_id.
    """
    sales = sales.copy()
    sales["apartment"] = normalize_apartment(sales.get("apartment_number", pd.Series(pd.NA, index=sales.index)),
                                             sales["address"])
    condo_id = sales["bbl"]
    coop_id = sales["bbl"] + "-" + sales["apartment"]
    sales["unit_id"] = condo_id.where(sales["tenure"] == "condo", coop_id)
    return sales, _step("parse_units", len(sales), len(sales),
                        missing_unit_id=int(sales["unit_id"].isna().sum()))


def attach_pluto(sales, pluto, condo_units, condo_billing):
    """
    Join MapPLUTO building attributes.

    building_bbl is the BBL that MapPLUTO knows: the sale BBL for co-ops,
    and the condo billing BBL (via the two condo tables) for condo units.
    Year built 0 becomes missing and is then filled from MapPLUTO;
    year_built_source records "sales", "pluto" or "missing".
    """
    sales = sales.copy()
    bridge = (condo_units.dropna(subset=["unit_bbl"])
              .drop_duplicates("unit_bbl")
              .merge(condo_billing.drop_duplicates("condo_base_bbl_key"),
                     on="condo_base_bbl_key", how="left")
              .set_index("unit_bbl")["condo_billing_bbl"])
    sales["building_bbl"] = sales["bbl"].map(bridge).fillna(sales["bbl"])

    attributes = (pluto.drop_duplicates("bbl")
                  .set_index("bbl")[["lotarea", "numfloors", "unitsres", "yearbuilt"]]
                  .rename(columns={"lotarea": "lot_area", "numfloors": "building_floors",
                                   "unitsres": "building_units", "yearbuilt": "pluto_year_built"}))
    sales = sales.join(attributes, on="building_bbl")

    sales["year_built"] = sales["year_built"].where(sales["year_built"] > 0)
    pluto_year = sales["pluto_year_built"].where(sales["pluto_year_built"] > 0)
    filled = sales["year_built"].isna() & pluto_year.notna()
    sales["year_built"] = sales["year_built"].fillna(pluto_year)
    # Sales-file year built is recorded with the sale; MapPLUTO is the
    # current snapshot, so keep track of which one each value came from.
    sales["year_built_source"] = "missing"
    sales.loc[sales["year_built"].notna(), "year_built_source"] = "sales"
    sales.loc[filled, "year_built_source"] = "pluto"
    return sales, _step("attach_pluto", len(sales), len(sales),
                        matched=int(sales["lot_area"].notna().sum()),
                        year_built_filled=int(filled.sum()),
                        year_built_missing=int(sales["year_built"].isna().sum()))


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def correct_numeric_fields(sales):
    """Invalidate impossible measurements before downstream features are built.

    Preserve legitimate zero unit counts; zero square footage is unavailable.
    Never substitute building dimensions for apartment dimensions.
    """
    out = sales.copy()
    counts = {}
    year = out["sale_date"].dt.year
    invalid = out["year_built"].notna() & ~out["year_built"].between(1800, year)
    replacement = out["pluto_year_built"].where(out["pluto_year_built"].between(1800, year))
    example_cols = [c for c in ("year_built", "pluto_year_built", "sale_date", "sale_price") if c in out]
    examples = out.loc[invalid, example_cols].head(5).copy()
    examples["year"] = year.loc[examples.index]
    examples["sale_date"] = examples["sale_date"].astype(str)
    examples = examples.astype(object).where(examples.notna(), None).to_dict("records")
    year_filled = int((invalid & replacement.notna()).sum())
    out.loc[invalid, "year_built"] = replacement[invalid]
    if "year_built_source" in out:
        out.loc[invalid, "year_built_source"] = "missing"
        out.loc[invalid & replacement.notna(), "year_built_source"] = "pluto"
    counts["year_built"] = int(invalid.sum())
    for col in ("building_floors", "building_units", "lot_area", "gross_square_feet",
                "land_square_feet", "residential_units", "commercial_units", "total_units",
                "latitude", "longitude"):
        if col not in out:
            continue
        v = out[col]
        if col in ("latitude", "longitude"):
            lo, hi = (40.4, 41.0) if col == "latitude" else (-74.3, -73.6)
            bad = v.notna() & ~v.between(lo, hi)
        elif col in ("building_floors", "building_units", "lot_area"):
            bad = v.notna() & (v <= 0)
        else:
            bad = v.notna() & (v < 0)
        counts[col] = int(bad.sum())
        out.loc[bad, col] = pd.NA
    return out, _step("correct_numeric_fields", len(sales), len(out), corrections=counts, year_filled_from_pluto=year_filled,
                     year_examples=examples, sale_price_nonpositive=int((out["sale_price"] <= 0).sum()) if "sale_price" in out else 0)


def run_cleaning(raw_dir=ingest.BRONZE_DIR, out_path=CLEAN_PATH, log_path=CLEANING_LOG_PATH):
    """
    Every cleaning step on the raw files; write the clean table and the log.

    Returns
    -------
    tuple (pd.DataFrame, list of dict)
    """
    sales = pd.read_parquet(raw_dir / ingest.SALES_PATH.name)
    pluto = pd.read_parquet(raw_dir / ingest.PLUTO_PATH.name)
    units = pd.read_parquet(raw_dir / ingest.CONDO_UNITS_PATH.name)
    billing = pd.read_parquet(raw_dir / ingest.CONDO_BILLING_PATH.name)

    log = [{"step": "raw", "rows_out": len(sales)}]
    for step in (keep_market_sales, keep_residential, collapse_package_deals,
                 flag_low_prices, parse_units):
        sales, summary = step(sales)
        log.append(summary)
    sales, summary = attach_pluto(sales, pluto, units, billing)
    log.append(summary)
    sales, summary = correct_numeric_fields(sales)
    log.append(summary)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sales.to_parquet(out_path, index=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2, default=str))
    return sales, log


if __name__ == "__main__":
    _, cleaning_log = run_cleaning()
    print(json.dumps(cleaning_log, indent=2, default=str))
    sys.exit(0)
