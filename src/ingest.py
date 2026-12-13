"""
NYC congestion pricing and Manhattan sale prices - ingestion step.

Pulls every raw input from the NYC and NY State open data portals
(Socrata) and saves it to data/bronze/ (the bronze layer) unchanged apart from column types:

    raw_sales.parquet     - Citywide Annualized Calendar Sales (w2pb-icbu):
                            all of Manhattan plus the backup comparison
                            boards (Downtown Brooklyn BK 302, Long Island
                            City QN 402), 2019-2025
    zone_polygon.geojson  - MTA Central Business District geofence
                            (srxy-5nxn on data.ny.gov)
    pluto.parquet         - MapPLUTO building attributes (64uk-42ks) for
                            the same areas
    condo_units.parquet   - condo unit BBL -> condo key (eguu-7ie3)
    condo_billing.parquet - condo key -> billing BBL (p8u6-a6it)
    311/YYYY-MM.parquet   - 311 service requests (erm2-nwe9), one file per
                            month, for the boards the study uses; pulled
                            separately with `python -m src.ingest --311`

Condo sales are recorded on the unit BBL (lots 1001+), but MapPLUTO has
one row per condo on its billing BBL (lots 75xx). The two condo tables
bridge the two so condo sales can get building attributes too.

A free Socrata app token raises the rate limit. Put it in the
SOCRATA_APP_TOKEN environment variable; the pull works without one, only
more slowly.

Functions:
    normalize_bbl     - 10-digit BBL string from any BBL-like value
    fetch_paged       - page through one Socrata query
    pull_sales        - sales for the study areas and years
    pull_zone_polygon - the toll zone polygon as GeoJSON
    pull_pluto        - MapPLUTO rows for the study areas
    pull_condo_tables - the two condo bridge tables
    pull_311          - 311 requests month by month, skipping months on disk
    run_ingestion     - all of the above except 311, then write data/bronze/

Every function that changes data returns a tuple: (result, summary_dict).

Author: Jerry Sun
Course: ALY6630
Date: 2026-11-02
"""

# Standard library imports
import json
import os
import sys
import time
from pathlib import Path

# Third-party imports
import pandas as pd
import requests

# Local imports
from src import layers


PROJECT_DIR = Path(__file__).resolve().parents[1]
BRONZE_DIR = layers.BRONZE_DIR
SALES_PATH = BRONZE_DIR / "raw_sales.parquet"
ZONE_PATH = BRONZE_DIR / "zone_polygon.geojson"
PLUTO_PATH = BRONZE_DIR / "pluto.parquet"
CONDO_UNITS_PATH = BRONZE_DIR / "condo_units.parquet"
CONDO_BILLING_PATH = BRONZE_DIR / "condo_billing.parquet"
BRONZE_311_DIR = BRONZE_DIR / "311"

NYC_DOMAIN = "https://data.cityofnewyork.us/resource"
NYS_DOMAIN = "https://data.ny.gov/resource"
SALES_ID = "w2pb-icbu"
ZONE_ID = "srxy-5nxn"
PLUTO_ID = "64uk-42ks"
CONDO_UNITS_ID = "eguu-7ie3"
CONDO_BILLING_ID = "p8u6-a6it"
SERVICE_311_ID = "erm2-nwe9"

FIRST_DATE = "2019-01-01"
LAST_DATE = "2025-12-31"
PAGE_SIZE = 50_000
REQUEST_TIMEOUT = 180
# Unauthenticated Socrata calls are throttled (HTTP 429); back off and retry.
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRIES = 6
BACKOFF_SECONDS = 5

# Backup comparison areas outside Manhattan: (sales borough code, community board).
BACKUP_BOARDS = [("3", "302"), ("4", "402")]
# MapPLUTO uses letter borough codes.
PLUTO_BOROUGHS = {"1": "MN", "3": "BK", "4": "QN"}

SALES_NUMERIC = [
    "residential_units", "commercial_units", "total_units", "land_square_feet",
    "gross_square_feet", "year_built", "sale_price", "latitude", "longitude",
]
PLUTO_COLUMNS = ["bbl", "borough", "cd", "lotarea", "numfloors", "unitsres",
                 "unitstotal", "yearbuilt", "condono"]

# 311 starts on 2020-01-01 (erm2-nwe9 is "from 2020 to present").
FIRST_311_MONTH = "2020-01"
LAST_311_MONTH = "2026-09"
# 311 labels boards as "03 MANHATTAN". Only the boards the study uses are
# pulled: Manhattan 1-8 (zone + UWS/UES) and the two backup boards.
BOARDS_311 = [f"{n:02d} MANHATTAN" for n in range(1, 9)] + ["02 BROOKLYN", "02 QUEENS"]
COLUMNS_311 = ["created_date", "complaint_type", "descriptor", "location_type",
               "incident_address", "incident_zip", "borough", "community_board",
               "latitude", "longitude", "resolution_description"]


# ---------------------------------------------------------------------------
# 1. Helpers
# ---------------------------------------------------------------------------
def normalize_bbl(values):
    """
    Turn BBL-like values into 10-digit strings.

    MapPLUTO publishes BBL as "1020660059.00000000"; the sales table uses
    "1020660059". Missing or malformed values become <NA>.

    Parameters
    ----------
    values : pd.Series

    Returns
    -------
    pd.Series of string dtype
    """
    text = values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    return text.where(text.str.fullmatch(r"\d{10}"), pd.NA)


def _headers():
    token = os.environ.get("SOCRATA_APP_TOKEN")
    return {"X-App-Token": token} if token else {}


def _get(session, url, params, sleep=time.sleep):
    """GET with retries on throttling and server errors."""
    for attempt in range(MAX_RETRIES):
        response = session.get(url, params=params, headers=_headers(), timeout=REQUEST_TIMEOUT)
        if getattr(response, "status_code", 200) not in RETRY_STATUSES:
            break
        sleep(BACKOFF_SECONDS * 2 ** attempt)
    response.raise_for_status()
    return response


def fetch_paged(url, params, page_size=PAGE_SIZE, session=None):
    """
    Read every row of one Socrata query, PAGE_SIZE rows per call.

    Rows are ordered by the internal row id so paging is stable.

    Parameters
    ----------
    url : str
        Full resource URL, e.g. ".../resource/w2pb-icbu.json".
    params : dict
        SoQL parameters ($where, $select, ...); $limit, $offset and
        $order are added here.
    page_size : int
    session : requests.Session, optional
        Injected in tests.

    Returns
    -------
    tuple (pd.DataFrame, dict)
        All rows as text columns, and {"rows": n, "pages": k}.
    """
    session = session or requests.Session()
    frames, offset, pages = [], 0, 0
    while True:
        page_params = {**params, "$limit": page_size, "$offset": offset, "$order": ":id"}
        rows = _get(session, url, page_params).json()
        pages += 1
        if rows:
            frames.append(pd.DataFrame(rows))
        if len(rows) < page_size:
            break
        offset += page_size
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return data, {"rows": len(data), "pages": pages}


def _area_filter(board_field, borough_codes=None):
    """
    SoQL condition: all of Manhattan, or one of the backup boards.

    borough_codes maps the sales borough code ("1", "3", "4") to the code
    the queried table uses (MapPLUTO uses "MN", "BK", "QN").
    """
    code = (borough_codes or {}).get
    parts = [f"borough = '{code('1', '1')}'"]
    for borough, board in BACKUP_BOARDS:
        parts.append(f"(borough = '{code(borough, borough)}' AND {board_field} = '{board}')")
    return "(" + " OR ".join(parts) + ")"


# ---------------------------------------------------------------------------
# 2. Pulls
# ---------------------------------------------------------------------------
def pull_sales(session=None):
    """
    Sales in Manhattan and the backup boards, FIRST_DATE to LAST_DATE.

    Returns
    -------
    tuple (pd.DataFrame, dict)
        Raw sales with numeric columns, a parsed sale_date and a
        normalized bbl; summary with row count and pages.
    """
    where = (f"{_area_filter('community_board')} AND sale_date between "
             f"'{FIRST_DATE}T00:00:00' and '{LAST_DATE}T23:59:59'")
    sales, summary = fetch_paged(f"{NYC_DOMAIN}/{SALES_ID}.json", {"$where": where}, session=session)
    for column in SALES_NUMERIC:
        if column in sales:
            sales[column] = pd.to_numeric(sales[column], errors="coerce")
    sales["sale_date"] = pd.to_datetime(sales["sale_date"])
    sales["bbl"] = normalize_bbl(sales["bbl"])
    summary["by_borough"] = sales["borough"].value_counts().to_dict()
    return sales, summary


def pull_zone_polygon(session=None):
    """
    The MTA toll zone as a GeoJSON geometry dict (one Polygon).

    Returns
    -------
    tuple (dict, dict)
        The geometry, and {"type", "vertices"}.
    """
    session = session or requests.Session()
    geometry = _get(session, f"{NYS_DOMAIN}/{ZONE_ID}.json", {}).json()[0]["polygon"]
    vertices = sum(len(ring) for ring in geometry["coordinates"])
    return geometry, {"type": geometry["type"], "vertices": vertices}


def pull_pluto(session=None):
    """
    MapPLUTO building attributes for Manhattan and the backup boards.

    Returns
    -------
    tuple (pd.DataFrame, dict)
    """
    where = _area_filter("cd", PLUTO_BOROUGHS)
    params = {"$select": ",".join(PLUTO_COLUMNS), "$where": where}
    pluto, summary = fetch_paged(f"{NYC_DOMAIN}/{PLUTO_ID}.json", params, session=session)
    pluto["bbl"] = normalize_bbl(pluto["bbl"])
    for column in ["lotarea", "numfloors", "unitsres", "unitstotal", "yearbuilt"]:
        pluto[column] = pd.to_numeric(pluto[column], errors="coerce")
    return pluto, summary


def pull_condo_tables(session=None):
    """
    The condo unit table and the condo billing table for the study boroughs.

    Returns
    -------
    tuple ((pd.DataFrame, pd.DataFrame), dict)
        (units: unit_bbl -> condo_base_bbl_key,
         billing: condo_base_bbl_key -> condo_billing_bbl)
    """
    boroughs = ", ".join(f"'{b}'" for b in PLUTO_BOROUGHS)
    units, unit_summary = fetch_paged(
        f"{NYC_DOMAIN}/{CONDO_UNITS_ID}.json",
        {"$select": "unit_bbl,condo_base_bbl_key", "$where": f"unit_boro in ({boroughs})"},
        session=session,
    )
    billing, billing_summary = fetch_paged(
        f"{NYC_DOMAIN}/{CONDO_BILLING_ID}.json",
        {"$select": "condo_base_bbl_key,condo_billing_bbl",
         "$where": f"condo_base_boro in ({boroughs})"},
        session=session,
    )
    units["unit_bbl"] = normalize_bbl(units["unit_bbl"])
    billing["condo_billing_bbl"] = normalize_bbl(billing["condo_billing_bbl"])
    return (units, billing), {"units": unit_summary, "billing": billing_summary}


def pull_311(raw_dir=BRONZE_311_DIR, first=FIRST_311_MONTH, last=LAST_311_MONTH, session=None):
    """
    311 requests for BOARDS_311, one parquet file per month.

    Months already on disk are skipped, so an interrupted pull resumes
    where it stopped. A month is written only once all its pages are read.

    Returns
    -------
    dict
        {"months_pulled", "months_skipped", "rows_pulled"}
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    boards = ", ".join(f"'{b}'" for b in BOARDS_311)
    summary = {"months_pulled": 0, "months_skipped": 0, "rows_pulled": 0}
    for month in pd.period_range(first, last, freq="M"):
        path = raw_dir / f"{month}.parquet"
        if path.exists():
            summary["months_skipped"] += 1
            continue
        start, end = month.start_time, month.end_time
        where = (f"community_board in ({boards}) AND created_date between "
                 f"'{start:%Y-%m-%dT%H:%M:%S}' and '{end:%Y-%m-%dT%H:%M:%S}'")
        rows, page_summary = fetch_paged(f"{NYC_DOMAIN}/{SERVICE_311_ID}.json",
                                         {"$select": ",".join(COLUMNS_311), "$where": where},
                                         session=session)
        rows = rows.reindex(columns=COLUMNS_311)
        rows.astype("string").to_parquet(path, index=False)
        summary["months_pulled"] += 1
        summary["rows_pulled"] += page_summary["rows"]
        print(f"311 {month}: {page_summary['rows']:,} rows", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. Run everything
# ---------------------------------------------------------------------------
def run_ingestion(raw_dir=BRONZE_DIR):
    """
    Pull every source and write it to raw_dir.

    Returns
    -------
    dict
        One summary per source.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    sales, summary["sales"] = pull_sales()
    sales.to_parquet(raw_dir / SALES_PATH.name, index=False)

    zone, summary["zone"] = pull_zone_polygon()
    (raw_dir / ZONE_PATH.name).write_text(json.dumps(zone))

    pluto, summary["pluto"] = pull_pluto()
    pluto.to_parquet(raw_dir / PLUTO_PATH.name, index=False)

    (units, billing), summary["condo"] = pull_condo_tables()
    units.to_parquet(raw_dir / CONDO_UNITS_PATH.name, index=False)
    billing.to_parquet(raw_dir / CONDO_BILLING_PATH.name, index=False)

    return summary


if __name__ == "__main__":
    result = pull_311() if "--311" in sys.argv else run_ingestion()
    print(json.dumps(result, indent=2, default=str))
    sys.exit(0)
