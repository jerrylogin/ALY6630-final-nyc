"""
NYC congestion pricing and Manhattan sale prices - zone assignment.

Tags every clean sale with its study group:

    zone        inside the MTA toll zone polygon (Manhattan below 60th St)
    comparison  Upper West Side (MN 107) or Upper East Side (MN 108), outside the polygon
    backup      Downtown Brooklyn (BK 302) or Long Island City (QN 402)
    other       everything else (e.g. Harlem, Washington Heights); not used

Main assignment uses the official geofence only (plus a community-board
proxy when coordinates are missing). The geofence follows tolled streets
and leaves out West Side Highway / FDR edges, so about 2,150 CB 101-106
sales geocode just outside it. Those sales are flagged as edge_buffer and
enter group_buffered for sensitivity only — they are not in the main zone.

Functions:
    load_zone_polygon - shapely polygon from data/raw/zone_polygon.geojson
    in_zone           - point-in-polygon for longitude/latitude columns
    boundary_distance_m - signed distance to the polygon edge in metres
    assign_groups     - in_zone, group, group_buffered, zone_source, ...
    run_zone          - all of the above on the clean table

Author: Jerry Sun
Course: ALY6630
Date: 2026-11-02
"""

# Standard library imports
import json
import sys
from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

# Local imports
from src import clean, ingest


PROJECT_DIR = Path(__file__).resolve().parents[1]
ZONED_PATH = PROJECT_DIR / "data" / "processed" / "sales_zoned.parquet"
ZONE_SUMMARY_PATH = PROJECT_DIR / "reports" / "zone_summary.json"

ZONE_PROXY_BOARDS = {"101", "102", "103", "104", "105", "106"}
COMPARISON_BOARDS = {"107", "108"}
BACKUP_BOARDS = {(borough, board) for borough, board in ingest.BACKUP_BOARDS}
# About 330 m east-west and 440 m north-south at Manhattan's latitude.
ZONE_BUFFER_DEG = 0.004
# Local metres per degree at Manhattan's latitude (error under 0.5% here).
LATITUDE_0 = 40.75
METRES_PER_DEG_LAT = 110_540
METRES_PER_DEG_LON = 111_320 * np.cos(np.radians(LATITUDE_0))


def load_zone_polygon(path=ingest.ZONE_PATH):
    """The toll zone polygon, prepared for fast repeated tests."""
    polygon = shape(json.loads(Path(path).read_text()))
    shapely.prepare(polygon)
    return polygon


def in_zone(longitude, latitude, polygon):
    """
    True where the point is inside the polygon, <NA> where a coordinate
    is missing.
    """
    lon = longitude.to_numpy(dtype=float, na_value=np.nan)
    lat = latitude.to_numpy(dtype=float, na_value=np.nan)
    inside = shapely.contains_xy(polygon, lon, lat)
    result = pd.Series(inside, index=longitude.index, dtype="boolean")
    return result.mask(np.isnan(lon) | np.isnan(lat))


def boundary_distance_m(longitude, latitude, polygon):
    """
    Signed distance from each point to the polygon edge, in metres:
    negative inside the polygon, positive outside, NaN without coordinates.

    Degrees are scaled to local metres at LATITUDE_0, which is accurate
    enough over the few kilometres of the study area.
    """
    scale = np.array([METRES_PER_DEG_LON, METRES_PER_DEG_LAT])
    polygon_m = shapely.transform(polygon, lambda xy: xy * scale)
    lon = longitude.to_numpy(dtype=float, na_value=np.nan)
    lat = latitude.to_numpy(dtype=float, na_value=np.nan)
    points = shapely.points(lon * scale[0], lat * scale[1])
    distance = shapely.distance(polygon_m.boundary, points)
    inside = shapely.contains(polygon_m, points)
    signed = np.where(inside, -distance, distance)
    signed[np.isnan(lon) | np.isnan(lat)] = np.nan
    return pd.Series(signed, index=longitude.index)


def _label_groups(in_zone_flag, manhattan, board, is_backup):
    """Map a boolean in-zone flag to zone / comparison / backup / other."""
    return np.select(
        [in_zone_flag, manhattan & board.isin(COMPARISON_BOARDS), is_backup],
        ["zone", "comparison", "backup"],
        default="other",
    )


def assign_groups(sales, polygon):
    """
    Add in_zone, in_zone_buffered, zone_proxy, zone_source, group and
    group_buffered.

    Main `group` uses the official polygon only (board proxy if no
    coordinates). `group_buffered` adds the 0.004° edge band for CB 101-106.

    Returns
    -------
    tuple (pd.DataFrame, dict)
    """
    sales = sales.copy()
    board = sales["community_board"].astype("string")
    manhattan = sales["borough"].astype("string") == "1"

    sales["zone_proxy"] = manhattan & board.isin(ZONE_PROXY_BOARDS)
    polygon_flag = in_zone(sales["longitude"], sales["latitude"], polygon)
    edge_flag = in_zone(
        sales["longitude"], sales["latitude"], polygon.buffer(ZONE_BUFFER_DEG)
    )
    on_edge = (~polygon_flag & edge_flag & sales["zone_proxy"]).fillna(False)

    sales["zone_source"] = np.select(
        [polygon_flag.isna(), on_edge],
        ["board_proxy", "edge_buffer"],
        default="polygon",
    )
    # Main treatment: official polygon (or board proxy when coords missing).
    sales["in_zone"] = (
        polygon_flag.fillna(sales["zone_proxy"]) & manhattan
    ).astype(bool)
    sales["in_zone_buffered"] = (
        (polygon_flag | on_edge).fillna(sales["zone_proxy"]) & manhattan
    ).astype(bool)

    pairs = list(zip(sales["borough"].astype("string"), board))
    is_backup = pd.Series([pair in BACKUP_BOARDS for pair in pairs], index=sales.index)
    sales["group"] = _label_groups(sales["in_zone"], manhattan, board, is_backup)
    sales["group_buffered"] = _label_groups(
        sales["in_zone_buffered"], manhattan, board, is_backup
    )

    checked = manhattan & polygon_flag.notna()
    # 59th–60th St strip: inside the official polygon but in CB 107/108.
    strip = checked & polygon_flag.fillna(False) & board.isin(COMPARISON_BOARDS)
    summary = {
        "main_assignment": "official_polygon",
        "groups": sales["group"].value_counts().to_dict(),
        "groups_buffered": sales["group_buffered"].value_counts().to_dict(),
        "zone_source": sales["zone_source"].value_counts().to_dict(),
        "edge_buffer_sales": int(on_edge.sum()),
        "polygon_vs_proxy_disagree": int(strip.sum()),
        "disagree_by_board": board[strip].value_counts().to_dict(),
    }
    return sales, summary


def run_zone(clean_path=clean.CLEAN_PATH, out_path=ZONED_PATH, summary_path=ZONE_SUMMARY_PATH):
    """Assign groups to the clean table and write the result."""
    sales = pd.read_parquet(clean_path)
    sales, summary = assign_groups(sales, load_zone_polygon())
    sales.to_parquet(out_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    return sales, summary


if __name__ == "__main__":
    _, zone_summary = run_zone()
    print(json.dumps(zone_summary, indent=2, default=str))
    sys.exit(0)
