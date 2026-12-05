"""Tests for src/zone.py, on a unit-square stand-in for the toll zone.

Run from final_nyc/:

    pytest tests/test_zone.py -v
"""
import pandas as pd
import pytest
from shapely.geometry import box

from src import zone


SQUARE = box(0, 0, 1, 1)


def _sales(lon, lat, borough, board):
    return pd.DataFrame({"longitude": lon, "latitude": lat, "borough": borough,
                         "community_board": board})


def test_point_in_polygon_with_missing_coordinates():
    result = zone.in_zone(pd.Series([0.5, 2.0, None]), pd.Series([0.5, 0.5, 0.5]), SQUARE)
    assert result.iloc[0] is True or bool(result.iloc[0])
    assert not result.iloc[1]
    assert pd.isna(result.iloc[2])


def test_groups_follow_polygon_then_board_proxy():
    sales = _sales(
        lon=[0.5, 1.5, None, 1.5, 1.5, 1.5],
        lat=[0.5, 0.5, None, 0.5, 0.5, 0.5],
        borough=["1", "1", "1", "1", "3", "3"],
        board=["105", "107", "102", "110", "302", "301"],
    )
    tagged, summary = zone.assign_groups(sales, SQUARE)
    assert tagged["group"].tolist() == ["zone", "comparison", "zone", "other", "backup", "other"]
    assert tagged["zone_source"].tolist()[:3] == ["polygon", "polygon", "board_proxy"]


def test_edge_buffer_is_sensitivity_not_main_zone():
    near = 1 + zone.ZONE_BUFFER_DEG / 2
    sales = _sales(lon=[near, near], lat=[0.5, 0.5], borough=["1", "1"], board=["101", "107"])
    tagged, summary = zone.assign_groups(sales, SQUARE)
    assert tagged["zone_source"].tolist() == ["edge_buffer", "polygon"]
    # Main assignment: official polygon only — the near-edge CB 101 sale is out.
    assert tagged["group"].tolist() == ["other", "comparison"]
    assert tagged["group_buffered"].tolist() == ["zone", "comparison"]
    assert summary["main_assignment"] == "official_polygon"
    assert summary["edge_buffer_sales"] == 1


def test_boundary_distance_is_signed_and_in_metres():
    # A 0.01-degree square near Manhattan's latitude.
    square = box(-74.0, 40.75, -73.99, 40.76)
    lon = pd.Series([-73.995, -73.98, None])
    lat = pd.Series([40.755, 40.755, 40.755])
    distance = zone.boundary_distance_m(lon, lat, square)
    # Centre: 0.005 degrees of longitude to the nearest edge, negative inside.
    assert distance.iloc[0] == pytest.approx(-0.005 * zone.METRES_PER_DEG_LON, rel=1e-6)
    # 0.01 degrees east of the east edge, positive outside.
    assert distance.iloc[1] == pytest.approx(0.01 * zone.METRES_PER_DEG_LON, rel=1e-6)
    assert pd.isna(distance.iloc[2])
