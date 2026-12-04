"""Tests for src/ingest.py with a fake HTTP session (no network).

Run from final_nyc/:

    pytest tests/test_ingest.py -v
"""
import pandas as pd

from src import ingest


class FakeResponse:
    def __init__(self, rows):
        self._rows = rows

    def raise_for_status(self):
        pass

    def json(self):
        return self._rows


class FakeSession:
    """Serves `total` numbered rows, honoring $limit and $offset."""

    def __init__(self, total):
        self.total = total
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(params)
        start, size = params["$offset"], params["$limit"]
        return FakeResponse([{"i": str(i)} for i in range(start, min(start + size, self.total))])


def test_fetch_paged_reads_every_page():
    session = FakeSession(total=25)
    data, summary = ingest.fetch_paged("http://x", {"$where": "1=1"}, page_size=10, session=session)
    assert data["i"].astype(int).tolist() == list(range(25))
    assert summary == {"rows": 25, "pages": 3}
    assert all(call["$order"] == ":id" for call in session.calls)


def test_fetch_paged_stops_on_an_exact_multiple():
    data, summary = ingest.fetch_paged("http://x", {}, page_size=10, session=FakeSession(total=20))
    assert len(data) == 20 and summary["pages"] == 3


def test_normalize_bbl_handles_pluto_decimals():
    values = pd.Series(["1020660059.00000000", "1004610024", "12", None])
    result = ingest.normalize_bbl(values)
    assert result.tolist()[:2] == ["1020660059", "1004610024"]
    assert result.iloc[2:].isna().all()


def test_area_filter_uses_each_tables_borough_codes():
    sales_where = ingest._area_filter("community_board")
    pluto_where = ingest._area_filter("cd", ingest.PLUTO_BOROUGHS)
    assert "borough = '1'" in sales_where and "community_board = '302'" in sales_where
    assert "borough = 'MN'" in pluto_where and "(borough = 'QN' AND cd = '402')" in pluto_where
