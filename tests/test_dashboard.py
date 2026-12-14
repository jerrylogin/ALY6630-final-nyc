"""Smoke test for the Streamlit dashboard: every page renders from the gold tables without errors.

Run from final-nyc/:

    pytest tests/test_dashboard.py -v
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PAGES = ["Overview", "Prices over time", "Map", "Policy comparison", "Models and data quality"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    assert app.title[0].value.startswith("Manhattan")


def test_overview_headline_matches_gold_ledger():
    import pandas as pd
    from src import layers
    headline = pd.read_csv(layers.GOLD_DIR / "did_ledger.csv").iloc[0]
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert app.metric[0].value == f"{headline['estimate_pct']:.1f}%"


def test_policy_page_walks_through_the_did_and_each_check():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Policy comparison").run()
    assert any("Difference of the two changes" in m.value for m in app.markdown)
    for assumption in app.selectbox[0].options:
        app.selectbox[0].set_value(assumption).run()
        assert not app.exception, app.exception
