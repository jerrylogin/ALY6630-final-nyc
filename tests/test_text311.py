"""Tests for src/text311.py on small hand-made frames (no download).

Run from final_nyc/:

    pytest tests/test_text311.py -v
"""
import numpy as np
import pandas as pd
import pytest

from src import features, text311


def _raw(**columns):
    """Build a raw-311-like frame; unspecified columns get defaults."""
    n = len(next(iter(columns.values())))
    base = {
        "created_date": ["2024-03-01T10:15:00"] * n,
        "complaint_type": ["Illegal Parking"] * n,
        "descriptor": ["Blocked Hydrant"] * n,
        "location_type": ["Street/Sidewalk"] * n,
        "incident_address": ["1 MAIN STREET"] * n,
        "incident_zip": ["10003"] * n,
        "borough": ["MANHATTAN"] * n,
        "community_board": ["03 MANHATTAN"] * n,
        "latitude": ["40.72"] * n,
        "longitude": ["-73.98"] * n,
        "resolution_description": [None] * n,
    }
    base.update(columns)
    return pd.DataFrame(base)


def test_clean_text_repairs_mojibake_and_drops_urls_and_phones():
    raw = "See the Departmentâ\u0080\u0099s site www.nyc.gov/dot or call 212-639-9675."
    assert text311.clean_text(raw) == "see the department s site or call"
    assert text311.clean_text(None) == ""


def test_board_codes_match_the_sales_format():
    borough, board = text311.board_codes(pd.Series(["03 MANHATTAN", "02 BROOKLYN",
                                                     "Unspecified MANHATTAN"]))
    assert borough.tolist() == ["1", "3", "1"]
    assert board.tolist()[:2] == ["103", "302"]
    assert pd.isna(board.iloc[2])


def test_prepare_collapses_repeat_calls_within_the_hour():
    rows = _raw(created_date=["2024-03-01T10:05:00", "2024-03-01T10:40:00",
                              "2024-03-01T11:05:00", "2024-03-01T10:10:00"],
                incident_address=["1 MAIN STREET", "1 main street ", "1 MAIN STREET", None])
    frame, summary = text311.prepare(rows)
    assert summary["duplicate_calls_dropped"] == 1
    assert len(frame) == 3
    assert frame["doc"].iloc[0] == "illegal parking blocked hydrant"
    assert frame["location_type"].iloc[0] == "street sidewalk"
    assert frame["quarter"].iloc[0] == "2024Q1"


def test_keyword_flag():
    docs = ["noise vehicle car truck horn", "heat hot water residential building",
            "illegal parking double parked blocking traffic", "carbon monoxide"]
    assert text311.keyword_flag(docs).tolist() == [True, False, True, False]


def test_topics_separate_traffic_from_housing():
    docs = (["illegal parking blocked hydrant street", "illegal parking double parked street",
             "blocked driveway no access vehicle", "noise vehicle car truck horn street"]
            + ["heat hot water entire building apartment", "plumbing water leak apartment",
               "paint plaster ceiling apartment", "unsanitary condition pests apartment"])
    topics = text311.fit_topics(docs, np.ones(len(docs)), grid=range(2, 3), top_words=5)
    traffic_docs = {d for d, t in zip(docs, topics["topic_of_doc"])
                    if topics["traffic_topic"][t]}
    assert traffic_docs == set(docs[:4])


def test_outcome_phrases_handle_negation_and_new_wording():
    name = text311.name_outcome
    assert name("the police department issued a summons in response") == "summons issued"
    assert name("determined that police action was not necessary") == "no action needed"
    assert name("responded to the complaint and took action to fix the condition") == "action taken"
    assert name("upon arrival those responsible for the condition were gone") == "gone on arrival"
    # NYPD wording used from 2025
    assert name("responded and observed no criminal violation upon their arrival") == "no violation found"
    assert name("service request status for this request is available on the website") == "no outcome stated"
    assert name("your request was received") == "other"


@pytest.fixture(scope="module")
def simulated_panel():
    """40 areas, 2020Q1-2026Q3, a -20% drop in zone complaints from 2025."""
    rng = np.random.default_rng(1)
    quarters = [str(q) for q in pd.period_range("2020Q1", "2026Q3", freq="Q")]
    rows = []
    for a in range(40):
        group = "zone" if a < 20 else "comparison"
        base = rng.uniform(20, 80)
        for i, q in enumerate(quarters):
            post = q >= "2025Q1"
            mean = base * np.exp(0.01 * i) * (0.8 if group == "zone" and post else 1.0)
            rows.append({"area": f"1{a:04d}-{group}", "quarter": q, "count": rng.poisson(mean),
                         "treated": int(group == "zone"), "post": int(post)})
    return pd.DataFrame(rows)


def test_poisson_did_recovers_the_drop(simulated_panel):
    result = text311.poisson_did(simulated_panel)
    assert result["pct"] == pytest.approx(-20, abs=4)
    assert result["areas"] == 40


def test_poisson_event_study_is_flat_before(simulated_panel):
    # Every coefficient shares the reference quarter's noise, so check the
    # pre-period spread and the pre/post step rather than single quarters.
    coefs = text311.poisson_event_study(simulated_panel).set_index("quarter")
    assert coefs.loc[features.REFERENCE_QUARTER, "coef"] == 0
    pre, post = coefs.loc[:"2024Q4", "coef"], coefs.loc["2025Q1":, "coef"]
    assert pre.std() < 0.06
    assert np.expm1(post.mean() - pre.mean()) == pytest.approx(-0.2, abs=0.05)


def test_count_panel_fills_zeros_and_drops_small_areas():
    frame = pd.DataFrame({
        "traffic_topic": [True] * 60 + [True] * 3,
        "group": ["zone"] * 60 + ["comparison"] * 3,
        "zip": ["10003"] * 60 + ["10024"] * 3,
        "quarter": ["2024Q1"] * 60 + ["2025Q2"] * 3,
    })
    panel = text311.count_panel(frame)
    assert set(panel["area"]) == {"10003-zone"}
    assert panel.set_index("quarter")["count"].to_dict() == {"2024Q1": 60, "2025Q2": 0}
    assert panel.set_index("quarter")["post"].to_dict() == {"2024Q1": 0, "2025Q2": 1}


def test_label_sample_is_never_overwritten_and_scores(tmp_path):
    frame = pd.DataFrame({"complaint_type": ["a", "b", "c", "d"], "doc": ["w", "x", "y", "z"],
                          "resolution": [""] * 4,
                          "traffic_topic": [True, False, True, False],
                          "traffic_keyword": [True, False, False, False]})
    path = tmp_path / "labels.csv"
    assert text311.write_label_sample(frame, path=path, n=4)
    assert not text311.write_label_sample(frame, path=path, n=4)
    assert text311.score_labels(frame, path=path) is None

    labels = pd.read_csv(path)
    truth = frame.loc[labels["sample_id"], "traffic_topic"].astype(int).to_numpy()
    labels["label_a"], labels["label_b"] = truth, truth
    labels.to_csv(path, index=False)
    scores = text311.score_labels(frame, path=path)
    assert scores["kappa"] == 1.0
    assert scores["traffic_topic"]["f1"] == 1.0
    assert scores["traffic_keyword"]["recall"] == 0.5
