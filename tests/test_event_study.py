"""Tests for src/event_study.py on simulated sales with a known effect.

Run from final_nyc/:

    pytest tests/test_event_study.py -v
"""
import numpy as np
import pandas as pd
import pytest

from src import event_study, features


EFFECT = -0.05


@pytest.fixture(scope="module")
def simulated():
    """30 neighborhoods (half in the zone), 2019Q1-2025Q4, a -5% zone effect from 2025."""
    rng = np.random.default_rng(0)
    n = 20_000
    neighborhood = rng.integers(0, 30, n)
    dates = pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 7 * 365, n), unit="D")
    frame = pd.DataFrame({
        "sale_date": dates,
        "sale_price": 1.0,
        "neighborhood": neighborhood.astype(str),
        "group": np.where(neighborhood < 15, "zone", "comparison"),
        "category_code": rng.choice(["10", "13"], n),
        "tenure": "coop",
        "year_built": 1960.0,
        "low_price_flag": False,
        # Units stay in their neighborhood, so resales stay in their group.
        "unit_id": [f"{nb}-{u}" for nb, u in zip(neighborhood, rng.integers(0, 200, n))],
    })
    frame = features.add_features(frame)
    treated = frame["group"] == "zone"
    frame["log_price"] = (13 + 0.01 * frame["quarter_index"] + 0.1 * treated
                          + EFFECT * (treated & (frame["post"] == 1))
                          + rng.normal(0, 0.05, n))
    frame = event_study.policy_sample(frame)
    frame["residual"] = frame["log_price"] - 13 - 0.01 * frame["quarter_index"]
    return frame


def test_did_recovers_the_effect(simulated):
    result = event_study.diff_in_diff(simulated)
    assert result["coef"] == pytest.approx(EFFECT, abs=0.01)
    assert result["mde_pct"] > 0


def test_event_study_is_flat_before_and_drops_after(simulated):
    coefs, pre_trend = event_study.event_study(simulated)
    coefs = coefs.set_index("quarter")
    assert coefs.loc[features.REFERENCE_QUARTER, "coef"] == 0
    assert coefs.loc[:"2024Q2", "coef"].abs().max() < 0.02
    assert coefs.loc["2025Q1":, "coef"].mean() == pytest.approx(EFFECT, abs=0.01)
    assert abs(pre_trend["slope_per_year"]) < 0.005


def test_placebo_finds_nothing(simulated):
    pre = simulated[simulated["year"] < 2025].copy()
    pre["placebo_post"] = (pre["sale_date"] >= event_study.PLACEBO_START).astype(int)
    assert abs(event_study.diff_in_diff(pre, post_column="placebo_post")["coef"]) < 0.01


def test_repeat_sales_recovers_the_effect(simulated):
    result = event_study.repeat_sales(simulated)
    assert result["coef"] == pytest.approx(EFFECT, abs=0.015)
    assert result["post_pairs"] > 0


def test_placebo_dates_find_nothing(simulated):
    for row in event_study.placebo_dates(simulated):
        assert abs(row["coef"]) < 0.01


def test_anticipation_window_is_zero_without_anticipation(simulated):
    result = event_study.anticipation(simulated)
    assert abs(result["window_2024h2"]["coef"]) < 0.01
    assert result["alternative_starts"]["start_2024_06_05"]["coef"] < 0


def test_mix_weights_match_the_zone_mix():
    frame = pd.DataFrame({
        "year": [2020] * 6,
        "treated": [1, 1, 1, 0, 0, 0],
        "category_code": ["13", "13", "10", "13", "10", "10"],
        "age_band": "1960",
        "size_band": "<50",
    })
    weights = event_study.mix_weights(frame)
    comparison = frame["treated"] == 0
    weighted = weights[comparison].groupby(frame.loc[comparison, "category_code"]).sum()
    share = weighted / weighted.sum()
    # The zone is 2/3 condo ("13"); reweighted comparison sales are too.
    assert share["13"] == pytest.approx(2 / 3)
    assert (weights[~comparison] == 1).all()


def test_composition_detects_a_mix_shift(simulated):
    rng = np.random.default_rng(1)
    shifted = simulated.copy()
    shifted["building_age"] = rng.integers(0, 60, len(shifted))
    shifted["tenure"] = np.where(rng.random(len(shifted)) < 0.4, "condo", "coop")
    zone_post = (shifted["treated"] == 1) & (shifted["post"] == 1)
    shifted.loc[zone_post, "tenure"] = "condo"
    result = event_study.composition(shifted)
    assert result["condo"]["coef_points"] > 30
    assert result["condo"]["p"] < 0.05
    assert result["verdict"] == event_study.WARNING


def test_verdict_never_reads_as_proof():
    assert event_study.verdict([0.01, 0.6]) == event_study.WARNING
    assert event_study.verdict([0.07]) == event_study.INCONCLUSIVE
    assert event_study.verdict([0.6], clusters=8) == event_study.INCONCLUSIVE
    assert event_study.verdict([0.6], clusters=30) == event_study.NO_CLEAR_EVIDENCE


def test_supplementary_estimates_recover_the_effect(simulated):
    result = event_study.supplementary(simulated)
    assert result["did_from_2023"]["coef"] == pytest.approx(EFFECT, abs=0.01)
    assert result["did_residual"]["coef"] == pytest.approx(EFFECT, abs=0.01)


def test_wild_cluster_bootstrap_covers_the_effect(simulated):
    boot = event_study.wild_cluster_bootstrap(simulated, n_boot=99, seed=2)
    assert boot["ci_pct"][0] < boot["ci_pct"][1]
    assert boot["coef"] == pytest.approx(EFFECT, abs=0.015)
    assert boot["n_boot"] == 99
    # Percentile CI should cover the known simulated effect.
    assert boot["ci_pct"][0] <= EFFECT * 100 <= boot["ci_pct"][1]

def test_fast_bootstrap_matches_formula_refits(simulated):
    import statsmodels.formula.api as smf
    f=simulated.iloc[:2500].copy()
    formula=f"log_price ~ treated + treated:post + {event_study.DID_CONTROLS} + C(quarter)"
    fit=event_study._cluster_fit(formula,f)
    rng=np.random.default_rng(4)
    groups=pd.factorize(f.neighborhood)[0]
    draws=[]
    for _ in range(5):
        w=rng.choice([-1.,1.],size=len(np.unique(groups)))
        x=f.copy()
        x['log_price']=fit.fittedvalues.to_numpy()+w[groups]*fit.resid.to_numpy()
        draws.append(smf.ols(formula,x).fit().params['treated:post'])
    expected=[event_study.pct(v) for v in np.percentile(draws,[2.5,97.5])]
    assert event_study.wild_cluster_bootstrap(f,n_boot=5,seed=4)['ci_pct']==pytest.approx(expected,abs=1e-8)
