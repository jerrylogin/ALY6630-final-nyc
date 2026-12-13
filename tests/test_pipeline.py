"""Tests for src/pipeline.py (stage order and the dry run; nothing is executed).

Run from final-nyc/:

    pytest tests/test_pipeline.py -v
"""
import pytest

from src import pipeline


def test_full_run_goes_through_every_stage_in_order():
    stages = [stage for stage, _ in pipeline.steps_between()]
    assert stages[0] == "bronze" and stages[-1] == "report"
    order = list(dict.fromkeys(stages))
    assert order == pipeline.STAGE_NAMES


def test_silver_comes_before_analysis_and_gold_before_report():
    modules = [step[0] for _, step in pipeline.steps_between("silver", "report")]
    assert modules.index("zone") < modules.index("model") < modules.index("gold")
    assert modules.index("gold") < modules.index("build_report") < modules.index("build_pdf")
    assert "ingest" not in modules


def test_backwards_range_is_rejected():
    with pytest.raises(ValueError):
        pipeline.steps_between("gold", "silver")


def test_dry_run_lists_commands_without_running(capsys):
    assert pipeline.main(["--from", "gold", "--to", "gold", "--dry-run"]) == 0
    assert capsys.readouterr().out.strip() == "[gold] python -m src.gold"
