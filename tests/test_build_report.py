import re

import pytest
from docx import Document

from src import build_report as report


def test_report_assets_and_key_results_match(tmp_path, monkeypatch):
    data = report._load()
    monkeypatch.setattr(report, "OUT_DOCX", tmp_path / "output.docx")
    markdown = report.build_markdown(*data)
    doc = Document(report.build_docx(*data))
    text = "\n".join(p.text for p in doc.paragraphs)
    assets = re.findall(r"!\[[^\]]*\]\(\.\./figures/([^)]*)\)", markdown)
    assert assets
    assert all((report.FIG / image).is_file() for image in assets)
    assert len(doc.inline_shapes) == len(assets)
    assert "[Missing figure" not in text

    policy = data[1]
    validation = data[2]
    for value in [
        report._placebo_summary(policy),
        report._repeat_summary(policy["repeat_sales"]),
        f"p = {policy['diff_in_diff']['p']:.3f}",
    ]:
        assert value in markdown
        assert value in text
    traits = validation["section3_pre_toll_comparability"]["pre_toll_similarity"]["pre_toll_traits"]
    for row in traits:
        count = f"{row['n']:,}"
        assert count in markdown
        assert any(count == cell.text for table in doc.tables for row in table.rows for cell in row.cells)


def test_missing_figure_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="Required report figure"):
        report.add_figure(Document(), tmp_path / "missing.png", "Caption")
