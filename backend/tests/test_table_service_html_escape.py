"""Unit tests for HTML <br>/nested table parsing and Markdown pipe escaping in table_service."""
from app.services import table_service

DOC_ID = "a1b2c3d4-1111-2222-3333-444455556666"


def test_html_br_inserts_space_and_nested_table_preserves_outer_row():
    html = (
        "<table>"
        "<tr><th>项目</th><th>详情</th></tr>"
        "<tr><td>指标A<br/>指标B</td><td><table><tr><td>子项1</td><td>100</td></tr></table></td></tr>"
        "<tr><td>后续行</td><td>正常</td></tr>"
        "</table>"
    )
    record = table_service.parse_table({"type": "table", "content": html, "page_idx": 0}, DOC_ID, 0)
    assert record["n_cols"] == 2
    assert record["n_rows"] == 2
    assert record["rows"][0][0] == "指标A 指标B"
    assert "子项1" in record["rows"][0][1]
    assert "100" in record["rows"][0][1]
    assert record["rows"][1] == ["后续行", "正常"]


def test_grid_to_md_and_prompt_escape_pipe_characters():
    md = table_service._grid_to_md([["字段", "规则"]], [["状态", "A | B"]])
    assert r"A \| B" in md

    prompt_md = table_service._sample_md_for_prompt(
        {"headers": [["字段", "规则"]], "rows": [["状态", "A | B"]], "n_cols": 2}
    )
    assert r"A \| B" in prompt_md
