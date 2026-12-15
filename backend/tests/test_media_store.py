"""media_store 占位符展开单元测试"""
from __future__ import annotations

import json

import pytest

from app.config import settings
from app.services import image_meta, media_store


DOC_ID = "12345678-aaaa-bbbb-cccc-ddddeeeeffff"


@pytest.fixture(autouse=True)
def _tmp_media(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MEDIA_DIR", str(tmp_path / "media"))


def test_expand_placeholders_flattens_table_headers_and_handles_missing():
    table_id = "tbl_12345678_0000"
    p = media_store.table_json_path(DOC_ID, table_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "table_id": table_id,
                "caption": "表1 财务指标",
                "summary": "营收持续增长",
                "headers": [["指标", "2024", "2025"]],
                "rows": [["营收", "1200万", "1800万"]],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out = media_store.expand_placeholders(
        DOC_ID, f"前文 {{{{TABLE:{table_id}}}}} 以及缺失 {{{{TABLE:tbl_missing}}}}"
    )
    assert "标题: 表1 财务指标" in out
    assert "表头: 指标 | 2024 | 2025" in out
    assert "['指标'" not in out
    assert "营收 | 1200万 | 1800万" in out
    assert "[表格 tbl_missing]" in out


def test_expand_placeholders_reads_image_v1_caption_raw_and_fallbacks():
    img_id = "img_12345678_0000"
    meta = image_meta.build_meta(
        image_id=img_id,
        doc_id=DOC_ID,
        page_idx=0,
        bbox=None,
        img_path="media/x/images/img.png",
        origin_relpath="images/arch.png",
        caption_raw="图1 系统架构图",
        caption_source="img_caption",
        ocr={"status": "ok", "text": "网关 -> 检索引擎"},
        final_text="",
        final_kind="ocr_text",
    )
    mp = media_store.image_meta_path(DOC_ID, img_id)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    out = media_store.expand_placeholders(DOC_ID, f"见 {{{{IMAGE:{img_id}}}}}")
    assert f"[图片 {img_id}]" in out
    assert "图注: 图1 系统架构图" in out
    assert "内容: 网关 -> 检索引擎" in out

    # describe fallback without duplication when final_text == caption_raw
    img_id2 = "img_12345678_0001"
    meta2 = image_meta.build_meta(
        image_id=img_id2,
        doc_id=DOC_ID,
        page_idx=1,
        bbox=None,
        img_path="",
        origin_relpath="images/b.png",
        caption_raw="图2 流程图",
        caption_source="img_caption",
        final_text="图2 流程图",
        final_kind="caption_only",
    )
    mp2 = media_store.image_meta_path(DOC_ID, img_id2)
    mp2.write_text(json.dumps(meta2, ensure_ascii=False), encoding="utf-8")
    out2 = media_store.expand_placeholders(DOC_ID, f"{{{{IMAGE:{img_id2}}}}}")
    assert out2 == f"[图片 {img_id2}] 图注: 图2 流程图"
