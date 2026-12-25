"""Unit tests for image_meta page_context validation and build_meta immutability."""
from app.services import image_meta


def test_page_context_rejects_bool_negative_page_and_nonpos_max_chars():
    blocks = [
        {"type": "text", "page_idx": 0, "content": "第0页正文"},
        {"type": "text", "page_idx": 1, "content": "第1页正文"},
    ]
    assert image_meta.page_context_from_blocks(blocks, False) == ""
    assert image_meta.page_context_from_blocks(blocks, True) == ""
    assert image_meta.page_context_from_blocks(blocks, -1) == ""
    assert image_meta.page_context_from_blocks(blocks, 0, max_chars=0) == ""
    assert image_meta.page_context_from_blocks(blocks, 0, max_chars=-3) == ""
    assert image_meta.page_context_from_blocks(blocks, 0, max_chars=100) == "第0页正文"


def test_build_meta_does_not_mutate_caller_dicts_and_handles_non_dict():
    ocr_in = {"text": "abc"}
    desc_in = {"text": "desc"}
    route_in = {"decision": "ocr"}
    meta = image_meta.build_meta(
        image_id="img_1",
        doc_id="doc_1",
        page_idx=0,
        bbox=None,
        img_path="",
        origin_relpath="",
        caption_raw="",
        caption_source="empty",
        route=route_in,
        ocr=ocr_in,
        describe=desc_in,
    )
    assert "status" not in ocr_in
    assert "status" not in desc_in
    assert meta["ocr"]["status"] == "skipped"
    assert meta["describe"]["status"] == "skipped"

    meta_bad = image_meta.build_meta(
        image_id="img_2",
        doc_id="doc_1",
        page_idx=0,
        bbox=None,
        img_path="",
        origin_relpath="",
        caption_raw="",
        caption_source="empty",
        route="invalid",  # type: ignore[arg-type]
        ocr="invalid",  # type: ignore[arg-type]
        describe=123,  # type: ignore[arg-type]
    )
    assert meta_bad["ocr"]["status"] == "skipped"
    assert meta_bad["describe"]["status"] == "skipped"
    assert meta_bad["route"]["decision"] == "skip"
