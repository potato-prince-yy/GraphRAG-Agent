"""Unit tests for image_router area threshold and blank key / empty bytes guards."""
from app.config import settings
from app.services import image_router


def test_heuristic_route_skips_when_area_below_threshold(monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_MIN_SIDE_PX", 20)
    monkeypatch.setattr(settings, "IMAGE_MIN_AREA_PX", 1500)
    # Both sides >= 20, but area 35 * 35 = 1225 < 1500
    decision = image_router.heuristic_route("普通截图", 35, 35)
    assert decision.decision == "skip"
    assert decision.image_kind == "decorative"


async def test_route_falls_back_on_blank_key_or_empty_bytes(monkeypatch):
    called = False

    async def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("vision_chat should not be called")

    monkeypatch.setattr(image_router.vlm_client, "vision_chat", fail_if_called)

    d1 = await image_router.route(b"\x89PNG", "图1 架构图", "", "   ", width=300, height=200)
    assert d1.model == "heuristic"
    assert d1.decision == "describe"

    d2 = await image_router.route(b"", "图1 架构图", "", "sk-real-key", width=300, height=200)
    assert d2.model == "heuristic"
    assert d2.decision == "describe"
    assert called is False
