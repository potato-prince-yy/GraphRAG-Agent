"""Unit tests for vlm_client input guards and error/choices payload validation."""
import pytest

from app.services import vlm_client
from app.services.vlm_client import VlmError


class _FakeResp:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


async def test_vision_chat_rejects_blank_key_and_empty_image():
    with pytest.raises(VlmError, match="API Key"):
        await vlm_client.vision_chat("   ", image_bytes=b"123", prompt="hi")

    with pytest.raises(VlmError, match="图片字节为空"):
        await vlm_client.vision_chat("sk-test", image_bytes=b"", prompt="hi")


async def test_vision_chat_surfaces_http200_error_payload(monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeResp(200, {"error": {"message": "rate limit exceeded", "code": 429}})

    monkeypatch.setattr(vlm_client.httpx, "AsyncClient", lambda **_: FakeClient())
    with pytest.raises(VlmError, match="rate limit exceeded"):
        await vlm_client.vision_chat("sk-test", image_bytes=b"\x89PNG", prompt="describe")


async def test_vision_chat_rejects_non_dict_choice_element(monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeResp(200, {"choices": [None]})

    monkeypatch.setattr(vlm_client.httpx, "AsyncClient", lambda **_: FakeClient())
    with pytest.raises(VlmError, match="choices 格式异常"):
        await vlm_client.vision_chat("sk-test", image_bytes=b"\x89PNG", prompt="describe")
