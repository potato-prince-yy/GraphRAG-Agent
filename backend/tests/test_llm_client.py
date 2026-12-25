"""Unit tests for llm_client null usage handling and stream message/usage safety."""
from app.services import llm_client


class _FakeCompleteResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeStreamResp:
    def __init__(self, lines: list[str]):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        return None

    async def aiter_lines(self):
        for ln in self._lines:
            yield ln


async def test_chat_complete_handles_null_usage(monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeCompleteResp(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": None,
                }
            )

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", lambda **_: FakeClient())
    content, usage = await llm_client.chat_complete("sk-test-1234", [{"role": "user", "content": "hi"}])
    assert content == "ok"
    assert usage == {"input_tokens": 0, "output_tokens": 0}


async def test_chat_complete_handles_null_token_fields(monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeCompleteResp(
                {
                    "choices": [{"message": {"content": "hello"}}],
                    "usage": {"prompt_tokens": None, "completion_tokens": True},
                }
            )

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", lambda **_: FakeClient())
    content, usage = await llm_client.chat_complete("sk-test-1234", [{"role": "user", "content": "hi"}])
    assert content == "hello"
    assert usage == {"input_tokens": 0, "output_tokens": 0}


async def test_chat_stream_handles_none_message_content_and_captures_final_usage(monkeypatch):
    lines = [
        'data: {"choices": [{"delta": {"content": "你好"}}]}',
        'data: {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 11}}',
        "data: [DONE]",
    ]

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, method, url, headers=None, json=None):
            return _FakeStreamResp(lines)

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", lambda **_: FakeClient())
    messages = [
        {"role": "system", "content": None},
        {"role": "assistant"},
        {"role": "user", "content": [{"type": "text", "text": "测试"}]},
    ]
    events = [ev async for ev in llm_client.chat_stream("sk-test-1234", messages)]
    assert events[0] == {"delta": "你好"}
    assert events[-1] == {"done": True, "usage": {"input_tokens": 42, "output_tokens": 11}}
