"""DeepSeek LLM 客户端 — OpenAI 兼容 Chat Completions 接口"""
import json
from typing import AsyncGenerator, Optional

import httpx

from app.config import settings


def llm_available(api_key: str) -> bool:
    return bool(api_key)


def _safe_token_count(value, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(0, int(value))


def _extract_usage(data: dict) -> dict[str, int]:
    raw_usage = data.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    return {
        "input_tokens": _safe_token_count(usage.get("prompt_tokens")),
        "output_tokens": _safe_token_count(usage.get("completion_tokens")),
    }


def _estimate_input_tokens(messages: list[dict]) -> int:
    total_chars = 0
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total_chars += len(part["text"])
                elif isinstance(part, str):
                    total_chars += len(part)
    return total_chars // 2


async def chat_complete(api_key: str, messages: list[dict], temperature: float = 0.2, max_tokens: int = 2048,
                         response_format_json: bool = False) -> tuple[str, dict]:
    """非流式调用，返回 (content, {input_tokens, output_tokens})"""
    payload: dict = {
        "model": "deepseek-chat",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if response_format_json:
        payload["response_format"] = {"type": "json_object"}
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(
            f"{settings.DEEPSEEK_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return content, _extract_usage(data)


async def chat_stream(api_key: str, messages: list[dict], temperature: float = 0.3, max_tokens: int = 2048) -> AsyncGenerator[dict, None]:
    """流式调用，逐个 yield {"delta": str} 或最终 {"done": True, "usage": {...}}"""
    payload = {
        "model": "deepseek-chat",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    input_tokens_est = _estimate_input_tokens(messages)
    output_chars = 0
    stream_usage: dict[str, int] | None = None
    async with httpx.AsyncClient(timeout=90.0) as client:
        async with client.stream(
            "POST",
            f"{settings.DEEPSEEK_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                chunk = json.loads(raw)
                if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
                    stream_usage = _extract_usage(chunk)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    output_chars += len(delta)
                    yield {"delta": delta}
    final_usage = stream_usage or {"input_tokens": input_tokens_est, "output_tokens": output_chars}
    yield {"done": True, "usage": final_usage}
