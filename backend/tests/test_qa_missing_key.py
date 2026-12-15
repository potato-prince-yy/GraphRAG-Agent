"""QA 服务缺失 DeepSeek API Key 时的 mock 模式 / 同步 / SSE 容错测试"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.db_models import Document, User, UserApiKey
from app.services import key_vault_service, qa_service


async def _seed_user_and_doc(tmp_path: Path, monkeypatch) -> tuple[str, str]:
    kg_dir = tmp_path / "kg"
    chunks_dir = tmp_path / "chunks"
    kg_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "KG_DIR", str(kg_dir))
    monkeypatch.setattr(settings, "CHUNKS_DIR", str(chunks_dir))

    suffix = uuid.uuid4().hex[:12]
    user_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    kg_payload = {
        "doc_id": doc_id,
        "nodes": [{"id": "n1", "label": "Python", "type": "SKILL", "attributes": {}}],
        "edges": [],
        "meta": {"total_nodes": 1, "total_edges": 0},
    }
    (kg_dir / f"{doc_id}.json").write_text(json.dumps(kg_payload, ensure_ascii=False), encoding="utf-8")

    async with AsyncSessionLocal() as db:
        user = User(
            user_id=user_id,
            username=f"qakey_{suffix}",
            email=f"qakey_{suffix}@example.test",
            password_hash="not-used",
        )
        doc = Document(
            doc_id=doc_id,
            owner_id=user_id,
            filename=f"{doc_id}.pdf",
            original_name="sample.pdf",
            file_format="PDF",
            status="indexed",
            file_path=str(tmp_path / f"{doc_id}.pdf"),
        )
        db.add_all([user, doc])
        await db.commit()
    return user_id, doc_id


async def test_mock_mode_qa_sync_and_streams_work_without_deepseek_key(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MOCK_EXTERNAL_SERVICES", True)
    user_id, doc_id = await _seed_user_and_doc(tmp_path, monkeypatch)

    async with AsyncSessionLocal() as db:
        res = await qa_service.qa_sync(db, doc_id, "候选人掌握什么技能？", user_id, "kg_only")
        assert res["answer"]

        stream_events = [ev async for ev in qa_service.qa_stream(db, doc_id, "技能？", user_id, "kg_only")]
        assert any(ev.startswith("event: done") for ev in stream_events)

        kb_events = [ev async for ev in qa_service.kb_qa_stream(db, "kb1", [doc_id], "技能？", user_id, "kg_only")]
        assert any(ev.startswith("event: done") for ev in kb_events)


async def test_non_mock_mode_missing_deepseek_key_returns_428_and_sse_error(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MOCK_EXTERNAL_SERVICES", False)
    suffix = uuid.uuid4().hex[:12]
    reg = await client.post(
        "/api/v2/auth/register",
        json={"username": f"qa_{suffix}", "email": f"qa_{suffix}@example.test", "password": "TestPass123"},
    )
    assert reg.status_code == 201
    token = reg.json()["data"]["access_token"]
    user_id = reg.json()["data"]["user"]["user_id"]
    headers = {"Authorization": f"Bearer {token}"}

    # 仅配置 mineru/embedding，故意缺失 deepseek，模拟直接调用或绕过 readiness 场景
    kg_dir = tmp_path / "kg2"
    kg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "KG_DIR", str(kg_dir))
    doc_id = str(uuid.uuid4())
    (kg_dir / f"{doc_id}.json").write_text(
        json.dumps({"doc_id": doc_id, "nodes": [{"id": "n1", "label": "FastAPI", "type": "SKILL", "attributes": {}}], "edges": []}),
        encoding="utf-8",
    )
    async with AsyncSessionLocal() as db:
        for prov in ("deepseek", "mineru", "embedding"):
            await key_vault_service.store_verified_key(db, user_id, prov, f"k-{prov}")
        # 删除 deepseek 密钥行来测试 qa_service 缺失密钥时的行为
        await key_vault_service.delete_key(db, user_id, "deepseek")
        db.add(
            Document(
                doc_id=doc_id,
                owner_id=user_id,
                filename=f"{doc_id}.pdf",
                original_name="d.pdf",
                file_format="PDF",
                status="indexed",
                file_path=str(tmp_path / f"{doc_id}.pdf"),
            )
        )
        await db.commit()

        # qa_stream 应发出 event: error 而不是在生成器中抛穿
        events = [ev async for ev in qa_service.qa_stream(db, doc_id, "FastAPI?", user_id, "kg_only")]
        assert len(events) == 1
        assert events[0].startswith("event: error")
        assert "4281" in events[0]

        # kb_qa_stream 同理
        kb_events = [ev async for ev in qa_service.kb_qa_stream(db, "kb1", [doc_id], "FastAPI?", user_id, "kg_only")]
        assert len(kb_events) == 1
        assert kb_events[0].startswith("event: error")
        assert "4281" in kb_events[0]

    # 覆盖 readiness 以直接验证 /api/v1/qa/query 同步分支不会因为 split(":") 崩成 500
    from app.main import app
    from app.dependencies import require_provider_readiness

    async def _allow_user():
        async with AsyncSessionLocal() as s:
            return await s.get(User, user_id)

    app.dependency_overrides[require_provider_readiness] = _allow_user
    try:
        r = await client.post(
            "/api/v1/qa/query",
            json={"doc_id": doc_id, "question": "FastAPI?", "stream": False},
            headers=headers,
        )
        assert r.status_code == 428
        assert r.json()["detail"]["code"] == 4281
    finally:
        app.dependency_overrides.pop(require_provider_readiness, None)
