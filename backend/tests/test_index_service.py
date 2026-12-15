"""index_service 回归测试：重试清理历史错误与自动创建输出父目录"""
from __future__ import annotations

import uuid
from pathlib import Path

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.db_models import Document, User
from app.services import index_service


async def test_reindex_clears_stale_error_and_creates_missing_dirs(tmp_path, monkeypatch):
    # 使用尚未创建的嵌套目录作为 CHUNKS_DIR 和 KG_DIR，验证非 mock 路径不会因父目录缺失失败
    chunks_dir = tmp_path / "nested" / "chunks"
    kg_dir = tmp_path / "nested" / "kg"
    monkeypatch.setattr(settings, "CHUNKS_DIR", str(chunks_dir))
    monkeypatch.setattr(settings, "KG_DIR", str(kg_dir))
    monkeypatch.setattr(settings, "MOCK_EXTERNAL_SERVICES", False)

    txt_path = tmp_path / "sample.txt"
    txt_path.write_text("GraphRAG 索引流水线测试文档内容。", encoding="utf-8")

    user_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    suffix = uuid.uuid4().hex[:10]

    import asyncio

    real_create_task = asyncio.create_task
    bg_tasks = []

    def _capture_task(coro, *args, **kwargs):
        t = real_create_task(coro, *args, **kwargs)
        if getattr(getattr(coro, "cr_code", None), "co_name", "") == "_run_pipeline":
            bg_tasks.append(t)
        return t

    monkeypatch.setattr(asyncio, "create_task", _capture_task)

    async with AsyncSessionLocal() as db:
        db.add(
            User(
                user_id=user_id,
                username=f"idx_{suffix}",
                email=f"idx_{suffix}@example.test",
                password_hash="not-used",
            )
        )
        db.add(
            Document(
                doc_id=doc_id,
                owner_id=user_id,
                filename=f"{doc_id}.txt",
                original_name="sample.txt",
                file_format="TXT",
                status="failed",
                error_message="历史失败信息",
                file_path=str(txt_path),
            )
        )
        await db.commit()

        await index_service.start_index_task(db, doc_id, user_id)
        refreshed = await db.get(Document, doc_id)
        assert refreshed.status == "indexing"
        assert refreshed.error_message is None

    assert len(bg_tasks) == 1
    await bg_tasks[0]

    async with AsyncSessionLocal() as db:
        final_doc = await db.get(Document, doc_id)
        assert final_doc.status == "indexed"
        assert final_doc.error_message is None
    assert (chunks_dir / f"{doc_id}.md").exists()
    assert (chunks_dir / f"{doc_id}.json").exists()
    assert (kg_dir / f"{doc_id}.json").exists()
