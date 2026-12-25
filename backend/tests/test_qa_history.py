"""Regression tests for QA history kb_id persistence and blank/limit filter handling."""
import asyncio
import io
import pytest


@pytest.fixture
async def indexed_doc(client, auth_headers, kb_id):
    r = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("qa_history_test.pdf", io.BytesIO(b"%PDF-1.4 qa history test"), "application/pdf")},
        data={"kb_id": kb_id},
        headers=auth_headers,
    )
    assert r.status_code == 201
    doc_id = r.json()["data"]["doc_id"]

    start = await client.post(f"/api/v1/documents/{doc_id}/index", headers=auth_headers)
    assert start.status_code == 202
    task_id = start.json()["data"]["task_id"]
    for _ in range(60):
        await asyncio.sleep(0.2)
        t = await client.get(f"/api/v1/index/tasks/{task_id}", headers=auth_headers)
        if t.json()["data"]["status"] in ("indexed", "failed"):
            break
    return doc_id


class TestQAHistoryFilters:
    async def test_single_doc_sync_and_stream_persist_kb_id(
        self, client, auth_headers, indexed_doc, kb_id
    ):
        r_sync = await client.post(
            "/api/v1/qa/query",
            json={
                "doc_id": indexed_doc,
                "question": "同步问答归属知识库校验",
                "stream": False,
                "options": {"retrieval_mode": "kg_only"},
            },
            headers=auth_headers,
        )
        assert r_sync.status_code == 200
        sync_qid = r_sync.json()["data"]["query_id"]

        stream_qid = None
        async with client.stream(
            "POST",
            "/api/v1/qa/query",
            json={
                "doc_id": indexed_doc,
                "question": "流式问答归属知识库校验",
                "stream": True,
                "options": {"retrieval_mode": "kg_only"},
            },
            headers=auth_headers,
        ) as resp:
            assert resp.status_code == 200
            import json
            current_ev = ""
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    current_ev = line.split(":", 1)[1].strip()
                elif line.startswith("data:") and current_ev == "done":
                    stream_qid = json.loads(line[5:].strip())["query_id"]
                    break
        assert stream_qid

        hist = await client.get(f"/api/v1/qa/history?kb_id={kb_id}", headers=auth_headers)
        assert hist.status_code == 200
        items = hist.json()["data"]
        by_id = {item["query_id"]: item for item in items}
        assert sync_qid in by_id and by_id[sync_qid]["kb_id"] == kb_id
        assert stream_qid in by_id and by_id[stream_qid]["kb_id"] == kb_id

    async def test_blank_filters_ignored_and_limit_clamped(
        self, client, auth_headers, indexed_doc
    ):
        r = await client.post(
            "/api/v1/qa/query",
            json={
                "doc_id": indexed_doc,
                "question": "空白筛选测试问题",
                "stream": False,
                "options": {"retrieval_mode": "kg_only"},
            },
            headers=auth_headers,
        )
        assert r.status_code == 200

        hist_blank = await client.get(
            "/api/v1/qa/history?kb_id=%20%20&doc_id=%20", headers=auth_headers
        )
        assert hist_blank.status_code == 200
        assert len(hist_blank.json()["data"]) >= 1

        hist_limited = await client.get("/api/v1/qa/history?limit=1", headers=auth_headers)
        assert hist_limited.status_code == 200
        assert len(hist_limited.json()["data"]) == 1

        hist_nonpos = await client.get("/api/v1/qa/history?limit=0", headers=auth_headers)
        assert hist_nonpos.status_code == 200
        assert len(hist_nonpos.json()["data"]) == 1
