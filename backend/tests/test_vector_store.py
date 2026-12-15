"""vector_store 回归测试：空 doc_ids、零距离保留与过滤字面量转义"""
from __future__ import annotations

from app.services.vector_store import VectorStore


class _FakeClient:
    def __init__(self):
        self.search_calls = []
        self.delete_calls = []

    def has_collection(self, name: str) -> bool:
        return True

    def search(self, collection_name, **kwargs):
        self.search_calls.append(kwargs)
        return [
            [
                {
                    "distance": 0.0,
                    "score": 0.99,
                    "entity": {
                        "chunk_id": "0",
                        "doc_id": "d1",
                        "text": "orthogonal",
                        "page_idx": 0,
                        "media_refs": "[]",
                    },
                }
            ]
        ]

    def delete(self, collection_name, *, filter: str):
        self.delete_calls.append(filter)


def test_search_empty_doc_ids_returns_empty_without_querying_milvus():
    store = VectorStore()
    fake = _FakeClient()
    store._client = fake

    assert store.search(query_vector=[0.1, 0.2], owner_id="u1", doc_ids=[]) == []
    assert fake.search_calls == []


def test_search_preserves_zero_distance_and_escapes_filter_literals():
    store = VectorStore()
    fake = _FakeClient()
    store._client = fake

    hits = store.search(
        query_vector=[0.1, 0.2],
        owner_id='u"1\\x',
        doc_ids=['doc"1'],
        top_k=3,
    )
    assert len(hits) == 1
    assert hits[0]["score"] == 0.0
    expr = fake.search_calls[0]["filter"]
    assert expr == 'owner_id == "u\\"1\\\\x" and doc_id in ["doc\\"1"]'

    store.delete_doc('doc"1\\y')
    assert fake.delete_calls[0] == 'doc_id == "doc\\"1\\\\y"'
