"""Black-box unit and acceptance tests for LightRAGDocumentIndex & query API (P1-W2-02)."""

import inspect
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Table, create_engine, event
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from uncode.auth import UncodePrincipal, get_current_uncode_user
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex, _parse_acl_set
from uncode.lightrag_bridge.router import router as query_router
from uncode.rbac.acl import UncodeDocumentAccess, get_document_acls_for_org

from onyx.access.models import DocumentAccess, default_public_access
from onyx.configs.constants import PUBLIC_DOC_PAT, DocumentSource
from onyx.connectors.models import Document, TextSection
from onyx.context.search.enums import QueryType
from onyx.context.search.models import IndexFilters, InferenceChunk, TimeRange
from onyx.db.enums import IndexModelStatus, SwitchoverType, VectorQuantization
from onyx.db.models import SearchSettings
from onyx.document_index.interfaces import (
    DocumentIndex,
    DocumentInsertionRecord,
    DocumentSectionRequest,
    IndexingMetadata,
    KeywordTermCounts,
    MetadataUpdateRequest,
    TenantState,
)
from onyx.error_handling.exceptions import register_onyx_exception_handlers
from onyx.indexing.models import ChunkEmbedding, DocMetadataAwareIndexChunk, IndexChunk
from onyx.server.auth_check import check_router_auth


class _FakeLightRAGRuntime:
    """In-memory LightRAG runtime stub matching upstream ainsert/aquery_data/adelete."""

    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        self.inserted: list[dict[str, Any]] = []
        self.query_calls: list[tuple[str, Any]] = []
        self.deleted_doc_ids: list[str] = []
        self.chunks: list[dict[str, Any]] = []

    async def ainsert(
        self,
        input: str | list[str],  # noqa: A002
        ids: list[str] | None = None,
        file_paths: str | list[str] | None = None,
        **_kwargs: Any,
    ) -> str:
        texts = [input] if isinstance(input, str) else list(input)
        doc_ids = ids or [f"doc-{len(self.inserted)}"]
        paths = (
            [file_paths]
            if isinstance(file_paths, str)
            else list(file_paths or ["unknown.txt"] * len(texts))
        )
        for idx, text in enumerate(texts):
            doc_id = doc_ids[idx] if idx < len(doc_ids) else doc_ids[0]
            path = paths[idx] if idx < len(paths) else paths[0]
            self.inserted.append({"doc_id": doc_id, "text": text, "file_path": path})
            self.chunks.append(
                {
                    "content": text,
                    "file_path": path,
                    "chunk_id": f"{doc_id}__0",
                    "reference_id": doc_id,
                    "doc_id": doc_id,
                    "score": 0.91,
                }
            )
        return f"track-{self.workspace}-{len(self.inserted)}"

    async def aquery_data(self, query: str, param: Any = None) -> dict[str, Any]:
        self.query_calls.append((query, param))
        q_lower = query.lower()
        matched = [
            chunk
            for chunk in self.chunks
            if q_lower in chunk["content"].lower() or not q_lower
        ]
        if not matched:
            matched = list(self.chunks)
        return {
            "status": "success",
            "message": "Query executed successfully",
            "data": {
                "entities": [],
                "relationships": [],
                "chunks": matched,
                "references": [],
            },
        }

    async def adelete_by_doc_id(self, doc_id: str) -> None:
        self.deleted_doc_ids.append(doc_id)
        self.chunks = [c for c in self.chunks if c.get("doc_id") != doc_id]


def _make_chunk(
    *,
    doc_id: str,
    chunk_id: int = 0,
    content: str = "KnowledgeOS hybrid graph retrieval overview.",
    tenant_id: str = "org_alpha",
    source: DocumentSource = DocumentSource.NOTION,
    document_sets: set[str] | None = None,
    access: DocumentAccess | None = None,
    updated_at: datetime | None = None,
) -> DocMetadataAwareIndexChunk:
    doc = Document(
        id=doc_id,
        sections=[TextSection(text=content, link=f"https://docs.example/{doc_id}")],
        source=source,
        semantic_identifier=f"Doc {doc_id}",
        title=f"Title {doc_id}",
        doc_updated_at=updated_at or datetime(2026, 6, 1, tzinfo=timezone.utc),
        metadata={"org_id": tenant_id},
    )
    index_chunk = IndexChunk(
        chunk_id=chunk_id,
        blurb=content[:40],
        content=content,
        source_links={0: f"https://docs.example/{doc_id}"},
        image_file_id=None,
        section_continuation=False,
        source_document=doc,
        title_prefix=f"Title {doc_id}\n",
        metadata_suffix_semantic="",
        metadata_suffix_keyword="",
        contextual_rag_reserved_tokens=0,
        doc_summary="",
        chunk_context="",
        mini_chunk_texts=None,
        large_chunk_id=None,
        embeddings=ChunkEmbedding(
            full_embedding=[0.1, 0.2, 0.3], mini_chunk_embeddings=[]
        ),
    )
    return DocMetadataAwareIndexChunk.from_index_chunk(
        index_chunk=index_chunk,
        access=access or default_public_access,
        document_sets=document_sets if document_sets is not None else {"eng"},
        user_project=[],
        personas=[],
        boost=1,
        aggregated_chunk_boost_factor=1.0,
        tenant_id=tenant_id,
        source_types=(source,),
    )


def _make_index(
    tenant_id: str = "org_alpha",
) -> tuple[LightRAGDocumentIndex, dict[str, _FakeLightRAGRuntime]]:
    rags: dict[str, _FakeLightRAGRuntime] = {}

    def _rag_factory(org_id: str) -> _FakeLightRAGRuntime:
        if org_id not in rags:
            rags[org_id] = _FakeLightRAGRuntime(workspace=org_id)
        return rags[org_id]

    idx = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id=tenant_id, multitenant=False),
        rag_factory=_rag_factory,
    )
    return idx, rags


def test_implements_all_12_document_index_abstract_methods() -> None:
    idx, _ = _make_index()
    assert isinstance(idx, DocumentIndex)
    assert not inspect.isabstract(LightRAGDocumentIndex)
    for method_name in DocumentIndex.__abstractmethods__:
        assert callable(getattr(idx, method_name))


def test_index_hybrid_retrieval_filters_and_cross_org_isolation() -> None:
    idx, rags = _make_index(tenant_id="org_alpha")

    idx.verify_and_create_index_if_necessary(embedding_dim=768)

    c_alpha_public = _make_chunk(
        doc_id="doc-a1",
        chunk_id=0,
        content="Alpha public roadmap for KnowledgeOS.",
        tenant_id="org_alpha",
        source=DocumentSource.NOTION,
        document_sets={"eng"},
        access=default_public_access,
    )
    c_alpha_private = _make_chunk(
        doc_id="doc-a2",
        chunk_id=0,
        content="Alpha private executive compensation.",
        tenant_id="org_alpha",
        source=DocumentSource.SLACK,
        document_sets={"exec"},
        access=DocumentAccess.build(
            user_emails=["ceo@alpha.com"],
            user_groups=[],
            external_user_emails=[],
            external_user_group_ids=[],
            is_public=False,
        ),
    )
    c_beta_public = _make_chunk(
        doc_id="doc-b1",
        chunk_id=0,
        content="Beta secret acquisition plan.",
        tenant_id="org_beta",
        source=DocumentSource.NOTION,
        document_sets={"eng"},
        access=default_public_access,
    )

    records = idx.index(
        [c_alpha_public, c_alpha_private, c_beta_public],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                "doc-a1": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
                "doc-a2": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
                "doc-b1": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
            }
        ),
    )
    assert len(records) == 3
    assert all(isinstance(r, DocumentInsertionRecord) for r in records)

    # Query scoped to org_alpha with public ACL must NOT return org_beta or private exec doc
    alpha_chunks = idx.hybrid_retrieval(
        query="roadmap",
        query_embedding=[0.1, 0.2, 0.3],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=[PUBLIC_DOC_PAT],
        ),
        num_to_retrieve=10,
    )
    assert all(isinstance(c, InferenceChunk) for c in alpha_chunks)
    alpha_doc_ids = {c.document_id for c in alpha_chunks}
    assert "doc-a1" in alpha_doc_ids
    assert "doc-a2" not in alpha_doc_ids
    assert "doc-b1" not in alpha_doc_ids
    assert len(rags["org_alpha"].query_calls) >= 1
    _q, q_param = rags["org_alpha"].query_calls[-1]
    assert q_param.mode == "mix"
    assert q_param.only_need_context is True

    # Keyword query_type maps to mode="hybrid"
    idx.hybrid_retrieval(
        query="Alpha",
        query_embedding=[0.1, 0.2, 0.3],
        final_keywords=["Alpha"],
        query_type=QueryType.KEYWORD,
        filters=IndexFilters(
            tenant_id="org_alpha",
            source_type=[DocumentSource.SLACK],
            document_set=["exec"],
            access_control_list=["user_email:ceo@alpha.com"],
        ),
        num_to_retrieve=5,
    )
    _kq, kq_param = rags["org_alpha"].query_calls[-1]
    assert kq_param.mode == "hybrid"

    # Cross-org query for org_beta only sees doc-b1, never doc-a1
    beta_chunks = idx.hybrid_retrieval(
        query="Beta",
        query_embedding=[0.1, 0.2, 0.3],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_beta",
            access_control_list=[PUBLIC_DOC_PAT],
        ),
        num_to_retrieve=10,
    )
    beta_doc_ids = {c.document_id for c in beta_chunks}
    assert "doc-b1" in beta_doc_ids
    assert "doc-a1" not in beta_doc_ids


def test_update_hidden_delete_and_remaining_retrieval_methods() -> None:
    idx, _ = _make_index(tenant_id="org_alpha")
    c0 = _make_chunk(
        doc_id="doc-1",
        chunk_id=0,
        content="First chunk of policy document.",
        tenant_id="org_alpha",
        updated_at=datetime(2026, 5, 1, tzinfo=timezone.utc),
    )
    c1 = _make_chunk(
        doc_id="doc-1",
        chunk_id=1,
        content="Second chunk of policy document.",
        tenant_id="org_alpha",
        updated_at=datetime(2026, 5, 1, tzinfo=timezone.utc),
    )
    c2 = _make_chunk(
        doc_id="doc-2",
        chunk_id=0,
        content="Another engineering handbook entry.",
        tenant_id="org_alpha",
        updated_at=datetime(2026, 6, 15, tzinfo=timezone.utc),
    )
    idx.index(
        [c0, c1, c2],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                "doc-1": IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=2),
                "doc-2": IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=1),
            }
        ),
    )

    filters = IndexFilters(
        tenant_id="org_alpha",
        access_control_list=[PUBLIC_DOC_PAT],
    )

    # id_based_retrieval
    by_id = idx.id_based_retrieval(
        [DocumentSectionRequest(document_id="doc-1", min_chunk_ind=0, max_chunk_ind=1)],
        filters=filters,
    )
    assert [c.chunk_id for c in by_id] == [0, 1]

    # leading_chunks_retrieval
    leading = idx.leading_chunks_retrieval(
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=[PUBLIC_DOC_PAT],
            attached_document_ids=["doc-1"],
        ),
        max_chunk_index=0,
    )
    assert len(leading) == 1
    assert leading[0].chunk_id == 0

    # keyword_retrieval, semantic_retrieval, random_retrieval, count_keyword_terms
    assert len(idx.keyword_retrieval("policy", filters=filters, num_to_retrieve=5)) >= 1
    assert (
        len(idx.semantic_retrieval([0.1, 0.2, 0.3], filters=filters, num_to_retrieve=5))
        >= 1
    )
    assert len(idx.random_retrieval(filters=filters, num_to_retrieve=5)) >= 1
    term_counts = idx.count_keyword_terms("policy policy handbook")
    assert isinstance(term_counts, KeywordTermCounts)
    assert term_counts.total >= term_counts.distinct >= 2

    # TimeRange filter excludes doc-1 (May) when start is June 1
    june_chunks = idx.hybrid_retrieval(
        query="handbook",
        query_embedding=[0.1, 0.2, 0.3],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=[PUBLIC_DOC_PAT],
            updated_at_range=TimeRange(start=datetime(2026, 6, 1, tzinfo=timezone.utc)),
        ),
        num_to_retrieve=10,
    )
    assert {c.document_id for c in june_chunks} == {"doc-2"}

    # Mark doc-2 hidden via update -> hidden doc excluded from standard search
    idx.update(
        [
            MetadataUpdateRequest(
                document_ids=["doc-2"],
                doc_id_to_chunk_cnt={"doc-2": 1},
                hidden=True,
            )
        ]
    )
    visible_after_hide = idx.keyword_retrieval(
        "handbook", filters=filters, num_to_retrieve=5
    )
    assert "doc-2" not in {c.document_id for c in visible_after_hide}
    with_hidden = idx.keyword_retrieval(
        "handbook", filters=filters, num_to_retrieve=5, include_hidden=True
    )
    assert "doc-2" in {c.document_id for c in with_hidden}

    # delete and delete_documents
    assert idx.delete("doc-1") >= 1
    assert idx.delete_documents(["doc-2"]) >= 1
    assert (
        idx.id_based_retrieval(
            [DocumentSectionRequest(document_id="doc-1")], filters=filters
        )
        == []
    )


def test_factory_returns_lightrag_document_index_and_skips_opensearch_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onyx.background.celery.apps.app_base as app_base
    import onyx.document_index.factory as factory_mod
    from onyx.document_index.opensearch.opensearch_document_index import (
        OpenSearchIndexPair,
    )

    search_settings = SearchSettings(
        id=1,
        model_name="text-embedding-004",
        model_dim=768,
        normalize=True,
        status=IndexModelStatus.PRESENT,
        index_name="uncode_test_idx",
        switchover_type=SwitchoverType.REINDEX,
        multipass_indexing=False,
        vector_quantization=VectorQuantization.NONE,
        enable_contextual_rag=False,
    )

    monkeypatch.setattr(factory_mod, "DISABLE_VECTOR_DB", False)
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)
    doc_index = factory_mod.get_default_document_index(search_settings, None)
    assert isinstance(doc_index, LightRAGDocumentIndex)
    assert not isinstance(doc_index, OpenSearchIndexPair)

    # Backward compatibility when UNCODE_USE_LIGHTRAG_INDEX=False
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", False)
    os_index = factory_mod.get_default_document_index(search_settings, None)
    assert isinstance(os_index, OpenSearchIndexPair)

    # Celery worker readiness probe must NOT wait on OpenSearch when LightRAG is active
    monkeypatch.setenv("UNCODE_USE_LIGHTRAG_INDEX", "true")
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)
    monkeypatch.setattr(app_base, "DISABLE_VECTOR_DB", False)
    if hasattr(app_base, "UNCODE_USE_LIGHTRAG_INDEX"):
        monkeypatch.setattr(app_base, "UNCODE_USE_LIGHTRAG_INDEX", True)
    import onyx.document_index.opensearch.client as os_client

    monkeypatch.setattr(
        os_client,
        "wait_for_opensearch_with_timeout",
        MagicMock(
            side_effect=AssertionError("OpenSearch readiness check should be skipped")
        ),
    )
    app_base.wait_for_document_index_or_shutdown()


def test_uncode_query_router_auth_and_org_scoped_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idx, _ = _make_index(tenant_id="org_alpha")
    idx.index(
        [
            _make_chunk(
                doc_id="doc-q1",
                content="AlloyDB RLS isolates tenant chunks.",
                tenant_id="org_alpha",
            ),
            _make_chunk(
                doc_id="doc-q2",
                content="Beta private tenant chunk.",
                tenant_id="org_beta",
            ),
        ],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                "doc-q1": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
                "doc-q2": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
            }
        ),
    )

    from onyx.db.engine.sql_engine import get_session

    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(query_router)
    check_router_auth(app)
    app.dependency_overrides[get_session] = lambda: MagicMock()

    # Unauthenticated request -> 401
    with TestClient(app) as unauth_client:
        unauth_resp = unauth_client.post("/uncode/query", json={"query": "AlloyDB"})
        assert unauth_resp.status_code == 401

    # Authenticated request for org_alpha -> returns doc-q1 only
    principal = UncodePrincipal(
        subject="u1",
        email="alice@alpha.com",
        org_id="org_alpha",
        role="member",
        provider="clerk",
        claims={},
    )
    app.dependency_overrides[get_current_uncode_user] = lambda: principal
    import uncode.lightrag_bridge.router as query_router_mod

    for dep_attr in ("get_document_index", "get_uncode_document_index"):
        dep_fn = getattr(query_router_mod, dep_attr, None)
        if dep_fn is not None:
            app.dependency_overrides[dep_fn] = lambda: idx
    for attr in (
        "get_document_index",
        "get_uncode_document_index",
        "get_default_document_index",
        "LightRAGDocumentIndex",
    ):
        if hasattr(query_router_mod, attr):
            monkeypatch.setattr(query_router_mod, attr, lambda *_a, **_kw: idx)
    monkeypatch.setattr(
        "onyx.document_index.factory.get_default_document_index",
        lambda *_a, **_kw: idx,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/uncode/query", json={"query": "AlloyDB", "num_to_retrieve": 5}
        )
        assert resp.status_code == 200
        payload = resp.json()
        chunks = (
            payload.get("chunks", payload) if isinstance(payload, dict) else payload
        )
        doc_ids = {c["document_id"] for c in chunks}
        assert "doc-q1" in doc_ids
        assert "doc-q2" not in doc_ids


def test_fail_closed_acl_parsing_and_missing_filters_acl() -> None:
    assert _parse_acl_set(None) == set()
    assert _parse_acl_set("invalid-non-sequence") == set()
    assert _parse_acl_set(["group:eng", ""]) == {"group:eng"}

    idx, _ = _make_index(tenant_id="org_alpha")
    idx.index(
        [
            _make_chunk(
                doc_id="doc-pub",
                content="Public roadmap notes.",
                tenant_id="org_alpha",
                access=default_public_access,
            )
        ],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                "doc-pub": IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=1)
            }
        ),
    )

    for acl_list in (None, []):
        bad_filters = IndexFilters(
            tenant_id="org_alpha",
            access_control_list=acl_list,
            attached_document_ids=["doc-pub"],
        )
        assert (
            idx.hybrid_retrieval(
                query="roadmap",
                query_embedding=[0.1, 0.2, 0.3],
                final_keywords=None,
                query_type=QueryType.SEMANTIC,
                filters=bad_filters,
                num_to_retrieve=5,
            )
            == []
        )
        assert idx.keyword_retrieval("roadmap", bad_filters, 5) == []
        assert idx.semantic_retrieval([0.1, 0.2, 0.3], bad_filters, 5) == []
        assert (
            idx.id_based_retrieval(
                [DocumentSectionRequest(document_id="doc-pub")], bad_filters
            )
            == []
        )
        assert idx.leading_chunks_retrieval(bad_filters, max_chunk_index=0) == []
        assert idx.random_retrieval(bad_filters, num_to_retrieve=5) == []


def test_numeric_citation_reference_id_does_not_overwrite_doc_id() -> None:
    class _CitationLightRAG:
        async def ainsert(self, **_kwargs: Any) -> str:
            return "track-cite"

        async def aquery_data(self, _query: str, param: Any = None) -> dict[str, Any]:
            _ = param
            return {
                "status": "success",
                "data": {
                    "chunks": [
                        {
                            "reference_id": "1",
                            "content": "Restricted CEO memo content.",
                            "file_path": "Title doc-secret",
                            "chunk_id": "doc-secret-chunk-000",
                        },
                        {
                            "reference_id": "2",
                            "content": "Public engineering doc content.",
                            "file_path": "Title doc-pub",
                            "chunk_id": "doc-pub-chunk-000",
                        },
                        {
                            "reference_id": "3",
                            "content": "Unregistered chunk.",
                            "file_path": "unknown.txt",
                        },
                    ],
                    "entities": [],
                    "relationships": [],
                },
            }

    idx = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id="org_alpha", multitenant=False),
        rag_factory=lambda _org: _CitationLightRAG(),
    )
    idx.register_chunks_metadata(
        [
            _make_chunk(
                doc_id="doc-secret",
                content="Restricted CEO memo content.",
                tenant_id="org_alpha",
                access=DocumentAccess.build(
                    user_emails=["ceo@alpha.com"],
                    user_groups=[],
                    external_user_emails=[],
                    external_user_group_ids=[],
                    is_public=False,
                ),
            ),
            _make_chunk(
                doc_id="doc-pub",
                content="Public engineering doc content.",
                tenant_id="org_alpha",
                access=default_public_access,
            ),
        ],
        IndexingMetadata(doc_id_to_chunk_cnt_diff={}),
    )

    chunks = idx.hybrid_retrieval(
        query="memo engineering",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=[PUBLIC_DOC_PAT],
        ),
        num_to_retrieve=10,
    )
    doc_ids = {c.document_id for c in chunks}
    assert doc_ids == {"doc-pub"}
    assert "1" not in doc_ids
    assert "2" not in doc_ids
    assert "3" not in doc_ids
    assert "doc-secret" not in doc_ids


@pytest.mark.asyncio
async def test_register_chunks_metadata_and_factory_db_acl_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @compiles(PGUUID, "sqlite")
    def _compile_pguuid(_el: object, _comp: object, **_kw: object) -> str:
        return "CHAR(36)"

    @compiles(PGJSONB, "sqlite")
    def _compile_jsonb(_el: object, _comp: object, **_kw: object) -> str:
        return "JSON"

    engine: Engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _register_set_config(dbapi_connection: object, _: object) -> None:
        cast(sqlite3.Connection, dbapi_connection).create_function(
            "set_config", 3, lambda _n, val, _l: val
        )

    cast(Table, UncodeDocumentAccess.__table__).create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    @contextmanager
    def _fake_session_ctx() -> Generator[Session, None, None]:
        session = SessionLocal()
        try:
            yield session
        finally:
            session.close()

    import onyx.db.engine.sql_engine as sql_engine_mod
    import onyx.document_index.factory as factory_mod

    monkeypatch.setattr(
        sql_engine_mod, "get_session_with_current_tenant", _fake_session_ctx
    )
    monkeypatch.setattr(factory_mod, "DISABLE_VECTOR_DB", False)
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)

    search_settings = SearchSettings(
        id=1,
        model_name="text-embedding-004",
        model_dim=768,
        normalize=True,
        status=IndexModelStatus.PRESENT,
        index_name="uncode_test_idx",
        switchover_type=SwitchoverType.REINDEX,
        multipass_indexing=False,
        vector_quantization=VectorQuantization.NONE,
        enable_contextual_rag=False,
    )
    factory_idx = factory_mod.get_default_document_index(search_settings, None)
    assert isinstance(factory_idx, LightRAGDocumentIndex)

    fake_rag = _FakeLightRAGRuntime(workspace="org_alpha")
    factory_idx._bridge._rag_factory = lambda _org: fake_rag
    # Pre-populate fake LightRAG chunks as if RAGAnything already ingested them
    fake_rag.chunks.extend(
        [
            {
                "reference_id": "1",
                "content": "DB ACL private doc.",
                "file_path": "Title doc-db-priv",
                "chunk_id": "doc-db-priv-chunk-000",
                "score": 0.9,
            },
            {
                "reference_id": "2",
                "content": "DB ACL public doc.",
                "file_path": "Title doc-db-pub",
                "chunk_id": "doc-db-pub-chunk-000",
                "score": 0.85,
            },
        ]
    )

    records = factory_idx.register_chunks_metadata(
        [
            _make_chunk(
                doc_id="doc-db-priv",
                content="DB ACL private doc.",
                tenant_id="org_alpha",
                access=DocumentAccess.build(
                    user_emails=["ceo@alpha.com"],
                    user_groups=[],
                    external_user_emails=[],
                    external_user_group_ids=[],
                    is_public=False,
                ),
            ),
            _make_chunk(
                doc_id="doc-db-pub",
                content="DB ACL public doc.",
                tenant_id="org_alpha",
                access=default_public_access,
            ),
        ],
        IndexingMetadata(doc_id_to_chunk_cnt_diff={}),
    )
    assert len(records) == 2
    # register_chunks_metadata must NOT invoke rag.ainsert
    assert fake_rag.inserted == []

    # Verify ACLs were persisted to UncodeDocumentAccess DB table
    with _fake_session_ctx() as verify_db:
        stored_acls = get_document_acls_for_org(
            verify_db, "org_alpha", ["doc-db-priv", "doc-db-pub"]
        )
    assert stored_acls["doc-db-priv"] == {"user_email:ceo@alpha.com"}
    assert stored_acls["doc-db-pub"] == {PUBLIC_DOC_PAT}

    # Clear in-memory cache to prove factory-wired doc_acl_resolver enforces DB ACLs
    factory_idx._docs_by_org.clear()
    factory_idx._file_path_to_doc_id_by_org.clear()

    public_chunks = await factory_idx.ahybrid_retrieval(
        query="DB ACL",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=[PUBLIC_DOC_PAT],
        ),
        num_to_retrieve=10,
    )
    assert {c.document_id for c in public_chunks} == {"doc-db-pub"}

    ceo_chunks = await factory_idx.ahybrid_retrieval(
        query="DB ACL",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=["user_email:ceo@alpha.com"],
        ),
        num_to_retrieve=10,
    )
    assert {c.document_id for c in ceo_chunks} == {"doc-db-priv"}
    engine.dispose()
