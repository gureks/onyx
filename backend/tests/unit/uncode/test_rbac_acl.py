"""Black-box unit and acceptance tests for Uncode RBAC & DocumentAccess ACL (P1-W3-02)."""

import ast
import sqlite3
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Table, create_engine, event
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from uncode.auth import UncodePrincipal, get_current_uncode_user
from uncode.branding import BrandConfig
from uncode.branding import router as branding_router
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex
from uncode.lightrag_bridge.router import router as query_router
from uncode.rbac import (
    UncodeDocumentAccess,
    UncodePermission,
    UncodeRole,
    build_user_acl_principals,
    filter_chunks_by_acl,
    require_uncode_permission,
    require_uncode_role,
)

from onyx.access.models import DocumentAccess, default_public_access
from onyx.configs.constants import PUBLIC_DOC_PAT, DocumentSource
from onyx.connectors.models import Document, TextSection
from onyx.context.search.models import IndexFilters, InferenceChunk
from onyx.db.engine.sql_engine import get_session
from onyx.document_index.interfaces import IndexingMetadata, TenantState
from onyx.error_handling.exceptions import register_onyx_exception_handlers
from onyx.indexing.models import ChunkEmbedding, DocMetadataAwareIndexChunk, IndexChunk
from onyx.server.auth_check import check_router_auth


@compiles(PGUUID, "sqlite")
def _compile_pguuid_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "CHAR(36)"


@compiles(PGJSONB, "sqlite")
def _compile_jsonb_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "JSON"


class _FakeLightRAGRuntime:
    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        self.chunks: list[dict[str, Any]] = []

    async def ainsert(
        self,
        input: str | list[str],  # noqa: A002
        ids: list[str] | None = None,
        file_paths: str | list[str] | None = None,
        **_kwargs: Any,
    ) -> str:
        texts = [input] if isinstance(input, str) else list(input)
        doc_ids = ids or ["doc-0"]
        for idx, text in enumerate(texts):
            doc_id = doc_ids[idx] if idx < len(doc_ids) else doc_ids[0]
            self.chunks.append(
                {
                    "content": text,
                    "file_path": str(file_paths or ""),
                    "chunk_id": f"{doc_id}__0",
                    "reference_id": doc_id,
                    "doc_id": doc_id,
                    "score": 0.95,
                }
            )
        return f"track-{self.workspace}"

    async def aquery_data(self, _query: str, **_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "success",
            "message": "ok",
            "data": {
                "entities": [],
                "relationships": [],
                "chunks": list(self.chunks),
                "references": [],
            },
        }

    async def adelete_by_doc_id(self, _doc_id: str) -> None:
        return None


def _principal(
    role: Literal["admin", "curator", "member"],
    org_id: str = "org_alpha",
    email: str = "u@alpha.com",
) -> UncodePrincipal:
    return UncodePrincipal(
        subject=f"sub-{role}",
        email=email,
        org_id=org_id,
        role=role,
        provider="clerk",
        claims={},
    )


def _make_chunk(
    *,
    doc_id: str,
    content: str,
    tenant_id: str = "org_alpha",
    access: DocumentAccess | None = None,
) -> DocMetadataAwareIndexChunk:
    doc = Document(
        id=doc_id,
        sections=[TextSection(text=content, link=f"https://docs.example/{doc_id}")],
        source=DocumentSource.NOTION,
        semantic_identifier=doc_id,
        title=doc_id,
        doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        metadata={"org_id": tenant_id},
    )
    index_chunk = IndexChunk(
        chunk_id=0,
        blurb=content[:30],
        content=content,
        source_links={0: f"https://docs.example/{doc_id}"},
        image_file_id=None,
        section_continuation=False,
        source_document=doc,
        title_prefix="",
        metadata_suffix_semantic="",
        metadata_suffix_keyword="",
        contextual_rag_reserved_tokens=0,
        doc_summary="",
        chunk_context="",
        mini_chunk_texts=None,
        large_chunk_id=None,
        embeddings=ChunkEmbedding(full_embedding=[0.1, 0.2], mini_chunk_embeddings=[]),
    )
    return DocMetadataAwareIndexChunk.from_index_chunk(
        index_chunk=index_chunk,
        access=access or default_public_access,
        document_sets=set(),
        user_project=[],
        personas=[],
        boost=1,
        aggregated_chunk_boost_factor=1.0,
        tenant_id=tenant_id,
        source_types=(DocumentSource.NOTION,),
    )


@pytest.fixture
def rbac_db() -> Generator[Session, None, None]:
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

    for model in (BrandConfig, UncodeDocumentAccess):
        cast(Table, model.__table__).create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_role_and_permission_matrix_enforced_in_fastapi() -> None:
    caller_ref = {"principal": _principal("member")}

    app = FastAPI()
    register_onyx_exception_handlers(app)

    @app.get("/probe/read")
    def _read(
        p: Annotated[
            UncodePrincipal,
            Depends(require_uncode_permission(UncodePermission.READ_DOCS)),
        ],
    ) -> dict[str, str]:
        return {"role": p.role}

    @app.post("/probe/connectors")
    def _connectors(
        p: Annotated[
            UncodePrincipal,
            Depends(require_uncode_permission(UncodePermission.MANAGE_CONNECTORS)),
        ],
    ) -> dict[str, str]:
        return {"role": p.role}

    @app.put("/probe/branding")
    def _branding(
        p: Annotated[
            UncodePrincipal,
            Depends(require_uncode_permission(UncodePermission.MANAGE_BRANDING)),
        ],
    ) -> dict[str, str]:
        return {"role": p.role}

    @app.post("/probe/admin-role")
    def _admin_role(
        p: Annotated[UncodePrincipal, Depends(require_uncode_role(UncodeRole.ADMIN))],
    ) -> dict[str, str]:
        return {"role": p.role}

    @app.post("/probe/org")
    def _manage_org(
        p: Annotated[
            UncodePrincipal,
            Depends(require_uncode_permission(UncodePermission.MANAGE_ORG)),
        ],
    ) -> dict[str, str]:
        return {"role": p.role}

    @app.post("/probe/acl")
    def _manage_acl(
        p: Annotated[
            UncodePrincipal,
            Depends(require_uncode_permission(UncodePermission.MANAGE_ACL)),
        ],
    ) -> dict[str, str]:
        return {"role": p.role}

    @app.post("/probe/ingest")
    def _ingest_docs(
        p: Annotated[
            UncodePrincipal,
            Depends(require_uncode_permission(UncodePermission.INGEST_DOCS)),
        ],
    ) -> dict[str, str]:
        return {"role": p.role}

    check_router_auth(app)
    app.dependency_overrides[get_current_uncode_user] = lambda: caller_ref["principal"]

    with TestClient(app) as client:
        # MEMBER: only read:docs
        caller_ref["principal"] = _principal("member")
        assert client.get("/probe/read").status_code == 200
        assert client.post("/probe/connectors").status_code == 403
        assert client.put("/probe/branding").status_code == 403
        assert client.post("/probe/admin-role").status_code == 403
        assert client.post("/probe/org").status_code == 403
        assert client.post("/probe/acl").status_code == 403
        assert client.post("/probe/ingest").status_code == 403

        # CURATOR: read:docs, ingest:docs, manage:connectors, manage:acl — NOT manage:branding/org
        caller_ref["principal"] = _principal("curator")
        assert client.get("/probe/read").status_code == 200
        assert client.post("/probe/ingest").status_code == 200
        assert client.post("/probe/connectors").status_code == 200
        assert client.put("/probe/branding").status_code == 403
        assert client.post("/probe/admin-role").status_code == 403
        assert client.post("/probe/org").status_code == 403
        assert client.post("/probe/acl").status_code == 200

        # ADMIN: all 6 permissions
        caller_ref["principal"] = _principal("admin")
        assert client.get("/probe/read").status_code == 200
        assert client.post("/probe/ingest").status_code == 200
        assert client.post("/probe/connectors").status_code == 200
        assert client.put("/probe/branding").status_code == 200
        assert client.post("/probe/admin-role").status_code == 200
        assert client.post("/probe/org").status_code == 200
        assert client.post("/probe/acl").status_code == 200


def test_acl_principals_and_fail_closed_chunk_filtering(rbac_db: Session) -> None:
    member = _principal("member", org_id="org_alpha", email="alice@alpha.com")
    admin_alpha = _principal("admin", org_id="org_alpha", email="admin@alpha.com")

    member_acls = set(build_user_acl_principals(member, groups=("eng",)))
    assert PUBLIC_DOC_PAT in member_acls
    assert "user_email:alice@alpha.com" in member_acls
    assert "group:eng" in member_acls

    # Persist ACL rows in UncodeDocumentAccess
    rbac_db.add(
        UncodeDocumentAccess(
            org_id="org_alpha",
            document_id="doc-public",
            acl_entries=[PUBLIC_DOC_PAT],
            is_public=True,
        )
    )
    rbac_db.add(
        UncodeDocumentAccess(
            org_id="org_alpha",
            document_id="doc-eng",
            acl_entries=["group:eng"],
            is_public=False,
        )
    )
    rbac_db.add(
        UncodeDocumentAccess(
            org_id="org_alpha",
            document_id="doc-secret",
            acl_entries=["user_email:ceo@alpha.com"],
            is_public=False,
        )
    )
    rbac_db.add(
        UncodeDocumentAccess(
            org_id="org_beta",
            document_id="doc-beta-public",
            acl_entries=[PUBLIC_DOC_PAT],
            is_public=True,
        )
    )
    rbac_db.commit()

    def _inf_chunk(doc_id: str, org_id: str) -> InferenceChunk:
        return InferenceChunk(
            chunk_id=0,
            blurb=doc_id,
            content=f"Content for {doc_id}",
            source_links=None,
            image_file_id=None,
            section_continuation=False,
            document_id=doc_id,
            source_type=DocumentSource.NOTION,
            semantic_identifier=doc_id,
            title=doc_id,
            boost=1,
            score=0.9,
            hidden=False,
            metadata={"org_id": org_id},
            match_highlights=[],
            doc_summary="",
            chunk_context="",
            updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        )

    chunks = [
        _inf_chunk("doc-public", "org_alpha"),
        _inf_chunk("doc-eng", "org_alpha"),
        _inf_chunk("doc-secret", "org_alpha"),
        _inf_chunk("doc-no-acl", "org_alpha"),
        _inf_chunk("doc-beta-public", "org_beta"),
    ]
    doc_acls = {
        "doc-public": [PUBLIC_DOC_PAT],
        "doc-eng": ["group:eng"],
        "doc-secret": ["user_email:ceo@alpha.com"],
        "doc-no-acl": [],
        "doc-beta-public": [PUBLIC_DOC_PAT],
    }

    filtered_member = filter_chunks_by_acl(
        chunks,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=list(member_acls),
        ),
        doc_acls=doc_acls,
    )
    member_doc_ids = {c.document_id for c in filtered_member}
    assert member_doc_ids == {"doc-public", "doc-eng"}

    # Even Admin in org_alpha NEVER sees org_beta chunks or empty-ACL chunks
    admin_acls = set(build_user_acl_principals(admin_alpha, groups=()))
    filtered_admin = filter_chunks_by_acl(
        chunks,
        filters=IndexFilters(
            tenant_id="org_alpha",
            access_control_list=list(admin_acls),
        ),
        doc_acls=doc_acls,
    )
    admin_doc_ids = {c.document_id for c in filtered_admin}
    assert "doc-public" in admin_doc_ids
    assert "doc-beta-public" not in admin_doc_ids
    assert "doc-no-acl" not in admin_doc_ids


def test_branding_put_and_delete_require_admin_role(rbac_db: Session) -> None:
    caller_ref = {"principal": _principal("member", org_id="org_alpha")}

    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(branding_router)
    check_router_auth(app)
    app.dependency_overrides[get_session] = lambda: rbac_db
    app.dependency_overrides[get_current_uncode_user] = lambda: caller_ref["principal"]

    with TestClient(app) as client:
        # Member can read branding, but PUT/DELETE must return 403
        assert client.get("/uncode/branding").status_code == 200
        assert (
            client.put(
                "/uncode/branding",
                json={"app_name": "Member Hijack"},
            ).status_code
            == 403
        )
        assert client.delete("/uncode/branding").status_code == 403

        # Curator also cannot mutate branding (403)
        caller_ref["principal"] = _principal("curator", org_id="org_alpha")
        assert (
            client.put(
                "/uncode/branding",
                json={"app_name": "Curator Hijack"},
            ).status_code
            == 403
        )
        assert client.delete("/uncode/branding").status_code == 403

        # Admin succeeds (200)
        caller_ref["principal"] = _principal("admin", org_id="org_alpha")
        ok_put = client.put(
            "/uncode/branding",
            json={"app_name": "Alpha Brand"},
        )
        assert ok_put.status_code == 200
        assert ok_put.json()["app_name"] == "Alpha Brand"
        assert client.delete("/uncode/branding").status_code == 200


def test_query_router_enforces_document_access_acl_and_org_isolation(
    rbac_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rbac_db.add_all(
        [
            UncodeDocumentAccess(
                org_id="org_alpha",
                document_id="doc-pub",
                acl_entries=[PUBLIC_DOC_PAT],
                is_public=True,
            ),
            UncodeDocumentAccess(
                org_id="org_alpha",
                document_id="doc-ceo",
                acl_entries=["user_email:ceo@alpha.com"],
                is_public=False,
            ),
            UncodeDocumentAccess(
                org_id="org_beta",
                document_id="doc-beta",
                acl_entries=[PUBLIC_DOC_PAT],
                is_public=True,
            ),
        ]
    )
    rbac_db.commit()

    rags: dict[str, _FakeLightRAGRuntime] = {}

    def _rag_factory(org_id: str) -> _FakeLightRAGRuntime:
        rags.setdefault(org_id, _FakeLightRAGRuntime(workspace=org_id))
        return rags[org_id]

    idx = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id="org_alpha", multitenant=False),
        rag_factory=_rag_factory,
    )
    idx.index(
        [
            _make_chunk(
                doc_id="doc-pub",
                content="Public company handbook.",
                tenant_id="org_alpha",
                access=default_public_access,
            ),
            _make_chunk(
                doc_id="doc-ceo",
                content="Confidential board deck.",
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
                doc_id="doc-beta",
                content="Beta public handbook.",
                tenant_id="org_beta",
                access=default_public_access,
            ),
        ],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                "doc-pub": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
                "doc-ceo": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
                "doc-beta": IndexingMetadata.ChunkCounts(
                    old_chunk_cnt=0, new_chunk_cnt=1
                ),
            }
        ),
    )

    caller_ref = {
        "principal": _principal("member", org_id="org_alpha", email="alice@alpha.com")
    }
    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(query_router)
    app.dependency_overrides[get_session] = lambda: rbac_db
    app.dependency_overrides[get_current_uncode_user] = lambda: caller_ref["principal"]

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

    with TestClient(app) as client:
        # Alice (member) only sees public doc-pub, NOT doc-ceo or doc-beta
        alice_resp = client.post(
            "/uncode/query",
            json={"query": "handbook", "num_to_retrieve": 10},
        )
        assert alice_resp.status_code == 200
        alice_payload = alice_resp.json()
        alice_chunks = (
            alice_payload.get("chunks", alice_payload)
            if isinstance(alice_payload, dict)
            else alice_payload
        )
        alice_ids = {c["document_id"] for c in alice_chunks}
        assert "doc-pub" in alice_ids
        assert "doc-ceo" not in alice_ids
        assert "doc-beta" not in alice_ids

        # CEO sees both doc-pub and doc-ceo, still NEVER doc-beta
        caller_ref["principal"] = _principal(
            "member", org_id="org_alpha", email="ceo@alpha.com"
        )
        ceo_resp = client.post(
            "/uncode/query",
            json={"query": "handbook", "num_to_retrieve": 10},
        )
        assert ceo_resp.status_code == 200
        ceo_payload = ceo_resp.json()
        ceo_chunks = (
            ceo_payload.get("chunks", ceo_payload)
            if isinstance(ceo_payload, dict)
            else ceo_payload
        )
        ceo_ids = {c["document_id"] for c in ceo_chunks}
        assert "doc-pub" in ceo_ids
        assert "doc-ceo" in ceo_ids
        assert "doc-beta" not in ceo_ids


def test_alembic_u0003_rbac_acl_migration_contract() -> None:
    backend_root = Path(__file__).resolve().parents[3]
    migration_path = backend_root / "alembic" / "versions" / "u0003_uncode_rbac_acl.py"
    assert migration_path.exists(), f"Missing migration: {migration_path}"

    source = migration_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assignments: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                assignments[target.id] = node.value.value

    assert assignments.get("revision") == "u0003_rbac_acl"
    assert assignments.get("down_revision") == "u0002_branding"
    assert "uncode_document_access" in source
    assert "ENABLE ROW LEVEL SECURITY" in source or "rls_policy_sql" in source
    assert "uncode_app" in source
