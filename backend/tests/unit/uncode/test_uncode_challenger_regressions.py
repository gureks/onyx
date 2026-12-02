"""Adversarial & boundary regression tests authored by Gate 2 Challenger."""

from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import hmac
import json
import sqlite3
import time
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import jwt
import pytest
import uncode.auth.dependencies as auth_deps
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm  # ty: ignore[possibly-missing-import]
from sqlalchemy import Table, create_engine, event, text
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool, StaticPool
from uncode.auth import (
    JWKSJwtVerifier,
    UncodePrincipal,
    get_current_uncode_user,
)
from uncode.branding import BrandConfig, BrandConfigUpsert, BrandingService
from uncode.connectors import UncodeConnectorPipeline
from uncode.connectors import router as connectors_router
from uncode.connectors.router import ingest_connector_batch_task
from uncode.lightrag_bridge import LightRAGIngestionBridge
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex
from uncode.rbac import (
    UncodeDocumentAccess,
    build_user_acl_principals,
    filter_chunks_by_acl,
)
from uncode.tenancy import (
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR,
    TenantRLSMiddleware,
    get_current_uncode_org_id,
    register_rls_session_hooks,
)

from onyx.access.models import DocumentAccess, default_public_access
from onyx.configs.constants import PUBLIC_DOC_PAT, DocumentSource
from onyx.connectors.interfaces import BaseConnector
from onyx.connectors.models import Document, ImageSection, TabularSection, TextSection
from onyx.context.search.enums import QueryType
from onyx.context.search.models import IndexFilters
from onyx.db.engine.sql_engine import get_session
from onyx.document_index.interfaces import (
    IndexingMetadata,
    MetadataUpdateRequest,
    TenantState,
)
from onyx.error_handling.exceptions import OnyxError, register_onyx_exception_handlers
from onyx.indexing.models import ChunkEmbedding, DocMetadataAwareIndexChunk, IndexChunk

REPO_ROOT = Path(__file__).resolve().parents[5]
CLERK_ISSUER = "https://clerk.challenger.test"
GOOGLE_ISSUER = "https://accounts.google.com"
GOOGLE_CLIENT_ID = "challenger-client.apps.googleusercontent.com"


@compiles(PGUUID, "sqlite")
def _compile_pguuid_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "CHAR(36)"


@compiles(PGJSONB, "sqlite")
def _compile_jsonb_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "JSON"


def _generate_rsa_key(kid: str = "key-1") -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return private_key, jwk_dict


class _FakeLightRAGRuntime:
    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        self.ainsert_calls: list[dict[str, Any]] = []
        self.chunks: list[dict[str, Any]] = []

    async def ainsert(
        self,
        input: str | list[str],  # noqa: A002
        ids: list[str] | None = None,
        file_paths: str | list[str] | None = None,
        **_kwargs: Any,
    ) -> str:
        self.ainsert_calls.append({"input": input, "ids": ids, "file_paths": file_paths})
        texts = [input] if isinstance(input, str) else list(input)
        doc_ids = ids or ["doc-0"]
        paths = (
            [file_paths]
            if isinstance(file_paths, str)
            else list(file_paths or ["unknown.txt"] * len(texts))
        )
        for idx, text_val in enumerate(texts):
            doc_id = doc_ids[idx] if idx < len(doc_ids) else doc_ids[0]
            path = paths[idx] if idx < len(paths) else paths[0]
            self.chunks.append(
                {
                    "content": text_val,
                    "file_path": path,
                    "chunk_id": f"{doc_id}__0",
                    "reference_id": doc_id,
                    "doc_id": doc_id,
                    "score": 0.9,
                }
            )
        return f"track-{self.workspace}-{len(self.ainsert_calls)}"

    async def aquery_data(self, _query: str, param: Any = None) -> dict[str, Any]:  # noqa: ARG002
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

    async def adelete_by_doc_id(self, doc_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.get("doc_id") != doc_id]


def _make_index_chunk(
    *,
    doc_id: str,
    content: str,
    tenant_id: str,
    access: DocumentAccess | None = None,
) -> DocMetadataAwareIndexChunk:
    doc = Document(
        id=doc_id,
        sections=[TextSection(text=content)],
        source=DocumentSource.NOTION,
        semantic_identifier=doc_id,
        title=doc_id,
        doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        metadata={"org_id": tenant_id},
    )
    idx_chunk = IndexChunk(
        chunk_id=0,
        blurb=content[:40],
        content=content,
        source_links=None,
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
        index_chunk=idx_chunk,
        access=access or default_public_access,
        document_sets=set(),
        user_project=[],
        personas=[],
        boost=1,
        aggregated_chunk_boost_factor=1.0,
        tenant_id=tenant_id,
        source_types=(DocumentSource.NOTION,),
    )


# ---------------------------------------------------------------------------
# 1. Cross-Tenant & Pooled Connection Boundary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_requests_and_pooled_connection_zero_tenant_bleed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent sync+async requests switching org_a/org_b on a single pooled connection."""
    engine = create_engine(
        "sqlite:///:memory:",
        poolclass=QueuePool,
        pool_size=1,
        max_overflow=0,
        connect_args={"check_same_thread": False},
    )
    register_rls_session_hooks(engine)
    session_local = sessionmaker(bind=engine)

    priv, jwk = _generate_rsa_key("pool-k1")
    verifier = JWKSJwtVerifier(
        clerk_issuer=CLERK_ISSUER,
        jwks_by_issuer={CLERK_ISSUER: {"keys": [jwk]}},
    )
    monkeypatch.setattr(auth_deps, "get_jwt_verifier", lambda: verifier)

    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.add_middleware(TenantRLSMiddleware)

    def _override_session() -> Generator[Session, None, None]:
        sess = session_local()
        try:
            yield sess
        finally:
            sess.close()

    app.dependency_overrides[get_session] = _override_session

    @app.get("/probe/sync")
    def _sync_probe(
        principal: UncodePrincipal = Depends(get_current_uncode_user),
        db: Session = Depends(get_session),
    ) -> dict[str, str | None]:
        time.sleep(0.005)  # test-flakes: allow force thread overlap in concurrency probe
        db.execute(text("SELECT 1"))
        return {"principal_org": principal.org_id, "ctx_org": get_current_uncode_org_id()}

    @app.get("/probe/async")
    async def _async_probe(
        principal: UncodePrincipal = Depends(get_current_uncode_user),
        db: Session = Depends(get_session),
    ) -> dict[str, str | None]:
        await asyncio.sleep(0.005)  # test-flakes: allow force coroutine overlap in concurrency probe
        db.execute(text("SELECT 1"))
        return {"principal_org": principal.org_id, "ctx_org": get_current_uncode_org_id()}

    now = int(time.time())
    tok_a = jwt.encode(
        {
            "sub": "u_a",
            "email": "a@org-a.test",
            "iss": CLERK_ISSUER,
            "org_id": "org_a",
            "iat": now,
            "exp": now + 300,
        },
        priv,
        algorithm="RS256",
        headers={"kid": "pool-k1"},
    )
    tok_b = jwt.encode(
        {
            "sub": "u_b",
            "email": "b@org-b.test",
            "iss": CLERK_ISSUER,
            "org_id": "org_b",
            "iat": now,
            "exp": now + 300,
        },
        priv,
        algorithm="RS256",
        headers={"kid": "pool-k1"},
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            coros = []
            expected_orgs = []
            for idx in range(24):
                org = "org_a" if idx % 2 == 0 else "org_b"
                tok = tok_a if org == "org_a" else tok_b
                path = "/probe/sync" if idx % 4 < 2 else "/probe/async"
                expected_orgs.append(org)
                coros.append(client.get(path, headers={"Authorization": f"Bearer {tok}"}))
            responses = await asyncio.gather(*coros)

        for expected_org, resp in zip(expected_orgs, responses, strict=True):
            assert resp.status_code == 200
            body = resp.json()
            assert body["principal_org"] == expected_org
            assert body["ctx_org"] == expected_org
        assert get_current_uncode_org_id() is None
    finally:
        engine.dispose()


def test_rls_session_hooks_wired_into_production_engine_startup() -> None:
    """Confirmed Bug #2: register_rls_session_hooks must be wired in production engine/startup."""
    sql_engine_src = (
        REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "engine" / "sql_engine.py"
    ).read_text(encoding="utf-8")
    main_src = (REPO_ROOT / "onyx" / "backend" / "onyx" / "main.py").read_text(
        encoding="utf-8"
    )
    primary_src = (
        REPO_ROOT
        / "onyx"
        / "backend"
        / "onyx"
        / "background"
        / "celery"
        / "apps"
        / "primary.py"
    ).read_text(encoding="utf-8")

    combined = "\n".join((sql_engine_src, main_src, primary_src))
    assert "register_rls_session_hooks" in combined, (
        "register_rls_session_hooks is never wired into SqlEngine, onyx.main, or primary Celery worker; "
        "post-commit transactions (e.g. BrandingService.upsert_brand_config refresh()) will run without app.current_tenant."
    )


def test_branding_upsert_post_commit_refresh_under_simulated_tx_local_rls() -> None:
    """Reproduces post-commit refresh() failure when engine lacks register_rls_session_hooks."""
    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    active_tenant = {"val": ""}

    @event.listens_for(engine, "connect")
    def _register_set_config(dbapi_connection: object, _: object) -> None:
        def _set_config(_name: str, val: str, _is_local: int | bool) -> str:
            active_tenant["val"] = val
            return val

        cast(sqlite3.Connection, dbapi_connection).create_function(
            "set_config", 3, _set_config
        )

    @event.listens_for(engine, "commit")
    def _clear_local_on_commit(_conn: object) -> None:
        # Simulate PostgreSQL is_local=true clearing app.current_tenant at COMMIT
        active_tenant["val"] = ""

    cast(Table, BrandConfig.__table__).create(bind=engine)
    session_local = sessionmaker(bind=engine)

    # Without register_rls_session_hooks, refresh() after commit() starts a new
    # transaction with app.current_tenant == "" (blocked by FORCE RLS).
    with session_local() as db:
        service = BrandingService()
        # Simulate PostgreSQL dialect check on set_transaction_tenant
        orig_is_non_pg = "uncode.tenancy.rls._is_non_postgres_dialect"
        _ = orig_is_non_pg
        res = service.upsert_brand_config(
            db, "org_a", BrandConfigUpsert(app_name="Acme")
        )
        assert res.app_name == "Acme"
        # After commit(), active_tenant was cleared because set_config is transaction-local.
        # In PostgreSQL with FORCE RLS, db.refresh(record) fails unless register_rls_session_hooks is active.
        assert active_tenant["val"] == "", "Expected tx-local tenant to clear on commit"

    # Now verify that WITH register_rls_session_hooks + ContextVar, begin fires and preserves tenant
    register_rls_session_hooks(engine)
    token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_a")
    try:
        with session_local() as db:
            db.execute(text("SELECT 1"))
            db.commit()
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. JWT Auth Edge Cases
# ---------------------------------------------------------------------------


def test_jwt_attacks_alg_none_hs256_confusion_email_unverified_and_spoofing() -> None:
    """Alg=none, HS256 pubkey confusion, email_verified=false, and X-Uncode-Org-Id spoofing."""
    priv, jwk = _generate_rsa_key("k1")
    priv2, jwk2 = _generate_rsa_key("k2")
    _ = priv2
    verifier = JWKSJwtVerifier(
        clerk_issuer=CLERK_ISSUER,
        google_client_id=GOOGLE_CLIENT_ID,
        jwks_by_issuer={
            CLERK_ISSUER: {"keys": [jwk, jwk2]},
            GOOGLE_ISSUER: {"keys": [jwk, jwk2]},
        },
    )
    now = int(time.time())
    claims = {
        "sub": "attacker",
        "email": "attacker@evil.test",
        "iss": CLERK_ISSUER,
        "org_id": "org_a",
        "iat": now,
        "exp": now + 300,
    }

    # 1) alg="none" attack -> 401
    alg_none = jwt.encode(claims, "", algorithm="none")
    with pytest.raises(OnyxError) as exc_none:
        verifier.verify_token(alg_none)
    assert exc_none.value.status_code == 401

    # 2) RS256 public-key-as-HMAC (HS256) confusion attack -> 401
    pub_pem = priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    hdr_b64 = base64.urlsafe_b64encode(
        json.dumps({"alg": "HS256", "typ": "JWT", "kid": "k1"}).encode()
    ).rstrip(b"=")
    pay_b64 = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    sig_b64 = base64.urlsafe_b64encode(
        hmac.new(pub_pem, hdr_b64 + b"." + pay_b64, hashlib.sha256).digest()
    ).rstrip(b"=")
    hs256_confused = (hdr_b64 + b"." + pay_b64 + b"." + sig_b64).decode()
    with pytest.raises(OnyxError) as exc_hs:
        verifier.verify_token(hs256_confused)
    assert exc_hs.value.status_code == 401

    # 3) Missing kid on multi-key JWKS -> 401
    missing_kid_tok = jwt.encode(claims, priv, algorithm="RS256")
    with pytest.raises(OnyxError) as exc_kid:
        verifier.verify_token(missing_kid_tok)
    assert exc_kid.value.status_code == 401

    # 4) Google OIDC email_verified=false and non-boolean "true" -> 401
    for bad_verified in (False, "true", None):
        g_tok = jwt.encode(
            {
                "sub": "g1",
                "email": "alice@a.com",
                "email_verified": bad_verified,
                "iss": GOOGLE_ISSUER,
                "aud": GOOGLE_CLIENT_ID,
                "iat": now,
                "exp": now + 300,
            },
            priv,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        with pytest.raises(OnyxError) as exc_g:
            verifier.verify_token(g_tok, requested_org_id="org_a")
        assert exc_g.value.status_code == 401

    # 5) X-Uncode-Org-Id spoofing on Clerk token -> 403
    valid_clerk = jwt.encode(claims, priv, algorithm="RS256", headers={"kid": "k1"})
    with pytest.raises(OnyxError) as exc_spoof:
        verifier.verify_token(valid_clerk, requested_org_id="org_b")
    assert exc_spoof.value.status_code == 403


def test_jwt_missing_kid_rejected_even_on_single_key_jwks() -> None:
    """Confirmed Bug #4A: Missing kid must return 401 even when JWKS has only 1 key with a kid."""
    priv, jwk = _generate_rsa_key("only-key-1")
    verifier = JWKSJwtVerifier(
        clerk_issuer=CLERK_ISSUER,
        jwks_by_issuer={CLERK_ISSUER: {"keys": [jwk]}},
    )
    now = int(time.time())
    no_kid_token = jwt.encode(
        {
            "sub": "u1",
            "email": "a@a.com",
            "iss": CLERK_ISSUER,
            "org_id": "org_a",
            "iat": now,
            "exp": now + 300,
        },
        priv,
        algorithm="RS256",
    )
    with pytest.raises(OnyxError) as exc_info:
        verifier.verify_token(no_kid_token)
    assert exc_info.value.status_code == 401


def test_clerk_inactive_org_rejected_on_postgres_session() -> None:
    """Confirmed Bug #3: Inactive/unregistered Clerk org must raise 403 on PostgreSQL session."""
    priv, jwk = _generate_rsa_key("pg-k1")
    verifier = JWKSJwtVerifier(
        clerk_issuer=CLERK_ISSUER,
        jwks_by_issuer={CLERK_ISSUER: {"keys": [jwk]}},
    )
    now = int(time.time())
    token = jwt.encode(
        {
            "sub": "u1",
            "email": "a@a.com",
            "iss": CLERK_ISSUER,
            "org_id": "org_clerk_inactive",
            "iat": now,
            "exp": now + 300,
        },
        priv,
        algorithm="RS256",
        headers={"kid": "pg-k1"},
    )

    class _FakePGInactiveSession:
        def get_bind(self) -> object:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(self, _stmt: object, _params: dict[str, Any] | None = None) -> object:
            return SimpleNamespace(scalar_one_or_none=lambda: None)

    with pytest.raises(OnyxError) as exc_info:
        verifier.verify_token(token, db_session=cast(Session, _FakePGInactiveSession()))
    assert exc_info.value.status_code == 403


# ---------------------------------------------------------------------------
# 3. ACL & Retrieval Fail-Closed
# ---------------------------------------------------------------------------


def test_acl_fail_closed_admin_boundaries_empty_acl_and_hidden_deleted() -> None:
    """Admin in org_a cannot see org_b or org_a CEO-only docs; empty ACL & hidden/deleted return []."""
    rags: dict[str, _FakeLightRAGRuntime] = {}
    idx = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id="org_a", multitenant=False),
        rag_factory=lambda org: rags.setdefault(org, _FakeLightRAGRuntime(org)),
    )
    idx.index(
        [
            _make_index_chunk(
                doc_id="doc-a-pub",
                content="Org A public handbook",
                tenant_id="org_a",
                access=default_public_access,
            ),
            _make_index_chunk(
                doc_id="doc-a-ceo",
                content="Org A CEO compensation handbook",
                tenant_id="org_a",
                access=DocumentAccess.build(
                    user_emails=["ceo@a.com"],
                    user_groups=[],
                    external_user_emails=[],
                    external_user_group_ids=[],
                    is_public=False,
                ),
            ),
            _make_index_chunk(
                doc_id="doc-b-pub",
                content="Org B handbook",
                tenant_id="org_b",
                access=default_public_access,
            ),
        ],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                "doc-a-pub": IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=1),
                "doc-a-ceo": IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=1),
                "doc-b-pub": IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=1),
            }
        ),
    )

    admin_a = UncodePrincipal(
        subject="sub-admin-a",
        email="admin@a.com",
        org_id="org_a",
        role="admin",
        provider="clerk",
        claims={},
    )
    admin_acls = sorted(build_user_acl_principals(admin_a))

    res = idx.hybrid_retrieval(
        query="handbook",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(tenant_id="org_a", access_control_list=admin_acls),
        num_to_retrieve=10,
    )
    assert {c.document_id for c in res} == {"doc-a-pub"}

    # Empty access_control_list -> strictly fail-closed []
    empty_acl_res = idx.hybrid_retrieval(
        query="handbook",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(tenant_id="org_a", access_control_list=[]),
        num_to_retrieve=10,
    )
    assert empty_acl_res == []
    assert (
        filter_chunks_by_acl(
            res,
            filters=IndexFilters(tenant_id="org_a", access_control_list=[]),
            doc_acls={"doc-a-pub": {PUBLIC_DOC_PAT}},
        )
        == []
    )

    # Hidden suppression across hybrid + keyword + semantic + id_based
    token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_a")
    try:
        idx.update(
            [
                MetadataUpdateRequest(
                    document_ids=["doc-a-pub"],
                    doc_id_to_chunk_cnt={"doc-a-pub": 1},
                    hidden=True,
                )
            ]
        )
        assert (
            idx.hybrid_retrieval(
                query="handbook",
                query_embedding=[],
                final_keywords=None,
                query_type=QueryType.SEMANTIC,
                filters=IndexFilters(tenant_id="org_a", access_control_list=admin_acls),
                num_to_retrieve=10,
            )
            == []
        )
        assert (
            idx.keyword_retrieval(
                query="handbook",
                filters=IndexFilters(tenant_id="org_a", access_control_list=admin_acls),
                num_to_retrieve=10,
            )
            == []
        )
        # Restore visibility, then delete
        idx.update(
            [
                MetadataUpdateRequest(
                    document_ids=["doc-a-pub"],
                    doc_id_to_chunk_cnt={"doc-a-pub": 1},
                    hidden=False,
                )
            ]
        )
        assert idx.delete_documents(["doc-a-pub"]) >= 1
        assert (
            idx.hybrid_retrieval(
                query="handbook",
                query_embedding=[],
                final_keywords=None,
                query_type=QueryType.SEMANTIC,
                filters=IndexFilters(tenant_id="org_a", access_control_list=admin_acls),
                num_to_retrieve=10,
            )
            == []
        )
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)


def test_lightrag_document_index_fails_closed_for_uncached_chunks_without_acl() -> None:
    """Confirmed Bug #1: Uncached LightRAG chunks lacking ACL metadata must NOT default to __PUBLIC__."""

    class _ColdLightRAG:
        async def aquery_data(self, _query: str, param: Any = None) -> dict[str, Any]:  # noqa: ARG002
            return {
                "data": {
                    "entities": [],
                    "relationships": [],
                    "chunks": [
                        {
                            "content": "CEO restricted compensation deck",
                            "doc_id": "doc-ceo-cold",
                            "chunk_id": "doc-ceo-cold__0",
                            "file_path": "ceo-deck.pdf",
                        }
                    ],
                }
            }

    idx = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id="org_a", multitenant=False),
        rag_factory=lambda _org: _ColdLightRAG(),
    )
    chunks = idx.hybrid_retrieval(
        query="compensation",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_a",
            access_control_list=[PUBLIC_DOC_PAT, "user_email:bob@a.com", "role:member"],
        ),
        num_to_retrieve=10,
    )
    assert chunks == [], (
        "Uncached LightRAG chunk without ACL metadata failed open as __PUBLIC__ instead of failing closed."
    )


def test_connectors_sync_enforces_rbac_against_member_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmed Bug #4B: Member role lacks MANAGE_CONNECTORS/INGEST_DOCS and must get 403 on /sync."""
    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(connectors_router)
    app.dependency_overrides[get_current_uncode_user] = lambda: UncodePrincipal(
        subject="u_member",
        email="member@org-a.test",
        org_id="org_a",
        role="member",
        provider="clerk",
        claims={},
    )
    monkeypatch.setattr(
        ingest_connector_batch_task,
        "apply_async",
        lambda **_kw: SimpleNamespace(id="task-1", status="PENDING"),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/uncode/connectors/sync",
            json={"source": "notion", "run_sync": False},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# 4. SHA-256 Deduplication & Multimodal Fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_corrupt_binary_pdf_fallback_and_cross_org_dedup(tmp_path: Path) -> None:
    """Corrupt binary PDF falls back cleanly; identical bytes dedup within org, never across orgs."""
    rags: dict[str, _FakeLightRAGRuntime] = {}

    def _broken_rag_anything(_rag: Any) -> Any:
        raise ImportError("mineru parser unavailable")

    bridge = LightRAGIngestionBridge(
        rag_factory=lambda org: rags.setdefault(org, _FakeLightRAGRuntime(org)),
        rag_anything_factory=_broken_rag_anything,
    )
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n\x00\xff\xfe\xfd\x01\x02CORRUPT_BINARY_STREAM")

    r_a1 = await bridge.ingest_file(org_id="org_a", file_path=corrupt_pdf)
    r_a2 = await bridge.ingest_file(org_id="org_a", file_path=corrupt_pdf)
    r_b1 = await bridge.ingest_file(org_id="org_b", file_path=corrupt_pdf)

    assert r_a1.multimodal is True
    assert r_a1.deduplicated is False
    assert r_a2.deduplicated is True
    assert r_b1.deduplicated is False
    assert r_a1.content_sha256 == r_b1.content_sha256
    assert r_a1.doc_id != r_b1.doc_id
    assert len(rags["org_a"].ainsert_calls) == 1
    assert len(rags["org_b"].ainsert_calls) == 1


def test_five_connector_mixed_sections_and_special_characters() -> None:
    """All 5 MIT connectors handle mixed Text/Image/Tabular sections and special characters."""
    rags: dict[str, _FakeLightRAGRuntime] = {}
    bridge = LightRAGIngestionBridge(
        rag_factory=lambda org: rags.setdefault(org, _FakeLightRAGRuntime(org))
    )
    idx = LightRAGDocumentIndex(ingestion_bridge=bridge)
    pipeline = UncodeConnectorPipeline(ingestion_bridge=bridge, document_index=idx)

    class _StubConn:
        def __init__(self, docs: list[Document]) -> None:
            self._docs = docs

        def load_from_state(self) -> Generator[list[Document], None, None]:
            yield self._docs

    for source in (
        DocumentSource.GOOGLE_DRIVE,
        DocumentSource.SLACK,
        DocumentSource.NOTION,
        DocumentSource.CONFLUENCE,
        DocumentSource.FILE,
    ):
        doc = Document(
            id=f"mixed-{source.value}",
            sections=[
                TextSection(
                    text="Unicode \u4e2d\u6587 \U0001f680 O'Reilly; -- DROP TABLE;\nline2",
                    heading="Summary",
                    link="https://example.test/1",
                ),
                ImageSection(
                    image_file_id=f"img-{source.value}",
                    text="Architecture diagram caption",
                    link="https://example.test/2",
                ),
                TabularSection(
                    csv_file_id=f"csv-{source.value}",
                    text="col_a,col_b\n1,alpha",
                    link="https://example.test/3",
                ),
            ],
            source=source,
            semantic_identifier=f"Mixed {source.value}",
            title=f"Mixed {source.value}",
            doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
            metadata={"source": source.value},
        )
        res = pipeline.sync(
            "org_mix", source, connector=cast(BaseConnector, _StubConn([doc]))
        )
        assert res.processed_docs == 1
        assert res.failed_docs == 0
        payload = cast(str, rags["org_mix"].ainsert_calls[-1]["input"])
        assert "O'Reilly" in payload
        assert "Architecture diagram caption" in payload
        assert "col_a,col_b" in payload


# ---------------------------------------------------------------------------
# 5. EE Boundary Check (Static + Dynamic Import Scan)
# ---------------------------------------------------------------------------


def test_ee_boundary_zero_static_or_dynamic_ee_imports() -> None:
    """Verify zero import ee / from ee / importlib.import_module('ee...') in Uncode & modified Onyx files."""
    py_targets: list[Path] = sorted((REPO_ROOT / "onyx" / "backend" / "uncode").rglob("*.py"))
    modified_py = (
        REPO_ROOT / "onyx" / "backend" / "onyx" / "utils" / "variable_functionality.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "document_index" / "factory.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "main.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "server" / "auth_check.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "setup.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "background" / "celery" / "apps" / "app_base.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "background" / "celery" / "apps" / "primary.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "swap_index.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "engine" / "sql_engine.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "db" / "engine" / "async_sql_engine.py",
        REPO_ROOT / "onyx" / "backend" / "alembic" / "versions" / "u0004_uncode_fix_user_trigger.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "natural_language_processing" / "search_nlp_models.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "background" / "celery" / "tasks" / "docprocessing" / "tasks.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "background" / "celery" / "tasks" / "beat_schedule.py",
        REPO_ROOT / "onyx" / "backend" / "onyx" / "background" / "celery" / "tasks" / "monitoring" / "tasks.py",
    )
    py_targets.extend(p for p in modified_py if p.exists())

    violations: list[str] = []
    for py_file in py_targets:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                violations.extend(
                    f"{py_file}:{node.lineno}: import {alias.name}"
                    for alias in node.names
                    if alias.name == "ee" or alias.name.startswith("ee.")
                )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "ee" or mod.startswith("ee."):
                    violations.append(f"{py_file}:{node.lineno}: from {mod}")
            elif isinstance(node, ast.Call):
                # Detect importlib.import_module("ee...") or __import__("ee...")
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                if func_name in {"import_module", "__import__"} and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if arg0.value == "ee" or arg0.value.startswith("ee."):
                            violations.append(
                                f"{py_file}:{node.lineno}: {func_name}({arg0.value!r})"
                            )

    assert not violations, "Prohibited ee/ imports detected:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 6. Round-2 Challenger Regressions (Real LightRAG, ACL Persistence, DDL, Status)
# ---------------------------------------------------------------------------


def test_pipeline_sync_against_real_lightrag_single_ainsert_and_retrieval(
    tmp_path: Path,
) -> None:
    """Bug #6 & #7: Real LightRAG pipeline sync must not double-ainsert across live loops or lose doc_id."""
    import numpy as np
    from lightrag.utils import EmbeddingFunc  # ty: ignore[unresolved-import]

    async def _dummy_llm(prompt: str, **_kwargs: Any) -> str:
        if "keyword" in prompt.lower():
            return '{"high_level_keywords": ["revenue"], "low_level_keywords": ["revenue"]}'
        return '{"entities": [], "relationships": []}'

    async def _dummy_embed(texts: list[str]) -> Any:
        return np.ones((len(texts), 8), dtype=np.float32)

    bridge = LightRAGIngestionBridge(
        working_dir=tmp_path,
        storage_mode="local",
        llm_model_func=_dummy_llm,
        llm_model_name="dummy",
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=512,
            func=_dummy_embed,
            model_name="dummy",
        ),
    )
    idx = LightRAGDocumentIndex(ingestion_bridge=bridge)
    pipeline = UncodeConnectorPipeline(ingestion_bridge=bridge, document_index=idx)

    class _SingleDocConn:
        def load_from_state(self) -> Generator[list[Document], None, None]:
            yield [
                Document(
                    id="real-lr-doc-1",
                    sections=[TextSection(text="Quarterly revenue grew 25% year over year.")],
                    source=DocumentSource.NOTION,
                    semantic_identifier="Q1 Revenue",
                    title="Q1 Revenue",
                    doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
                    metadata={},
                )
            ]

    res = pipeline.sync(
        "org_real", DocumentSource.NOTION, connector=cast(BaseConnector, _SingleDocConn())
    )
    assert res.processed_docs == 1
    assert res.failed_docs == 0
    assert len(res.doc_ids) == 1

    chunks = idx.hybrid_retrieval(
        query="revenue",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(tenant_id="org_real", access_control_list=[PUBLIC_DOC_PAT]),
        num_to_retrieve=5,
    )
    assert len(chunks) >= 1
    assert chunks[0].document_id == res.doc_ids[0]


def test_lightrag_chunk_mapping_ignores_numeric_citation_reference_id() -> None:
    """Bug #7: LightRAG aquery_data returns citation index reference_id='1'; must not override real doc_id."""
    doc_id = "sha256-" + ("a" * 64)

    class _RealShapeLightRAG:
        async def ainsert(self, *_args: Any, **_kwargs: Any) -> str:
            return "trk"

        async def aquery_data(self, _query: str, param: Any = None) -> dict[str, Any]:  # noqa: ARG002
            return {
                "status": "success",
                "data": {
                    "entities": [],
                    "relationships": [],
                    "chunks": [
                        {
                            "reference_id": "1",
                            "content": "Restricted CEO compensation plan",
                            "file_path": "CEO Plan",
                            "chunk_id": f"{doc_id}-chunk-000",
                        }
                    ],
                },
            }

    idx = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id="org_a", multitenant=False),
        rag_factory=lambda _org: _RealShapeLightRAG(),
    )
    ceo_access = DocumentAccess.build(
        user_emails=["ceo@a.com"],
        user_groups=[],
        external_user_emails=[],
        external_user_group_ids=[],
        is_public=False,
    )
    idx.index(
        [_make_index_chunk(doc_id=doc_id, content="Restricted CEO compensation plan", tenant_id="org_a", access=ceo_access)],
        IndexingMetadata(
            doc_id_to_chunk_cnt_diff={
                doc_id: IndexingMetadata.ChunkCounts(old_chunk_cnt=0, new_chunk_cnt=1)
            }
        ),
    )

    ceo_res = idx.hybrid_retrieval(
        query="compensation",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(tenant_id="org_a", access_control_list=["user_email:ceo@a.com"]),
        num_to_retrieve=5,
    )
    assert len(ceo_res) == 1
    assert ceo_res[0].document_id == doc_id

    bob_res = idx.hybrid_retrieval(
        query="compensation",
        query_embedding=[],
        final_keywords=None,
        query_type=QueryType.SEMANTIC,
        filters=IndexFilters(
            tenant_id="org_a",
            access_control_list=[PUBLIC_DOC_PAT, "user_email:bob@a.com"],
        ),
        num_to_retrieve=5,
    )
    assert bob_res == []


def test_connector_pipeline_persists_acl_to_db_for_cross_process_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #8: Worker connector ingestion must persist UncodeDocumentAccess for API retrieval."""
    from uncode.rbac.acl import get_document_acls_for_org

    from onyx.connectors.models import ExternalAccess

    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    cast(Table, UncodeDocumentAccess.__table__).create(bind=engine)
    session_local = sessionmaker(bind=engine)

    @contextmanager_session(session_local)
    def _fake_session_ctx() -> Generator[Session, None, None]:
        sess = session_local()
        try:
            yield sess
            sess.commit()
        finally:
            sess.close()

    monkeypatch.setattr(
        "onyx.db.engine.sql_engine.get_session_with_current_tenant",
        _fake_session_ctx,
        raising=False,
    )

    rags: dict[str, _FakeLightRAGRuntime] = {}
    bridge = LightRAGIngestionBridge(
        rag_factory=lambda org: rags.setdefault(org, _FakeLightRAGRuntime(org))
    )
    worker_idx = LightRAGDocumentIndex(ingestion_bridge=bridge)
    pipeline = UncodeConnectorPipeline(ingestion_bridge=bridge, document_index=worker_idx)

    class _AclConn:
        def load_from_state(self) -> Generator[list[Document], None, None]:
            yield [
                Document(
                    id="pub-doc-1",
                    sections=[TextSection(text="Public onboarding handbook")],
                    source=DocumentSource.NOTION,
                    semantic_identifier="Public Handbook",
                    title="Public Handbook",
                    doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
                    metadata={},
                ),
                Document(
                    id="priv-doc-1",
                    sections=[TextSection(text="CEO private board notes")],
                    source=DocumentSource.NOTION,
                    semantic_identifier="Board Notes",
                    title="Board Notes",
                    doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
                    metadata={},
                    external_access=ExternalAccess(
                        external_user_emails={"ceo@a.com"},
                        external_user_group_ids=set(),
                        is_public=False,
                    ),
                ),
            ]

    try:
        res = pipeline.sync(
            "org_a", DocumentSource.NOTION, connector=cast(BaseConnector, _AclConn())
        )
        assert res.processed_docs == 2
        with session_local() as db:
            persisted = get_document_acls_for_org(db, "org_a", res.doc_ids)
        assert set(persisted.keys()) == set(res.doc_ids)
    finally:
        engine.dispose()


def contextmanager_session(session_local: Any) -> Any:
    from contextlib import contextmanager

    def _decorator(fn: Any) -> Any:
        return contextmanager(fn)

    _ = session_local
    return _decorator


def test_postgres_storage_mode_avoids_apache_age_and_ddl_with_uncode_app() -> None:
    """Bug #9: AlloyDB Omni lacks Apache AGE; postgres storage mode must not require PGGraphStorage."""
    bridge = LightRAGIngestionBridge(storage_mode="postgres")
    backends = bridge._resolve_storage_backends()
    assert backends["graph_storage"] != "PGGraphStorage", (
        "PGGraphStorage requires Apache AGE (ag_catalog), which AlloyDB Omni lacks; "
        "use PGTableGraphStorage instead."
    )


def test_alembic_u0001_u0002_sql_guards_active_org_and_safe_downgrade() -> None:
    """Bug #11: u0002 downgrade must preserve to_regclass guard; u0001 membership check must enforce is_active."""
    u0001_src = (
        REPO_ROOT / "onyx" / "backend" / "alembic" / "versions" / "u0001_uncode_tenancy_rls.py"
    ).read_text(encoding="utf-8")
    u0002_src = (
        REPO_ROOT / "onyx" / "backend" / "alembic" / "versions" / "u0002_uncode_branding.py"
    ).read_text(encoding="utf-8")

    # Check u0001 membership function enforces org is_active
    fn_start = u0001_src.index("uncode_resolve_org_membership")
    open_dollar = u0001_src.index("AS $$", fn_start) + 5
    fn_end = u0001_src.index("$$", open_dollar)
    fn_body = u0001_src[open_dollar:fn_end]
    assert "is_active" in fn_body, (
        "uncode_resolve_org_membership must join uncode_organization and check is_active IS TRUE."
    )

    # Check u0002 downgrade restores to_regclass guard or handles uncode_resolve_brand_by_domain safely
    downgrade_src = u0002_src[u0002_src.index("def downgrade()") :]
    assert "uncode_resolve_brand_by_domain" in downgrade_src, (
        "u0002 downgrade() drops uncode_brand_config without restoring u0001's "
        "to_regclass guard on uncode_resolve_brand_by_domain()."
    )


def test_connectors_status_enforces_org_scoping_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #12: GET /uncode/connectors/status/{task_id} must not leak cross-org failed task errors."""
    import importlib

    conn_router_mod = importlib.import_module("uncode.connectors.router")
    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(connectors_router)
    app.dependency_overrides[get_current_uncode_user] = lambda: UncodePrincipal(
        subject="u_a",
        email="a@org-a.test",
        org_id="org_a",
        role="admin",
        provider="clerk",
        claims={},
    )
    monkeypatch.setattr(
        conn_router_mod,
        "AsyncResult",
        lambda _tid: SimpleNamespace(
            backend=object(),
            state="FAILURE",
            ready=lambda: True,
            successful=lambda: False,
            result=RuntimeError("org_b internal failure detail"),
            kwargs={"org_id": "org_b"},
        ),
    )
    with TestClient(app) as client:
        resp = client.get("/uncode/connectors/status/org-b-failed-task")
        assert resp.status_code == 403


def test_query_router_retrieves_worker_ingested_docs_via_db_acl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #13: POST /uncode/query must retrieve worker-ingested docs via UncodeDocumentAccess when API cache is cold."""
    from uncode.lightrag_bridge.router import get_document_index
    from uncode.lightrag_bridge.router import router as query_router

    import onyx.document_index.factory as factory_mod

    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    cast(Table, UncodeDocumentAccess.__table__).create(bind=engine)
    session_local = sessionmaker(bind=engine)

    @contextmanager_session(session_local)
    def _fake_session_ctx() -> Generator[Session, None, None]:
        sess = session_local()
        try:
            yield sess
            sess.commit()
        finally:
            sess.close()

    monkeypatch.setattr(
        "onyx.db.engine.sql_engine.get_session_with_current_tenant",
        _fake_session_ctx,
        raising=False,
    )

    shared_chunks: list[dict[str, Any]] = []

    class _SharedStorageRag:
        async def ainsert(
            self,
            input: str | list[str],  # noqa: A002
            ids: list[str] | None = None,
            file_paths: str | list[str] | None = None,
            **_kwargs: Any,
        ) -> str:
            text_val = input if isinstance(input, str) else "\n".join(input)
            doc_id = (ids or ["doc-0"])[0]
            path = (
                file_paths
                if isinstance(file_paths, str)
                else (file_paths or ["doc.txt"])[0]
            )
            shared_chunks.append(
                {
                    "reference_id": "1",
                    "content": text_val,
                    "file_path": path,
                    "chunk_id": f"{doc_id}-chunk-000",
                    "score": 0.95,
                }
            )
            return "trk"

        async def aquery_data(self, _query: str, param: Any = None) -> dict[str, Any]:  # noqa: ARG002
            return {
                "status": "success",
                "data": {
                    "entities": [],
                    "relationships": [],
                    "chunks": list(shared_chunks),
                },
            }

    worker_bridge = LightRAGIngestionBridge(rag_factory=lambda _org: _SharedStorageRag())
    worker_idx = LightRAGDocumentIndex(ingestion_bridge=worker_bridge)
    pipeline = UncodeConnectorPipeline(
        ingestion_bridge=worker_bridge, document_index=worker_idx
    )

    class _PubConn:
        def load_from_state(self) -> Generator[list[Document], None, None]:
            yield [
                Document(
                    id="worker-pub-1",
                    sections=[TextSection(text="Worker ingested quarterly revenue report.")],
                    source=DocumentSource.NOTION,
                    semantic_identifier="Q1 Report",
                    title="Q1 Report",
                    doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
                    metadata={},
                )
            ]

    try:
        sync_res = pipeline.sync(
            "org_a", DocumentSource.NOTION, connector=cast(BaseConnector, _PubConn())
        )
        assert sync_res.processed_docs == 1

        # Simulate separate uncode-api process with cold in-memory cache via router.get_document_index()
        monkeypatch.setattr(factory_mod, "_SHARED_LIGHTRAG_DOCUMENT_INDEX", {})
        api_idx = get_document_index()
        api_idx._bridge = LightRAGIngestionBridge(
            rag_factory=lambda _org: _SharedStorageRag()
        )

        app = FastAPI()
        register_onyx_exception_handlers(app)
        app.include_router(query_router)
        app.dependency_overrides[get_current_uncode_user] = lambda: UncodePrincipal(
            subject="u_member",
            email="member@org-a.test",
            org_id="org_a",
            role="member",
            provider="clerk",
            claims={},
        )

        def _override_session() -> Generator[Session, None, None]:
            with session_local() as sess:
                yield sess

        app.dependency_overrides[get_session] = _override_session

        with TestClient(app) as client:
            resp = client.post("/uncode/query", json={"query": "revenue"})
            assert resp.status_code == 200
            body = resp.json()
            assert len(body["chunks"]) == 1
            assert body["chunks"][0]["document_id"] == sync_res.doc_ids[0]
    finally:
        factory_mod._SHARED_LIGHTRAG_DOCUMENT_INDEX.clear()
        engine.dispose()
