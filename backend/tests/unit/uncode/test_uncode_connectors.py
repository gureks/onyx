"""Black-box unit and acceptance tests for Top-5 MIT connectors pipeline (P1-W3-01)."""

import ast
import importlib
import inspect
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from uncode.auth import UncodePrincipal, get_current_uncode_user
from uncode.connectors import (
    SUPPORTED_UNCODE_SOURCES,
    UncodeConnectorPipeline,
    ingest_connector_batch_task,
)
from uncode.connectors.router import router as connectors_router
from uncode.lightrag_bridge import LightRAGIngestionBridge
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex

from onyx.configs.constants import DocumentSource
from onyx.connectors.models import Document, TextSection
from onyx.document_index.interfaces import TenantState
from onyx.error_handling.exceptions import OnyxError, register_onyx_exception_handlers
from onyx.server.auth_check import check_router_auth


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
        self.ainsert_calls.append(
            {
                "input": input,
                "ids": ids,
                "file_paths": file_paths,
            }
        )
        texts = [input] if isinstance(input, str) else list(input)
        doc_ids = ids or [f"doc-{len(self.ainsert_calls)}"]
        for idx, text in enumerate(texts):
            doc_id = doc_ids[idx] if idx < len(doc_ids) else doc_ids[0]
            self.chunks.append(
                {
                    "content": text,
                    "file_path": str(file_paths or ""),
                    "chunk_id": f"{doc_id}__0",
                    "reference_id": doc_id,
                    "doc_id": doc_id,
                    "score": 0.9,
                }
            )
        return f"track-{self.workspace}-{len(self.ainsert_calls)}"

    async def aquery_data(self, _query: str, _param: Any = None) -> dict[str, Any]:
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


class _StubLoadConnector:
    def __init__(self, docs: list[Document]) -> None:
        self._docs = docs

    def load_from_state(self) -> Iterator[list[Document]]:
        yield self._docs


def _make_source_doc(source: DocumentSource, idx: int = 1) -> Document:
    return Document(
        id=f"{source.value}-doc-{idx}",
        sections=[
            TextSection(
                text=f"Payload from {source.value} document #{idx}.",
                link=f"https://source.example/{source.value}/{idx}",
            )
        ],
        source=source,
        semantic_identifier=f"{source.value} doc {idx}",
        title=f"{source.value.title()} Doc {idx}",
        doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        metadata={"source_name": source.value},
    )


def _make_pipeline() -> tuple[UncodeConnectorPipeline, dict[str, _FakeLightRAGRuntime]]:
    rags: dict[str, _FakeLightRAGRuntime] = {}

    def _rag_factory(org_id: str) -> _FakeLightRAGRuntime:
        if org_id not in rags:
            rags[org_id] = _FakeLightRAGRuntime(workspace=org_id)
        return rags[org_id]

    bridge = LightRAGIngestionBridge(rag_factory=_rag_factory)

    sig = inspect.signature(UncodeConnectorPipeline.__init__)
    kwargs: dict[str, Any] = {}
    if "ingestion_bridge" in sig.parameters:
        kwargs["ingestion_bridge"] = bridge
    elif "bridge" in sig.parameters:
        kwargs["bridge"] = bridge
    if "document_index" in sig.parameters:
        kwargs["document_index"] = LightRAGDocumentIndex(
            tenant_state=TenantState(tenant_id="org_alpha", multitenant=False),
            rag_factory=_rag_factory,
        )
    elif "document_index_factory" in sig.parameters:
        kwargs["document_index_factory"] = lambda org_id: LightRAGDocumentIndex(
            tenant_state=TenantState(tenant_id=org_id, multitenant=False),
            rag_factory=_rag_factory,
        )

    pipeline = UncodeConnectorPipeline(**kwargs)
    return pipeline, rags


def _run_pipeline_sync(
    pipeline: UncodeConnectorPipeline,
    *,
    org_id: str,
    source: DocumentSource,
    connector: Any,
) -> Any:
    for method_name in ("run_connector_sync", "sync_connector", "run", "ingest_source"):
        method = getattr(pipeline, method_name, None)
        if method is None:
            continue
        sig = inspect.signature(method)
        kwargs: dict[str, Any] = {"org_id": org_id}
        if "source" in sig.parameters:
            kwargs["source"] = source
        if "connector" in sig.parameters:
            kwargs["connector"] = connector
        result = method(**kwargs)
        if inspect.isawaitable(result):
            import asyncio

            return asyncio.run(result)
        return result
    raise AssertionError("UncodeConnectorPipeline missing sync execution method")


def test_supported_uncode_sources_exact_top_5_and_rejects_unsupported() -> None:
    expected = frozenset(
        {
            DocumentSource.GOOGLE_DRIVE,
            DocumentSource.SLACK,
            DocumentSource.NOTION,
            DocumentSource.CONFLUENCE,
            DocumentSource.FILE,
        }
    )
    assert SUPPORTED_UNCODE_SOURCES == expected

    pipeline, _ = _make_pipeline()
    for unsupported in (DocumentSource.WEB, DocumentSource.JIRA):
        with pytest.raises((OnyxError, ValueError)):
            _run_pipeline_sync(
                pipeline,
                org_id="org_alpha",
                source=unsupported,
                connector=_StubLoadConnector([]),
            )


@pytest.mark.parametrize(
    "source",
    [
        DocumentSource.GOOGLE_DRIVE,
        DocumentSource.SLACK,
        DocumentSource.NOTION,
        DocumentSource.CONFLUENCE,
        DocumentSource.FILE,
    ],
)
def test_pipeline_ingests_deduplicates_and_isolates_all_5_sources(
    source: DocumentSource,
) -> None:
    pipeline, rags = _make_pipeline()
    doc = _make_source_doc(source)

    # 1) First sync in org_alpha ingests document into org_alpha workspace
    res1 = _run_pipeline_sync(
        pipeline,
        org_id="org_alpha",
        source=source,
        connector=_StubLoadConnector([doc]),
    )
    assert res1 is not None
    alpha_inserts_after_first = len(rags["org_alpha"].ainsert_calls)
    assert alpha_inserts_after_first >= 1

    # 2) Second identical sync in org_alpha must deduplicate (no extra ainsert)
    res2 = _run_pipeline_sync(
        pipeline,
        org_id="org_alpha",
        source=source,
        connector=_StubLoadConnector([doc]),
    )
    assert res2 is not None
    assert len(rags["org_alpha"].ainsert_calls) == alpha_inserts_after_first

    # 3) Identical document synced in org_beta must NOT deduplicate across orgs
    _run_pipeline_sync(
        pipeline,
        org_id="org_beta",
        source=source,
        connector=_StubLoadConnector([doc]),
    )
    assert len(rags["org_beta"].ainsert_calls) >= 1
    alpha_doc_ids = {
        c["ids"][0] for c in rags["org_alpha"].ainsert_calls if c.get("ids")
    }
    beta_doc_ids = {c["ids"][0] for c in rags["org_beta"].ainsert_calls if c.get("ids")}
    if alpha_doc_ids and beta_doc_ids:
        assert alpha_doc_ids.isdisjoint(beta_doc_ids)


def test_celery_task_registered_and_executes_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ingest_connector_batch_task.name == "uncode.connectors.ingest_batch"
    pipeline, rags = _make_pipeline()

    import uncode.connectors.tasks as tasks_mod

    for attr in (
        "get_connector_pipeline",
        "_build_pipeline",
        "UncodeConnectorPipeline",
    ):
        if hasattr(tasks_mod, attr):
            monkeypatch.setattr(tasks_mod, attr, lambda *_a, **_kw: pipeline)

    monkeypatch.setattr(
        "onyx.connectors.factory.identify_connector_class",
        lambda *_a, **_kw: (
            lambda **_ckw: _StubLoadConnector([_make_source_doc(DocumentSource.NOTION)])
        ),
    )
    if hasattr(tasks_mod, "identify_connector_class"):
        monkeypatch.setattr(
            tasks_mod,
            "identify_connector_class",
            lambda *_a, **_kw: (
                lambda **_ckw: _StubLoadConnector(
                    [_make_source_doc(DocumentSource.NOTION)]
                )
            ),
        )

    result = ingest_connector_batch_task.apply(
        kwargs={
            "org_id": "org_task",
            "source": DocumentSource.NOTION.value,
            "connector_specific_config": {},
        }
    ).get()
    assert isinstance(result, dict)
    assert len(rags["org_task"].ainsert_calls) >= 1


def test_connectors_router_auth_sync_enqueue_and_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onyx.db.engine.sql_engine import get_session

    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(connectors_router)
    check_router_auth(app)
    app.dependency_overrides[get_session] = lambda: MagicMock()

    # Unauthenticated calls must return 401
    with TestClient(app) as unauth:
        assert unauth.get("/uncode/connectors").status_code == 401
        assert (
            unauth.post(
                "/uncode/connectors/sync",
                json={"source": "notion", "connector_specific_config": {}},
            ).status_code
            == 401
        )
        assert unauth.get("/uncode/connectors/status/task-123").status_code == 401

    principal = UncodePrincipal(
        subject="u_curator",
        email="curator@acme.com",
        org_id="org_acme",
        role="curator",
        provider="clerk",
        claims={},
    )
    app.dependency_overrides[get_current_uncode_user] = lambda: principal

    async_calls: list[dict[str, Any]] = []

    class _FakeAsyncResult:
        id = "celery-task-999"
        state = "PENDING"
        status = "PENDING"

        def ready(self) -> bool:
            return False

    def _fake_apply_async(*args: Any, **kwargs: Any) -> _FakeAsyncResult:
        async_calls.append({"args": args, "kwargs": kwargs})
        return _FakeAsyncResult()

    conn_router_mod: Any = importlib.import_module("uncode.connectors.router")

    monkeypatch.setattr(
        conn_router_mod,
        "ingest_connector_batch_task",
        SimpleNamespace(apply_async=_fake_apply_async),
    )
    monkeypatch.setattr(ingest_connector_batch_task, "apply_async", _fake_apply_async)

    monkeypatch.setattr(
        conn_router_mod, "AsyncResult", lambda *_a, **_kw: _FakeAsyncResult()
    )

    with TestClient(app) as client:
        list_resp = client.get("/uncode/connectors")
        assert list_resp.status_code == 200
        body = list_resp.json()
        sources_blob = str(body).lower()
        for src in ("google_drive", "slack", "notion", "confluence", "file"):
            assert src in sources_blob

        # Unsupported source rejected
        bad_sync = client.post(
            "/uncode/connectors/sync",
            json={"source": "web", "connector_specific_config": {}},
        )
        assert bad_sync.status_code in (400, 422)

        # Valid source enqueues task with explicit expires=
        ok_sync = client.post(
            "/uncode/connectors/sync",
            json={"source": "notion", "connector_specific_config": {}},
        )
        assert ok_sync.status_code in (200, 202)
        assert len(async_calls) == 1
        assert async_calls[0]["kwargs"].get("expires") is not None

        status_resp = client.get("/uncode/connectors/status/celery-task-999")
        assert status_resp.status_code == 200


def test_connectors_celery_expires_and_primary_autodiscover() -> None:
    backend_root = Path(__file__).resolve().parents[3]
    connectors_dir = backend_root / "uncode" / "connectors"
    for py_file in connectors_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "delay", f"Forbidden .delay() in {py_file}"
                if node.func.attr == "apply_async":
                    expires_kw = [kw for kw in node.keywords if kw.arg == "expires"]
                    assert expires_kw, f"apply_async missing expires= in {py_file}"

    primary_src = (
        backend_root / "onyx" / "background" / "celery" / "apps" / "primary.py"
    ).read_text(encoding="utf-8")
    assert "uncode.connectors" in primary_src


def test_pipeline_uses_register_chunks_metadata_without_double_ainsert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onyx.connectors.models import ExternalAccess

    rags: dict[str, _FakeLightRAGRuntime] = {}
    bridge = LightRAGIngestionBridge(
        rag_factory=lambda org: rags.setdefault(org, _FakeLightRAGRuntime(org))
    )
    doc_index = LightRAGDocumentIndex(
        tenant_state=TenantState(tenant_id="org_alpha", multitenant=False),
        ingestion_bridge=bridge,
    )

    register_calls: list[tuple[list[Any], Any]] = []
    index_calls: list[Any] = []

    def _register_chunks_metadata(chunks: list[Any], metadata: Any) -> list[Any]:
        register_calls.append((list(chunks), metadata))
        return []

    monkeypatch.setattr(
        doc_index,
        "register_chunks_metadata",
        _register_chunks_metadata,
        raising=False,
    )
    monkeypatch.setattr(
        doc_index,
        "index",
        lambda *args, **kwargs: index_calls.append((args, kwargs)),
    )

    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("Hello file ingestion", encoding="utf-8")

    read_bytes_calls = 0
    orig_read_bytes = Path.read_bytes

    def _counting_read_bytes(self: Path) -> bytes:
        nonlocal read_bytes_calls
        if self == sample_file:
            read_bytes_calls += 1
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)

    pipeline = UncodeConnectorPipeline(
        ingestion_bridge=bridge,
        document_index=doc_index,
    )

    file_doc = Document(
        id="file-doc-1",
        sections=[],
        source=DocumentSource.FILE,
        semantic_identifier="",
        title=None,
        doc_updated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        metadata={"file_path": str(sample_file)},
        external_access=ExternalAccess(
            external_user_emails={"alice@alpha.test"},
            external_user_group_ids=set(),
            is_public=False,
        ),
    )

    res1 = pipeline.sync(
        "org_alpha",
        DocumentSource.FILE,
        connector=cast(Any, _StubLoadConnector([file_doc])),
    )
    assert res1.processed_docs == 1
    assert len(rags["org_alpha"].ainsert_calls) == 1
    assert len(index_calls) == 0
    assert len(register_calls) == 1
    assert read_bytes_calls == 1  # only inside bridge.ingest_file, never redundantly in pipeline

    # Second sync with updated ACL: deduplicated in LightRAG (no second ainsert),
    # yet register_chunks_metadata still runs to keep ACL metadata updated.
    updated_file_doc = file_doc.model_copy(
        update={
            "external_access": ExternalAccess(
                external_user_emails={"alice@alpha.test", "bob@alpha.test"},
                external_user_group_ids=set(),
                is_public=False,
            )
        }
    )
    res2 = pipeline.sync(
        "org_alpha",
        DocumentSource.FILE,
        connector=cast(Any, _StubLoadConnector([updated_file_doc])),
    )
    assert res2.deduplicated_docs == 1
    assert len(rags["org_alpha"].ainsert_calls) == 1
    assert len(index_calls) == 0
    assert len(register_calls) == 2
    assert "user_email:bob@alpha.test" in register_calls[1][0][0].access.to_acl()


def test_connectors_rbac_and_cross_org_status_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn_router_mod: Any = importlib.import_module("uncode.connectors.router")

    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(connectors_router)
    check_router_auth(app)

    current_principal = UncodePrincipal(
        subject="u_member",
        email="member@org-a.test",
        org_id="org_a",
        role="member",
        provider="clerk",
        claims={},
    )
    app.dependency_overrides[get_current_uncode_user] = lambda: current_principal

    redis_writes: list[tuple[str, str, int | None]] = []

    class _FakeRedis:
        def __init__(self) -> None:
            self.store: dict[str, bytes] = {}

        def set(self, key: str, value: str, ex: int | None = None) -> bool:
            redis_writes.append((key, value, ex))
            self.store[key] = value.encode("utf-8")
            return True

        def get(self, key: str) -> bytes | None:
            return self.store.get(key)

    fake_redis = _FakeRedis()
    conn_router_mod._TASK_ORG_CACHE.clear()
    monkeypatch.setattr(conn_router_mod, "get_raw_redis_client", lambda: fake_redis)
    monkeypatch.setattr(
        conn_router_mod,
        "ingest_connector_batch_task",
        SimpleNamespace(
            apply_async=lambda **_kw: SimpleNamespace(
                id="task-org-a-1", status="PENDING"
            )
        ),
    )
    monkeypatch.setattr(
        ingest_connector_batch_task,
        "apply_async",
        lambda **_kw: SimpleNamespace(id="task-org-a-1", status="PENDING"),
    )

    with TestClient(app) as client:
        # Member can list supported connectors (READ_DOCS), but cannot sync or inspect task status (MANAGE_CONNECTORS)
        assert client.get("/uncode/connectors").status_code == 200
        assert (
            client.post(
                "/uncode/connectors/sync",
                json={"source": "notion", "connector_specific_config": {}},
            ).status_code
            == 403
        )
        assert client.get("/uncode/connectors/status/task-org-a-1").status_code == 403

        # Curator in org_a enqueues task -> recorded in cache and Redis
        current_principal = UncodePrincipal(
            subject="u_curator",
            email="curator@org-a.test",
            org_id="org_a",
            role="curator",
            provider="clerk",
            claims={},
        )
        enqueue_resp = client.post(
            "/uncode/connectors/sync",
            json={"source": "notion", "connector_specific_config": {}},
        )
        assert enqueue_resp.status_code == 200
        assert (
            "uncode:connector_task_org:task-org-a-1",
            "org_a",
            86400,
        ) in redis_writes

        # Admin in org_b probing org_a's PENDING task (via recorded cache/Redis) must get 403
        current_principal = UncodePrincipal(
            subject="u_admin_b",
            email="admin@org-b.test",
            org_id="org_b",
            role="admin",
            provider="clerk",
            claims={},
        )
        monkeypatch.setattr(
            conn_router_mod,
            "AsyncResult",
            lambda _tid: SimpleNamespace(
                backend=object(),
                state="PENDING",
                ready=lambda: False,
            ),
        )
        assert client.get("/uncode/connectors/status/task-org-a-1").status_code == 403

        # Cross-org task via request.kwargs must also get 403
        monkeypatch.setattr(
            conn_router_mod,
            "AsyncResult",
            lambda _tid: SimpleNamespace(
                backend=object(),
                state="STARTED",
                ready=lambda: False,
                request=SimpleNamespace(kwargs={"org_id": "org_a"}),
            ),
        )
        assert client.get("/uncode/connectors/status/other-task").status_code == 403

        # Owned failed task returns sanitized error without raw traceback
        current_principal = UncodePrincipal(
            subject="u_admin_a",
            email="admin@org-a.test",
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
                result=(
                    "Traceback (most recent call last):\n"
                    '  File "/app/secret/path.py", line 42, in sync\n'
                    "RuntimeError: token expired"
                ),
                kwargs={"org_id": "org_a"},
            ),
        )
        owned_fail = client.get("/uncode/connectors/status/owned-fail")
        assert owned_fail.status_code == 200
        err = owned_fail.json()["error"]
        assert "Traceback" not in err
        assert "/app/secret/path.py" not in err
        assert "RuntimeError: token expired" in err

        # Unowned failed task (no org_id anywhere) must not leak raw error string
        monkeypatch.setattr(
            conn_router_mod,
            "AsyncResult",
            lambda _tid: SimpleNamespace(
                backend=object(),
                state="FAILURE",
                ready=lambda: True,
                successful=lambda: False,
                result=RuntimeError("sensitive cross-org detail"),
            ),
        )
        unowned_fail = client.get("/uncode/connectors/status/unowned-task")
        assert unowned_fail.status_code == 200
        assert "sensitive cross-org detail" not in (unowned_fail.json()["error"] or "")
