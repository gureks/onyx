"""Black-box unit and acceptance tests for LightRAGIngestionBridge (P1-W1-03)."""

import asyncio
import hashlib
import inspect
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from uncode.lightrag_bridge import (
    IngestionResult,
    LightRAGIngestionBridge,
    compute_sha256_doc_id,
)

from onyx.error_handling.exceptions import OnyxError


class _FakeLightRAG:
    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        self.ainsert_calls: list[dict[str, Any]] = []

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
        return f"track-{self.workspace}-{len(self.ainsert_calls)}"


class _FakeRAGAnything:
    def __init__(self, lightrag: Any = None, **_kwargs: Any) -> None:
        self.lightrag = lightrag
        self.process_calls: list[dict[str, Any]] = []

    async def process_document_complete(
        self,
        file_path: str,
        doc_id: str | None = None,
        file_name: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.process_calls.append(
            {
                "file_path": file_path,
                "doc_id": doc_id,
                "file_name": file_name,
            }
        )
        return {"status": "ok", "doc_id": doc_id}


def _make_bridge() -> tuple[
    LightRAGIngestionBridge,
    dict[str, _FakeLightRAG],
    list[_FakeRAGAnything],
]:
    rags_by_org: dict[str, _FakeLightRAG] = {}
    rag_anythings: list[_FakeRAGAnything] = []

    def _rag_factory(org_id: str) -> _FakeLightRAG:
        if org_id not in rags_by_org:
            rags_by_org[org_id] = _FakeLightRAG(workspace=org_id)
        return rags_by_org[org_id]

    def _rag_anything_factory(rag: Any, **_kwargs: Any) -> _FakeRAGAnything:
        instance = _FakeRAGAnything(lightrag=rag)
        rag_anythings.append(instance)
        return instance

    bridge = LightRAGIngestionBridge(
        rag_factory=_rag_factory,
        rag_anything_factory=_rag_anything_factory,
    )
    return bridge, rags_by_org, rag_anythings


def test_compute_sha256_doc_id_format_and_cross_org_isolation() -> None:
    content = b"Quarterly financial guidance for Q4."
    expected_sha = hashlib.sha256(content).hexdigest()
    expected_doc_a = (
        f"sha256-{hashlib.sha256(f'org_alpha:{expected_sha}'.encode()).hexdigest()}"
    )
    expected_doc_b = (
        f"sha256-{hashlib.sha256(f'org_beta:{expected_sha}'.encode()).hexdigest()}"
    )

    doc_a, sha_a = compute_sha256_doc_id("org_alpha", content)
    doc_a_str, sha_a_str = compute_sha256_doc_id("org_alpha", content.decode("utf-8"))
    doc_b, sha_b = compute_sha256_doc_id("org_beta", content)

    assert sha_a == expected_sha
    assert sha_a_str == expected_sha
    assert sha_b == expected_sha
    assert doc_a == expected_doc_a
    assert doc_a_str == expected_doc_a
    assert doc_b == expected_doc_b
    assert doc_a.startswith("sha256-")
    assert doc_a != doc_b


@pytest.mark.asyncio
async def test_ingest_file_plain_text_in_process_and_deduplicates_per_org(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure zero outbound HTTP calls during in-process ingestion
    import httpx
    import requests

    monkeypatch.setattr(
        httpx,
        "post",
        MagicMock(side_effect=AssertionError("Unexpected httpx.post")),
    )
    monkeypatch.setattr(
        requests,
        "post",
        MagicMock(side_effect=AssertionError("Unexpected requests.post")),
    )

    sample = tmp_path / "policy.md"
    sample.write_text(
        "# Security Policy\nRotate API keys every 90 days.", encoding="utf-8"
    )

    bridge, rags_by_org, rag_anythings = _make_bridge()

    res1 = await bridge.ingest_file(org_id="org_alpha", file_path=sample)
    assert isinstance(res1, IngestionResult)
    assert res1.org_id == "org_alpha"
    assert res1.deduplicated is False
    assert res1.multimodal is False
    assert res1.doc_id.startswith("sha256-")
    assert len(res1.content_sha256) == 64
    assert len(rags_by_org["org_alpha"].ainsert_calls) == 1
    assert rags_by_org["org_alpha"].ainsert_calls[0]["ids"] == [res1.doc_id]
    assert rag_anythings == []

    # Re-ingesting identical content in the same org must deduplicate without calling ainsert
    res2 = await bridge.ingest_file(org_id="org_alpha", file_path=sample)
    assert res2.deduplicated is True
    assert res2.doc_id == res1.doc_id
    assert res2.content_sha256 == res1.content_sha256
    assert len(rags_by_org["org_alpha"].ainsert_calls) == 1

    # Ingesting identical content in a different org must NOT deduplicate across orgs
    res_other = await bridge.ingest_file(org_id="org_beta", file_path=sample)
    assert res_other.deduplicated is False
    assert res_other.org_id == "org_beta"
    assert res_other.content_sha256 == res1.content_sha256
    assert res_other.doc_id != res1.doc_id
    assert len(rags_by_org["org_beta"].ainsert_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suffix",
    [".pdf", ".png", ".jpg", ".jpeg", ".webp", ".docx", ".pptx", ".xlsx"],
)
async def test_ingest_file_routes_multimodal_extensions_to_rag_anything(
    tmp_path: Path,
    suffix: str,
) -> None:
    artifact = tmp_path / f"report{suffix}"
    artifact.write_bytes(b"%PDF-1.4 fake binary payload " + suffix.encode("utf-8"))

    bridge, rags_by_org, rag_anythings = _make_bridge()

    res = await bridge.ingest_file(org_id="org_mm", file_path=artifact)
    assert res.multimodal is True
    assert res.deduplicated is False
    assert res.org_id == "org_mm"
    assert len(rag_anythings) == 1
    assert len(rag_anythings[0].process_calls) == 1
    call = rag_anythings[0].process_calls[0]
    assert Path(call["file_path"]) == artifact
    assert call["doc_id"] == res.doc_id
    assert call["file_name"] == artifact.name
    # rag.ainsert should not be called directly when RAGAnything handles it
    assert "org_mm" not in rags_by_org or len(rags_by_org["org_mm"].ainsert_calls) == 0

    # Duplicate multimodal ingest in same org deduplicates without re-parsing
    res_dup = await bridge.ingest_file(org_id="org_mm", file_path=artifact)
    assert res_dup.deduplicated is True
    assert len(rag_anythings) == 1


@pytest.mark.asyncio
async def test_ingest_file_multimodal_falls_back_to_ainsert_when_parser_missing(
    tmp_path: Path,
) -> None:
    pdf_file = tmp_path / "fallback.pdf"
    pdf_file.write_text("Fallback readable content inside mock pdf", encoding="utf-8")

    rags_by_org: dict[str, _FakeLightRAG] = {}

    def _rag_factory(org_id: str) -> _FakeLightRAG:
        rags_by_org.setdefault(org_id, _FakeLightRAG(workspace=org_id))
        return rags_by_org[org_id]

    def _missing_rag_anything(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError("optional multimodal parser not installed")

    bridge = LightRAGIngestionBridge(
        rag_factory=_rag_factory,
        rag_anything_factory=_missing_rag_anything,
    )

    res = await bridge.ingest_file(org_id="org_fb", file_path=pdf_file)
    assert res.deduplicated is False
    assert res.doc_id.startswith("sha256-")
    assert len(rags_by_org["org_fb"].ainsert_calls) == 1


@pytest.mark.asyncio
async def test_ingest_text_deduplication_and_org_isolation() -> None:
    bridge, rags_by_org, _ = _make_bridge()

    sig = inspect.signature(bridge.ingest_text)
    text_param = "text" if "text" in sig.parameters else "content"

    kwargs_1: dict[str, Any] = {
        "org_id": "org_t1",
        text_param: "KnowledgeOS unifies graph and vector retrieval.",
    }
    res1 = await bridge.ingest_text(**kwargs_1)
    assert res1.org_id == "org_t1"
    assert res1.deduplicated is False
    assert res1.multimodal is False
    assert len(rags_by_org["org_t1"].ainsert_calls) == 1

    kwargs_2: dict[str, Any] = {
        "org_id": "org_t1",
        text_param: "KnowledgeOS unifies graph and vector retrieval.",
    }
    res2 = await bridge.ingest_text(**kwargs_2)
    assert res2.deduplicated is True
    assert res2.doc_id == res1.doc_id
    assert len(rags_by_org["org_t1"].ainsert_calls) == 1

    kwargs_3: dict[str, Any] = {
        "org_id": "org_t2",
        text_param: "KnowledgeOS unifies graph and vector retrieval.",
    }
    res3 = await bridge.ingest_text(**kwargs_3)
    assert res3.deduplicated is False
    assert res3.doc_id != res1.doc_id
    assert len(rags_by_org["org_t2"].ainsert_calls) == 1


def test_ingest_document_sync_wrapper_executes_cleanly(tmp_path: Path) -> None:
    doc = tmp_path / "notes.txt"
    doc.write_text("Synchronous celery worker ingestion test.", encoding="utf-8")

    bridge, rags_by_org, _ = _make_bridge()
    sig = inspect.signature(bridge.ingest_document_sync)
    kwargs: dict[str, Any] = {"org_id": "org_sync"}
    if "file_path" in sig.parameters:
        kwargs["file_path"] = doc
    elif "path" in sig.parameters:
        kwargs["path"] = doc
    else:
        kwargs["text"] = "Synchronous celery worker ingestion test."

    res = bridge.ingest_document_sync(**kwargs)
    assert isinstance(res, IngestionResult)
    assert res.org_id == "org_sync"
    assert res.deduplicated is False
    assert len(rags_by_org["org_sync"].ainsert_calls) == 1


@pytest.mark.asyncio
async def test_ingest_file_rejects_invalid_org_id_and_missing_file(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "doc.txt"
    sample.write_text("hello", encoding="utf-8")

    bridge, _, _ = _make_bridge()

    with pytest.raises((ValueError, OnyxError)):
        await bridge.ingest_file(org_id="bad;org", file_path=sample)

    with pytest.raises((FileNotFoundError, OnyxError)):
        await bridge.ingest_file(
            org_id="org_ok",
            file_path=tmp_path / "does_not_exist.txt",
        )


@pytest.mark.asyncio
async def test_ingest_file_passes_doc_id_and_metadata_without_cross_org_leak(
    tmp_path: Path,
) -> None:
    f = tmp_path / "shared.txt"
    f.write_text("Shared text payload", encoding="utf-8")

    mock_rag_a = MagicMock(spec=_FakeLightRAG)
    mock_rag_a.ainsert = AsyncMock(return_value="track-a")
    mock_rag_b = MagicMock(spec=_FakeLightRAG)
    mock_rag_b.ainsert = AsyncMock(return_value="track-b")

    def _factory(org_id: str) -> Any:
        return mock_rag_a if org_id == "org_a" else mock_rag_b

    bridge = LightRAGIngestionBridge(rag_factory=_factory)
    r_a = await bridge.ingest_file(
        org_id="org_a",
        file_path=f,
        metadata={"source": "file_upload"},
    )
    r_b = await bridge.ingest_file(
        org_id="org_b",
        file_path=f,
        metadata={"source": "file_upload"},
    )

    assert r_a.doc_id != r_b.doc_id
    mock_rag_a.ainsert.assert_awaited_once()
    mock_rag_b.ainsert.assert_awaited_once()


def test_resolve_storage_backends_uses_pg_table_graph_storage() -> None:
    pg_bridge = LightRAGIngestionBridge(storage_mode="postgres")
    assert pg_bridge._resolve_storage_backends() == {
        "kv_storage": "PGKVStorage",
        "vector_storage": "PGVectorStorage",
        "doc_status_storage": "PGDocStatusStorage",
        "graph_storage": "PGTableGraphStorage",
    }

    local_bridge = LightRAGIngestionBridge(storage_mode="local")
    assert local_bridge._resolve_storage_backends() == {
        "kv_storage": "JsonKVStorage",
        "vector_storage": "NanoVectorDBStorage",
        "doc_status_storage": "JsonDocStatusStorage",
        "graph_storage": "NetworkXStorage",
    }


def test_cross_event_loop_isolation_and_persistent_sync_loop() -> None:
    created_on_loops: list[tuple[str, int]] = []
    inserted_on_loops: list[int] = []

    class _LoopRecordingRAG:
        def __init__(self, workspace: str) -> None:
            self.workspace = workspace
            self.loop_id = id(asyncio.get_running_loop())
            created_on_loops.append((workspace, self.loop_id))

        async def ainsert(self, **_kwargs: Any) -> str:
            running_id = id(asyncio.get_running_loop())
            inserted_on_loops.append(running_id)
            assert running_id == self.loop_id
            return f"track-{self.workspace}"

    bridge = LightRAGIngestionBridge(rag_factory=lambda org: _LoopRecordingRAG(org))

    # Two consecutive sync calls share the same persistent background daemon loop
    res_sync_1 = bridge.ingest_document_sync(
        org_id="org_loop", text="First sync document."
    )
    res_sync_2 = bridge.ingest_document_sync(
        org_id="org_loop", text="Second sync document."
    )
    assert res_sync_1.deduplicated is False
    assert res_sync_2.deduplicated is False
    assert len(created_on_loops) == 1
    assert len(inserted_on_loops) == 2
    assert inserted_on_loops[0] == inserted_on_loops[1] == created_on_loops[0][1]

    # Separate asyncio.run() event loop gets its own loop-bound RAG instance
    async def _run_on_ephemeral_loop() -> int:
        await bridge.ingest_text(org_id="org_loop", text="Async loop document.")
        return id(asyncio.get_running_loop())

    ephemeral_loop_id = asyncio.run(_run_on_ephemeral_loop())
    assert len(created_on_loops) == 2
    assert created_on_loops[1][1] == ephemeral_loop_id
    assert created_on_loops[1][1] != created_on_loops[0][1]


def test_resolve_default_llm_and_embedding_honors_gemini_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uncode.lightrag_bridge.ingestion import _resolve_default_llm_and_embedding

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("EMBEDDING_SEND_DIM", "true")

    _llm_fn, llm_name, embed_fn = _resolve_default_llm_and_embedding()
    assert llm_name
    assert embed_fn.embedding_dim == 768
    assert embed_fn.model_name == "gemini-embedding-001"
    assert embed_fn.send_dimensions is True
    assert embed_fn.supports_asymmetric is True
    assert embed_fn.max_token_size == 2048

    sig = inspect.signature(embed_fn.func)
    param_names = list(sig.parameters.keys())
    assert param_names[0] == "texts"
    assert "embedding_dim" in sig.parameters
    assert "max_token_size" in sig.parameters
    assert "context" in sig.parameters
    assert sig.parameters["model"].default == "gemini-embedding-001"

    monkeypatch.setenv("EMBEDDING_SEND_DIM", "false")
    _, _, embed_disabled = _resolve_default_llm_and_embedding()
    assert embed_disabled.send_dimensions is False


@pytest.mark.asyncio
async def test_failed_doc_status_after_ainsert_raises_and_does_not_poison_dedup(
    tmp_path: Path,
) -> None:
    class _DocStatusStore:
        def __init__(self) -> None:
            self.records: dict[str, dict[str, Any]] = {}

        async def get_by_id(self, doc_id: str) -> dict[str, Any] | None:
            return self.records.get(doc_id)

    class _FailingStatusLightRAG:
        def __init__(self, status: str) -> None:
            self.doc_status = _DocStatusStore()
            self.status_to_set = status
            self.ainsert_calls = 0

        async def ainsert(
            self,
            input: str | list[str],  # noqa: A002
            ids: list[str] | None = None,
            **_kwargs: Any,
        ) -> str:
            _ = input
            self.ainsert_calls += 1
            for doc_id in ids or []:
                self.doc_status.records[doc_id] = {
                    "status": self.status_to_set,
                    "error_msg": "Embedding dimension mismatch",
                }
            return "track-halted"

    # 1) Plain text ingestion where LightRAG halts silently with status="failed"
    dedup_store: dict[tuple[str, str], str] = {}
    failing_rag = _FailingStatusLightRAG(status="failed")
    bridge = LightRAGIngestionBridge(
        rag_factory=lambda _org: failing_rag,
        dedup_store=dedup_store,
    )

    with pytest.raises(OnyxError) as exc_info:
        await bridge.ingest_text(org_id="org_fail", text="Halted pipeline text.")
    assert "LightRAG ingestion halted" in str(exc_info.value)
    assert "Embedding dimension mismatch" in str(exc_info.value)
    assert dedup_store == {}

    # Retry must not deduplicate because _dedup_store was not poisoned
    with pytest.raises(OnyxError):
        await bridge.ingest_text(org_id="org_fail", text="Halted pipeline text.")
    assert failing_rag.ainsert_calls == 2

    # 2) Plain file ingestion where LightRAG halts with status="pending"
    sample = tmp_path / "halted.txt"
    sample.write_text("Halted file content.", encoding="utf-8")
    pending_rag = _FailingStatusLightRAG(status="pending")
    pending_dedup: dict[tuple[str, str], str] = {}
    pending_bridge = LightRAGIngestionBridge(
        rag_factory=lambda _org: pending_rag,
        dedup_store=pending_dedup,
    )
    with pytest.raises(OnyxError) as file_exc:
        await pending_bridge.ingest_file(org_id="org_fail", file_path=sample)
    assert "status=pending" in str(file_exc.value)
    assert pending_dedup == {}

    # 3) Multimodal ingestion where process_document_complete leaves status="failed"
    pdf_file = tmp_path / "halted.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 payload")
    mm_rag = _FailingStatusLightRAG(status="failed")

    class _HaltingRAGAnything:
        async def process_document_complete(
            self,
            file_path: str,
            doc_id: str | None = None,
            file_name: str | None = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            _ = (file_path, file_name)
            if doc_id:
                mm_rag.doc_status.records[doc_id] = {
                    "status": "failed",
                    "error_msg": "Storage flush failed",
                }
            return {"status": "ok"}

    mm_dedup: dict[tuple[str, str], str] = {}
    mm_bridge = LightRAGIngestionBridge(
        rag_factory=lambda _org: mm_rag,
        rag_anything_factory=lambda _rag: _HaltingRAGAnything(),
        dedup_store=mm_dedup,
    )
    with pytest.raises(OnyxError) as mm_exc:
        await mm_bridge.ingest_file(org_id="org_fail", file_path=pdf_file)
    assert "Storage flush failed" in str(mm_exc.value)
    assert mm_dedup == {}


@pytest.mark.asyncio
async def test_gradual_retry_recovers_from_transient_503_and_stops_on_non_transient(
    tmp_path: Path,
) -> None:
    attempts = 0

    class _TransientThenOkDocStatus:
        def __init__(self) -> None:
            self.records: dict[str, dict[str, Any]] = {}
            self.deleted: list[str] = []

        async def get_by_id(self, doc_id: str) -> dict[str, Any] | None:
            return self.records.get(doc_id)

        async def delete(self, doc_ids: list[str]) -> None:
            self.deleted.extend(doc_ids)
            for doc_id in doc_ids:
                self.records.pop(doc_id, None)

    class _TransientRAG:
        def __init__(self) -> None:
            self.doc_status = _TransientThenOkDocStatus()

        async def ainsert(
            self,
            *,
            input: str,
            ids: list[str],
            file_paths: list[str],
        ) -> str:
            nonlocal attempts
            _ = (input, file_paths)
            attempts += 1
            if attempts < 3:
                self.doc_status.records[ids[0]] = {
                    "status": "failed",
                    "error_msg": "ServerError: 503 UNAVAILABLE",
                }
                return "track-retry"
            self.doc_status.records[ids[0]] = {"status": "processed"}
            return "track-ok"

    rag = _TransientRAG()
    bridge = LightRAGIngestionBridge(
        working_dir=tmp_path,
        rag_factory=lambda _org: rag,
        max_retries=3,
        retry_base_delay_seconds=0.0,
    )
    result = await bridge.ingest_text(
        org_id="org_retry",
        text="Transient 503 should recover cleanly on retry.",
        source_doc_id="doc-503",
    )
    assert attempts == 3
    assert result.track_id == "track-ok"
    assert len(rag.doc_status.deleted) == 2

    class _PermanentFailRAG:
        def __init__(self) -> None:
            self.calls = 0
            self.doc_status = _TransientThenOkDocStatus()

        async def ainsert(
            self,
            *,
            input: str,
            ids: list[str],
            file_paths: list[str],
        ) -> str:
            _ = (input, file_paths)
            self.calls += 1
            self.doc_status.records[ids[0]] = {
                "status": "failed",
                "error_msg": "Invalid schema constraint",
            }
            return "track-perm-fail"

    perm_rag = _PermanentFailRAG()
    perm_bridge = LightRAGIngestionBridge(
        working_dir=tmp_path,
        rag_factory=lambda _org: perm_rag,
        max_retries=3,
        retry_base_delay_seconds=0.0,
    )
    with pytest.raises(OnyxError):
        await perm_bridge.ingest_text(
            org_id="org_perm",
            text="Permanent error must not retry.",
            source_doc_id="doc-perm",
        )
    assert perm_rag.calls == 1
