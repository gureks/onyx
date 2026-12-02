"""In-process document and text ingestion bridge for LightRAG & RAG-Anything."""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import hashlib
import inspect
import io
import os
import re
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Coroutine, MutableMapping, MutableSet
from pathlib import Path
from typing import Any, TypeVar, cast

from prometheus_client import Counter
from pydantic import BaseModel

from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.file_processing.extract_file_text import (
    extract_file_text_locally,
    is_text_file,
)
from onyx.utils.logger import setup_logger

try:
    from lightrag.llm.langfuse_utils import (  # ty: ignore[unresolved-import]
        observe_generation,
        update_generation,
    )
except ImportError:  # pragma: no cover - optional observability dependency
    _F = TypeVar("_F", bound=Callable[..., Any])

    def observe_generation(name: str) -> Callable[[_F], _F]:  # noqa: ARG001
        def _decorator(func: _F) -> _F:
            return func

        return _decorator

    def update_generation(**kwargs: Any) -> None:  # noqa: ARG001
        return None


logger = setup_logger()

_T = TypeVar("_T")

_ORG_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_DEFAULT_MAX_DEDUP_ENTRIES = 100_000

MULTIMODAL_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".docx",
        ".pptx",
        ".xlsx",
    }
)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

_ACTIVE_OR_DONE_DOC_STATUSES: frozenset[str] = frozenset(
    {
        "pending",
        "parsing",
        "analyzing",
        "processing",
        "preprocessed",
        "processed",
    }
)

UNCODE_INGESTION_DOCS_TOTAL = Counter(
    "uncode_ingestion_docs_total",
    "Total documents processed by LightRAGIngestionBridge",
    ["status", "multimodal"],
)


class IngestionResult(BaseModel):
    """Structured result returned by LightRAGIngestionBridge ingestion calls."""

    doc_id: str
    org_id: str
    content_sha256: str
    deduplicated: bool = False
    track_id: str | None = None
    multimodal: bool = False


def compute_sha256_doc_id(
    org_id: str,
    content: bytes | str,
    source_key: str | None = None,
) -> tuple[str, str]:
    """Compute a tenant-scoped deterministic SHA-256 document ID.

    Returns ``(doc_id, content_sha256)`` where:
    - ``content_sha256 = hashlib.sha256(normalized_bytes).hexdigest()``
    - ``doc_id = f"sha256-{hashlib.sha256(f'{org_id}:{content_sha256}'.encode()).hexdigest()}"``
    """
    _ = source_key
    if not isinstance(org_id, str) or not org_id.strip():
        raise OnyxError(OnyxErrorCode.INVALID_INPUT, "org_id must be a non-empty string")

    normalized_bytes = content.encode("utf-8") if isinstance(content, str) else content
    content_sha256 = hashlib.sha256(normalized_bytes).hexdigest()
    scoped_digest = hashlib.sha256(f"{org_id}:{content_sha256}".encode()).hexdigest()
    return f"sha256-{scoped_digest}", content_sha256


def _validate_org_id(org_id: str) -> str:
    if not isinstance(org_id, str) or not _ORG_ID_PATTERN.fullmatch(org_id):
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            "Invalid org_id: must match ^[a-zA-Z0-9_-]{1,64}$",
        )
    return org_id


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


_TRANSIENT_ERROR_MARKERS: tuple[str, ...] = (
    "503",
    "429",
    "unavailable",
    "resource_exhausted",
    "rate limit",
    "too many requests",
    "timeout",
    "timed out",
    "temporarily",
    "connection reset",
    "connection refused",
)


def _is_transient_ingestion_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _TRANSIENT_ERROR_MARKERS)


class _BackgroundEventLoopRunner:
    """Persistent daemon event loop for sync callers of async LightRAG APIs.

    Keeps loop-bound LightRAG primitives (``PriorityQueue``, ``pipeline_ingress``,
    ``asyncpg.Pool``) attached to one live event loop across repeated sync calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def get_loop(self) -> asyncio.AbstractEventLoop:
        loop = self._loop
        if loop is not None and loop.is_running() and not loop.is_closed():
            return loop
        with self._lock:
            loop = self._loop
            if loop is not None and loop.is_running() and not loop.is_closed():
                return loop

            ready = threading.Event()
            holder: list[asyncio.AbstractEventLoop] = []

            def _thread_main() -> None:
                bg_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(bg_loop)
                holder.append(bg_loop)
                ready.set()
                bg_loop.run_forever()

            thread = threading.Thread(
                target=_thread_main,
                name="uncode-lightrag-loop",
                daemon=True,
            )
            thread.start()
            ready.wait()
            self._loop = holder[0]
            self._thread = thread
            return self._loop

    def run(self, coro: Coroutine[Any, Any, _T]) -> _T:
        bg_loop = self.get_loop()
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is bg_loop:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                return cast(_T, executor.submit(asyncio.run, coro).result())

        return asyncio.run_coroutine_threadsafe(coro, bg_loop).result()


_BACKGROUND_LOOP_RUNNER = _BackgroundEventLoopRunner()


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute an async coroutine on the persistent background event loop."""
    return _BACKGROUND_LOOP_RUNNER.run(coro)


def _read_validated_file_bytes(path: Path) -> bytes:
    """Validate regular file existence and read bytes off the event loop."""
    if not path.exists():
        raise OnyxError(
            OnyxErrorCode.NOT_FOUND,
            f"File not found: {path}",
        )
    if not path.is_file():
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            f"Path is not a regular file: {path}",
        )
    return path.read_bytes()


def _is_parser_unavailable_error(exc: BaseException) -> bool:
    """Return True when RAG-Anything failed due to missing optional parser binaries."""
    if isinstance(
        exc,
        (
            ImportError,
            ModuleNotFoundError,
            FileNotFoundError,
            NotImplementedError,
        ),
    ):
        return True
    exc_type_name = type(exc).__name__.lower()
    if "mineru" in exc_type_name or "parser" in exc_type_name:
        return True
    if isinstance(exc, (RuntimeError, OSError)):
        message = str(exc).lower()
        markers = (
            "not properly installed",
            "mineru",
            "docling",
            "paddleocr",
            "libreoffice",
            "soffice",
            "parser",
            "no such file or directory",
        )
        return any(marker in message for marker in markers)
    return False


def _extract_fallback_text(
    *,
    path: Path,
    raw_bytes: bytes,
    ext: str,
    content_sha256: str,
) -> str:
    """Extract text in-process when native multimodal parsers (MinerU/Docling) are absent."""
    if ext in _IMAGE_EXTENSIONS:
        try:
            import pytesseract  # ty: ignore[unresolved-import]
            from PIL import Image

            with Image.open(io.BytesIO(raw_bytes)) as image:
                ocr_text = str(pytesseract.image_to_string(image)).strip()
            if ocr_text:
                return ocr_text
        except Exception as ocr_exc:
            logger.debug(
                "OCR fallback unavailable for %s: %s",
                path.name,
                ocr_exc,
            )
        return f"[Image document: {path.name} (sha256={content_sha256})]"

    stream = io.BytesIO(raw_bytes)
    try:
        extracted = extract_file_text_locally(
            stream,
            file_name=path.name,
            extension=ext,
            isolate_pdfium=False,
        )
        if extracted and extracted.strip():
            return extracted
    except Exception as extract_exc:
        logger.debug(
            "Local structured extraction fallback failed for %s: %s",
            path.name,
            extract_exc,
        )

    stream.seek(0)
    if is_text_file(stream):
        decoded = raw_bytes.decode("utf-8", errors="replace").strip()
        if decoded:
            return decoded

    return f"[Multimodal document: {path.name} (sha256={content_sha256})]"


def _resolve_default_llm_and_embedding() -> tuple[Callable[..., Any], str, Any]:
    """Resolve LightRAG LLM & EmbeddingFunc from env, with safe lazy fallbacks."""
    from lightrag.utils import EmbeddingFunc  # ty: ignore[unresolved-import]

    embedding_dim = int(os.environ.get("EMBEDDING_DIM", "1536"))
    send_dimensions = (
        os.environ.get("EMBEDDING_SEND_DIM", "true").strip().lower()
        in ("1", "true", "yes", "on")
    )

    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        try:
            from lightrag.llm.gemini import (  # ty: ignore[unresolved-import]
                gemini_embed,
                gemini_model_complete,
            )

            model_name = os.environ.get("LIGHTRAG_LLM_MODEL", "gemini-2.5-flash")
            embedding_model = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")
            base_embed = getattr(gemini_embed, "func", gemini_embed)
            wrapped_embed = EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=getattr(gemini_embed, "max_token_size", 2048) or 2048,
                func=functools.partial(base_embed, model=embedding_model),
                send_dimensions=send_dimensions,
                model_name=embedding_model,
                supports_asymmetric=bool(
                    getattr(gemini_embed, "supports_asymmetric", True)
                ),
            )
            return gemini_model_complete, model_name, wrapped_embed
        except Exception as exc:
            logger.warning("Failed to load Gemini LightRAG bindings: %s", exc)

    if os.environ.get("OPENAI_API_KEY"):
        try:
            from lightrag.llm.openai import (  # ty: ignore[unresolved-import]
                gpt_4o_mini_complete,
                openai_embed,
            )

            model_name = os.environ.get("LIGHTRAG_LLM_MODEL", "gpt-4o-mini")
            embedding_model = os.environ.get(
                "EMBEDDING_MODEL", "text-embedding-3-small"
            )
            base_embed = getattr(openai_embed, "func", openai_embed)
            wrapped_embed = EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=getattr(openai_embed, "max_token_size", 8192) or 8192,
                func=functools.partial(base_embed, model=embedding_model),
                send_dimensions=send_dimensions,
                model_name=embedding_model,
                supports_asymmetric=bool(
                    getattr(openai_embed, "supports_asymmetric", True)
                ),
            )
            return gpt_4o_mini_complete, model_name, wrapped_embed
        except Exception as exc:
            logger.warning("Failed to load OpenAI LightRAG bindings: %s", exc)

    async def _unconfigured_llm(prompt: str, **kwargs: Any) -> str:  # noqa: ARG001
        raise OnyxError(
            OnyxErrorCode.LLM_PROVIDER_ERROR,
            "No LightRAG LLM provider is configured (set GEMINI_API_KEY or OPENAI_API_KEY).",
        )

    async def _unconfigured_embed(texts: list[str]) -> Any:  # noqa: ARG001
        raise OnyxError(
            OnyxErrorCode.LLM_PROVIDER_ERROR,
            "No LightRAG embedding provider is configured (set GEMINI_API_KEY or OPENAI_API_KEY).",
        )

    embedding_model = os.environ.get("EMBEDDING_MODEL", "uncode-default-embed")
    return (
        _unconfigured_llm,
        os.environ.get("LIGHTRAG_LLM_MODEL", "gpt-4o-mini"),
        EmbeddingFunc(
            embedding_dim=embedding_dim,
            max_token_size=8192,
            func=_unconfigured_embed,
            model_name=embedding_model,
        ),
    )


def _record_metric(*, status: str, multimodal: bool) -> None:
    UNCODE_INGESTION_DOCS_TOTAL.labels(
        status=status,
        multimodal="true" if multimodal else "false",
    ).inc()


class LightRAGIngestionBridge:
    """In-process ingestion bridge coordinating SHA-256 dedup, RAG-Anything, and LightRAG."""

    def __init__(
        self,
        rag_factory: Callable[[str], Any] | None = None,
        rag_anything_factory: Callable[[Any], Any] | None = None,
        working_dir: str | Path | None = None,
        dedup_store: Any | None = None,
        storage_mode: str | None = None,
        llm_model_func: Callable[..., Any] | None = None,
        llm_model_name: str | None = None,
        embedding_func: Any | None = None,
        lightrag_kwargs: dict[str, Any] | None = None,
        max_dedup_cache_size: int = _DEFAULT_MAX_DEDUP_ENTRIES,
        max_retries: int = 3,
        retry_base_delay_seconds: float = 2.0,
    ) -> None:
        resolved_working_dir = (
            working_dir
            or os.environ.get("LIGHTRAG_WORKING_DIR")
            or os.environ.get("WORKING_DIR")
            or "./lightrag_storage"
        )
        self.working_dir = Path(resolved_working_dir)
        self._storage_mode = storage_mode
        self._llm_model_func = llm_model_func
        self._llm_model_name = llm_model_name
        self._embedding_func = embedding_func
        self._lightrag_kwargs = dict(lightrag_kwargs or {})
        self._max_dedup_cache_size = max(1, max_dedup_cache_size)
        self._max_retries = max(0, max_retries)
        self._retry_base_delay_seconds = max(0.0, retry_base_delay_seconds)

        self._rag_factory: Callable[[str], Any] = (
            rag_factory if rag_factory is not None else self.default_rag_factory
        )
        self._rag_anything_factory: Callable[[Any], Any] = (
            rag_anything_factory
            if rag_anything_factory is not None
            else self.default_rag_anything_factory
        )
        self._dedup_store: Any = (
            dedup_store
            if dedup_store is not None
            else OrderedDict[tuple[str, str], str]()
        )
        self._uses_internal_dedup_lru = dedup_store is None
        self._rag_state_lock = threading.Lock()
        self._rag_instances: dict[tuple[int, str], Any] = {}
        self._rag_locks: dict[tuple[int, str], asyncio.Lock] = {}
        self._loop_refs: dict[int, weakref.ref[asyncio.AbstractEventLoop]] = {}

    def _resolve_storage_backends(self) -> dict[str, str]:
        mode = (
            self._storage_mode
            or os.environ.get("UNCODE_LIGHTRAG_STORAGE_MODE", "")
        ).strip().lower()
        pg_env_ready = all(
            bool(os.environ.get(key))
            for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE")
        )

        if mode == "local":
            use_postgres = False
        elif mode in ("pg", "postgres", "postgresql"):
            use_postgres = True
        else:
            use_postgres = pg_env_ready

        if use_postgres:
            return {
                "kv_storage": "PGKVStorage",
                "vector_storage": "PGVectorStorage",
                "doc_status_storage": "PGDocStatusStorage",
                "graph_storage": "PGTableGraphStorage",
            }
        return {
            "kv_storage": "JsonKVStorage",
            "vector_storage": "NanoVectorDBStorage",
            "doc_status_storage": "JsonDocStatusStorage",
            "graph_storage": "NetworkXStorage",
        }

    def default_rag_factory(self, org_id: str) -> Any:
        """Construct a workspace-isolated LightRAG instance for ``org_id``."""
        from lightrag import LightRAG  # ty: ignore[unresolved-import]

        validated_org_id = _validate_org_id(org_id)
        storages = self._resolve_storage_backends()
        default_llm, default_model_name, default_embed = (
            _resolve_default_llm_and_embedding()
        )
        llm_func = self._llm_model_func or default_llm
        model_name = self._llm_model_name or default_model_name
        embed_func = self._embedding_func or default_embed

        params: dict[str, Any] = {
            "working_dir": str(self.working_dir),
            "workspace": validated_org_id,
            "llm_model_func": llm_func,
            "llm_model_name": model_name,
            "embedding_func": embed_func,
            **storages,
        }
        params.update(self._lightrag_kwargs)
        return LightRAG(**params)

    def default_rag_anything_factory(self, rag: Any) -> Any:
        """Construct an in-process RAGAnything instance bound to ``rag``."""
        from raganything import (  # ty: ignore[unresolved-import]
            RAGAnything,
            RAGAnythingConfig,
        )

        rag_working_dir = getattr(rag, "working_dir", None) or str(self.working_dir)
        config = RAGAnythingConfig(
            working_dir=str(rag_working_dir),
            parser_output_dir=str(Path(rag_working_dir) / "raganything_output"),
        )
        return RAGAnything(lightrag=rag, config=config)

    def _evict_dead_loops_locked(self) -> None:
        dead_loop_ids: list[int] = []
        for lid, ref in self._loop_refs.items():
            loop_obj = ref()
            if loop_obj is None or loop_obj.is_closed():
                dead_loop_ids.append(lid)
        for lid in dead_loop_ids:
            self._loop_refs.pop(lid, None)
            for key in [k for k in self._rag_instances if k[0] == lid]:
                self._rag_instances.pop(key, None)
            for key in [k for k in self._rag_locks if k[0] == lid]:
                self._rag_locks.pop(key, None)

    def _cache_key_for_running_loop(
        self, validated_org_id: str
    ) -> tuple[int, str]:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        with self._rag_state_lock:
            self._evict_dead_loops_locked()
            existing_ref = self._loop_refs.get(loop_id)
            existing_loop = existing_ref() if existing_ref is not None else None
            if existing_loop is not loop:
                for key in [k for k in self._rag_instances if k[0] == loop_id]:
                    self._rag_instances.pop(key, None)
                for key in [k for k in self._rag_locks if k[0] == loop_id]:
                    self._rag_locks.pop(key, None)
                self._loop_refs[loop_id] = weakref.ref(loop)
        return (loop_id, validated_org_id)

    async def _get_or_create_rag(self, org_id: str) -> Any:
        validated_org_id = _validate_org_id(org_id)
        cache_key = self._cache_key_for_running_loop(validated_org_id)
        with self._rag_state_lock:
            cached = self._rag_instances.get(cache_key)
            if cached is not None:
                return cached
            lock = self._rag_locks.setdefault(cache_key, asyncio.Lock())

        async with lock:
            with self._rag_state_lock:
                cached = self._rag_instances.get(cache_key)
                if cached is not None:
                    return cached

            rag = await _maybe_await(self._rag_factory(validated_org_id))
            storages_status = getattr(rag, "_storages_status", None)
            if (
                hasattr(rag, "initialize_storages")
                and getattr(storages_status, "name", None) != "INITIALIZED"
            ):
                await _maybe_await(rag.initialize_storages())

            with self._rag_state_lock:
                self._rag_instances[cache_key] = rag
            return rag

    async def _is_in_dedup_store(
        self, org_id: str, content_sha256: str, doc_id: str
    ) -> bool:
        store = self._dedup_store
        tuple_key = (org_id, content_sha256)
        str_key = f"{org_id}:{content_sha256}"

        if isinstance(store, MutableMapping):
            return tuple_key in store or str_key in store or doc_id in store
        if isinstance(store, (set, frozenset, MutableSet)):
            return tuple_key in store or str_key in store or doc_id in store

        for method_name in ("contains", "exists", "has"):
            method = getattr(store, method_name, None)
            if callable(method):
                if await _maybe_await(method(tuple_key)):
                    return True
                return False

        getter = getattr(store, "get", None)
        if callable(getter):
            value = await _maybe_await(getter(tuple_key))
            return value is not None
        return False

    async def _mark_in_dedup_store(
        self, org_id: str, content_sha256: str, doc_id: str
    ) -> None:
        store = self._dedup_store
        tuple_key = (org_id, content_sha256)

        if isinstance(store, OrderedDict) and self._uses_internal_dedup_lru:
            store[tuple_key] = doc_id
            store.move_to_end(tuple_key)
            while len(store) > self._max_dedup_cache_size:
                store.popitem(last=False)
            return

        if isinstance(store, MutableMapping):
            store[tuple_key] = doc_id
            return
        if isinstance(store, MutableSet):
            store.add(tuple_key)
            return

        for method_name in ("add", "mark", "put", "set"):
            method = getattr(store, method_name, None)
            if callable(method):
                try:
                    await _maybe_await(method(tuple_key, doc_id))
                except TypeError:
                    await _maybe_await(method(tuple_key))
                return

    async def _check_lightrag_doc_status(
        self, rag: Any, doc_id: str
    ) -> tuple[bool, str | None]:
        doc_status = getattr(rag, "doc_status", None)
        get_by_id = getattr(doc_status, "get_by_id", None)
        if not callable(get_by_id):
            return False, None

        try:
            record = await _maybe_await(get_by_id(doc_id))
        except Exception as exc:
            logger.debug(
                "doc_status lookup skipped for doc_id=%s: %s",
                doc_id,
                exc,
            )
            return False, None

        if not record:
            return False, None

        raw_status = (
            record.get("status")
            if isinstance(record, dict)
            else getattr(record, "status", None)
        )
        status_value = (
            str(getattr(raw_status, "value", raw_status)).lower()
            if raw_status is not None
            else ""
        )
        if status_value not in _ACTIVE_OR_DONE_DOC_STATUSES:
            return False, None

        track_id = (
            record.get("track_id")
            if isinstance(record, dict)
            else getattr(record, "track_id", None)
        )
        return True, track_id if isinstance(track_id, str) else None

    async def _verify_rag_doc_status_after_insert(
        self,
        rag: Any,
        doc_id: str,
    ) -> None:
        doc_status = getattr(rag, "doc_status", None)
        get_by_id = getattr(doc_status, "get_by_id", None)
        if not callable(get_by_id):
            return

        record = await _maybe_await(get_by_id(doc_id))
        if not record:
            return

        raw_status = (
            record.get("status")
            if isinstance(record, dict)
            else getattr(record, "status", None)
        )
        status_val = (
            str(getattr(raw_status, "value", raw_status)).strip().lower()
            if raw_status is not None
            else ""
        )
        if status_val in ("failed", "pending") or (
            status_val and status_val != "processed"
        ):
            error_msg = (
                record.get("error_msg") or record.get("error")
                if isinstance(record, dict)
                else getattr(record, "error_msg", None)
                or getattr(record, "error", None)
            ) or "unknown error"
            raise OnyxError(
                OnyxErrorCode.INTERNAL_ERROR,
                f"LightRAG ingestion halted for doc_id={doc_id} "
                f"(status={status_val}): {error_msg}",
            )

    async def _reset_failed_doc_status(self, rag: Any, doc_id: str) -> None:
        doc_status = getattr(rag, "doc_status", None)
        delete_fn = getattr(doc_status, "delete", None)
        if callable(delete_fn):
            try:
                await _maybe_await(delete_fn([doc_id]))
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logger.warning(
                    "Unable to clear failed doc_status for doc_id=%s before retry: %s",
                    doc_id,
                    exc,
                )

    async def insert_with_gradual_retry(
        self,
        rag: Any,
        *,
        input_text: str,
        doc_id: str,
        file_path: str,
        max_retries: int | None = None,
        base_delay_seconds: float | None = None,
    ) -> Any:
        """Insert into LightRAG with gradual exponential backoff on transient failures."""
        retries = self._max_retries if max_retries is None else max(0, max_retries)
        base_delay = (
            self._retry_base_delay_seconds
            if base_delay_seconds is None
            else max(0.0, base_delay_seconds)
        )
        last_exc: Exception | None = None

        for attempt in range(retries + 1):
            try:
                track_id_raw = await _maybe_await(
                    rag.ainsert(
                        input=input_text,
                        ids=[doc_id],
                        file_paths=[file_path],
                    )
                )
                await self._verify_rag_doc_status_after_insert(rag, doc_id)
                return track_id_raw
            except Exception as exc:
                last_exc = exc
                if attempt >= retries or not _is_transient_ingestion_error(str(exc)):
                    raise
                delay = base_delay * (2**attempt)
                logger.warning(
                    "Transient LightRAG ingestion failure for doc_id=%s "
                    "(attempt %d/%d); retrying in %.2fs: %s",
                    doc_id,
                    attempt + 1,
                    retries + 1,
                    delay,
                    exc,
                )
                await self._reset_failed_doc_status(rag, doc_id)
                if delay > 0:
                    await asyncio.sleep(delay)

        assert last_exc is not None  # pragma: no cover
        raise last_exc

    async def _check_duplicate(
        self,
        *,
        org_id: str,
        content_sha256: str,
        doc_id: str,
        rag: Any | None = None,
    ) -> tuple[bool, str | None]:
        if await self._is_in_dedup_store(org_id, content_sha256, doc_id):
            return True, None

        target_rag = rag if rag is not None else await self._get_or_create_rag(org_id)
        exists, track_id = await self._check_lightrag_doc_status(target_rag, doc_id)
        if exists:
            await self._mark_in_dedup_store(org_id, content_sha256, doc_id)
            return True, track_id
        return False, None

    @observe_generation("uncode.lightrag_bridge.ingest_text")
    async def ingest_text(
        self,
        org_id: str,
        text: str,
        source_doc_id: str | None = None,
        file_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Ingest plain text into LightRAG for ``org_id`` with SHA-256 deduplication."""
        validated_org_id = _validate_org_id(org_id)
        if not isinstance(text, str) or not text.strip():
            raise OnyxError(
                OnyxErrorCode.INVALID_INPUT,
                "Text content must be a non-empty string",
            )

        doc_id, content_sha256 = compute_sha256_doc_id(
            validated_org_id, text, source_key=source_doc_id
        )
        update_generation(
            input_data={"org_id": validated_org_id, "doc_id": doc_id},
            metadata={
                "org_id": validated_org_id,
                "doc_id": doc_id,
                "multimodal": False,
                **(metadata or {}),
            },
        )

        if await self._is_in_dedup_store(validated_org_id, content_sha256, doc_id):
            _record_metric(status="deduplicated", multimodal=False)
            return IngestionResult(
                doc_id=doc_id,
                org_id=validated_org_id,
                content_sha256=content_sha256,
                deduplicated=True,
                track_id=None,
                multimodal=False,
            )

        rag = await self._get_or_create_rag(validated_org_id)
        is_dup, existing_track_id = await self._check_duplicate(
            org_id=validated_org_id,
            content_sha256=content_sha256,
            doc_id=doc_id,
            rag=rag,
        )
        if is_dup:
            _record_metric(status="deduplicated", multimodal=False)
            return IngestionResult(
                doc_id=doc_id,
                org_id=validated_org_id,
                content_sha256=content_sha256,
                deduplicated=True,
                track_id=existing_track_id,
                multimodal=False,
            )

        file_label = file_path or source_doc_id or f"{doc_id}.txt"
        try:
            track_id_raw = await self.insert_with_gradual_retry(
                rag,
                input_text=text,
                doc_id=doc_id,
                file_path=file_label,
            )
        except OnyxError:
            _record_metric(status="error", multimodal=False)
            raise
        except Exception as exc:
            _record_metric(status="error", multimodal=False)
            logger.error(
                "LightRAG text ingestion failed for org_id=%s doc_id=%s: %s",
                validated_org_id,
                doc_id,
                exc,
            )
            raise OnyxError(
                OnyxErrorCode.INTERNAL_ERROR,
                f"LightRAG text ingestion failed: {exc}",
            ) from exc

        await self._mark_in_dedup_store(validated_org_id, content_sha256, doc_id)
        track_id = str(track_id_raw) if track_id_raw is not None else None
        _record_metric(status="ingested", multimodal=False)
        update_generation(
            output_data={"doc_id": doc_id, "track_id": track_id, "deduplicated": False}
        )
        return IngestionResult(
            doc_id=doc_id,
            org_id=validated_org_id,
            content_sha256=content_sha256,
            deduplicated=False,
            track_id=track_id,
            multimodal=False,
        )

    @observe_generation("uncode.lightrag_bridge.ingest_file")
    async def ingest_file(
        self,
        org_id: str,
        file_path: str | Path,
        source_doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Ingest a file in-process via RAG-Anything (multimodal) or LightRAG (plain text)."""
        validated_org_id = _validate_org_id(org_id)
        path = Path(file_path)
        raw_bytes = await asyncio.to_thread(_read_validated_file_bytes, path)
        ext = path.suffix.lower()
        is_multimodal = ext in MULTIMODAL_EXTENSIONS
        doc_id, content_sha256 = compute_sha256_doc_id(
            validated_org_id, raw_bytes, source_key=source_doc_id
        )

        update_generation(
            input_data={
                "org_id": validated_org_id,
                "doc_id": doc_id,
                "file_name": path.name,
            },
            metadata={
                "org_id": validated_org_id,
                "doc_id": doc_id,
                "multimodal": is_multimodal,
                "extension": ext,
                **(metadata or {}),
            },
        )

        if await self._is_in_dedup_store(validated_org_id, content_sha256, doc_id):
            _record_metric(status="deduplicated", multimodal=is_multimodal)
            return IngestionResult(
                doc_id=doc_id,
                org_id=validated_org_id,
                content_sha256=content_sha256,
                deduplicated=True,
                track_id=None,
                multimodal=is_multimodal,
            )

        rag = await self._get_or_create_rag(validated_org_id)
        is_dup, existing_track_id = await self._check_duplicate(
            org_id=validated_org_id,
            content_sha256=content_sha256,
            doc_id=doc_id,
            rag=rag,
        )
        if is_dup:
            _record_metric(status="deduplicated", multimodal=is_multimodal)
            return IngestionResult(
                doc_id=doc_id,
                org_id=validated_org_id,
                content_sha256=content_sha256,
                deduplicated=True,
                track_id=existing_track_id,
                multimodal=is_multimodal,
            )

        file_label = source_doc_id or path.name
        if is_multimodal:
            return await self._ingest_multimodal_file(
                org_id=validated_org_id,
                path=path,
                ext=ext,
                raw_bytes=raw_bytes,
                doc_id=doc_id,
                content_sha256=content_sha256,
                file_label=file_label,
                rag=rag,
            )

        text_content = raw_bytes.decode("utf-8", errors="replace")
        if not text_content.strip():
            raise OnyxError(
                OnyxErrorCode.INVALID_INPUT,
                f"File contains no extractable text: {path.name}",
            )

        try:
            track_id_raw = await _maybe_await(
                rag.ainsert(
                    input=text_content,
                    ids=[doc_id],
                    file_paths=[file_label],
                )
            )
            await self._verify_rag_doc_status_after_insert(rag, doc_id)
        except OnyxError:
            _record_metric(status="error", multimodal=False)
            raise
        except Exception as exc:
            _record_metric(status="error", multimodal=False)
            logger.error(
                "LightRAG file ingestion failed for org_id=%s doc_id=%s: %s",
                validated_org_id,
                doc_id,
                exc,
            )
            raise OnyxError(
                OnyxErrorCode.INTERNAL_ERROR,
                f"LightRAG file ingestion failed: {exc}",
            ) from exc

        await self._mark_in_dedup_store(validated_org_id, content_sha256, doc_id)
        track_id = str(track_id_raw) if track_id_raw is not None else None
        _record_metric(status="ingested", multimodal=False)
        update_generation(
            output_data={"doc_id": doc_id, "track_id": track_id, "deduplicated": False}
        )
        return IngestionResult(
            doc_id=doc_id,
            org_id=validated_org_id,
            content_sha256=content_sha256,
            deduplicated=False,
            track_id=track_id,
            multimodal=False,
        )

    async def _ingest_multimodal_file(
        self,
        *,
        org_id: str,
        path: Path,
        ext: str,
        raw_bytes: bytes,
        doc_id: str,
        content_sha256: str,
        file_label: str,
        rag: Any,
    ) -> IngestionResult:
        try:
            rag_anything = await _maybe_await(self._rag_anything_factory(rag))
            result = await _maybe_await(
                rag_anything.process_document_complete(
                    file_path=str(path),
                    doc_id=doc_id,
                    file_name=file_label,
                )
            )
            await self._verify_rag_doc_status_after_insert(rag, doc_id)
        except OnyxError:
            _record_metric(status="error", multimodal=True)
            raise
        except Exception as exc:
            if not _is_parser_unavailable_error(exc):
                _record_metric(status="error", multimodal=True)
                logger.error(
                    "RAG-Anything ingestion failed for org_id=%s doc_id=%s: %s",
                    org_id,
                    doc_id,
                    exc,
                )
                raise OnyxError(
                    OnyxErrorCode.INTERNAL_ERROR,
                    f"RAG-Anything multimodal ingestion failed: {exc}",
                ) from exc

            logger.warning(
                "Multimodal parser unavailable for %s (doc_id=%s); "
                "falling back to text extraction + LightRAG.ainsert: %s",
                path.name,
                doc_id,
                exc,
            )
            fallback_text = _extract_fallback_text(
                path=path,
                raw_bytes=raw_bytes,
                ext=ext,
                content_sha256=content_sha256,
            )
            try:
                fallback_track = await _maybe_await(
                    rag.ainsert(
                        input=fallback_text,
                        ids=[doc_id],
                        file_paths=[file_label],
                    )
                )
                await self._verify_rag_doc_status_after_insert(rag, doc_id)
            except OnyxError:
                _record_metric(status="error", multimodal=True)
                raise
            except Exception as fallback_exc:
                _record_metric(status="error", multimodal=True)
                logger.error(
                    "Fallback LightRAG ingestion failed for org_id=%s doc_id=%s: %s",
                    org_id,
                    doc_id,
                    fallback_exc,
                )
                raise OnyxError(
                    OnyxErrorCode.INTERNAL_ERROR,
                    f"Fallback ingestion failed: {fallback_exc}",
                ) from fallback_exc

            await self._mark_in_dedup_store(org_id, content_sha256, doc_id)
            track_id = str(fallback_track) if fallback_track is not None else None
            _record_metric(status="fallback", multimodal=True)
            update_generation(
                output_data={
                    "doc_id": doc_id,
                    "track_id": track_id,
                    "fallback": True,
                }
            )
            return IngestionResult(
                doc_id=doc_id,
                org_id=org_id,
                content_sha256=content_sha256,
                deduplicated=False,
                track_id=track_id,
                multimodal=True,
            )

        await self._mark_in_dedup_store(org_id, content_sha256, doc_id)
        track_id = str(result) if isinstance(result, str) else None
        _record_metric(status="ingested", multimodal=True)
        update_generation(
            output_data={"doc_id": doc_id, "track_id": track_id, "deduplicated": False}
        )
        return IngestionResult(
            doc_id=doc_id,
            org_id=org_id,
            content_sha256=content_sha256,
            deduplicated=False,
            track_id=track_id,
            multimodal=True,
        )

    def ingest_document_sync(
        self,
        org_id: str,
        file_path: str | Path | None = None,
        text: str | None = None,
        source_doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Synchronous wrapper for ingesting either a file or raw text."""
        if text is not None:
            return _run_coro_sync(
                self.ingest_text(
                    org_id=org_id,
                    text=text,
                    source_doc_id=source_doc_id,
                    file_path=str(file_path) if file_path is not None else None,
                    metadata=metadata,
                )
            )
        if file_path is not None:
            return _run_coro_sync(
                self.ingest_file(
                    org_id=org_id,
                    file_path=file_path,
                    source_doc_id=source_doc_id,
                    metadata=metadata,
                )
            )
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            "Either file_path or text must be provided to ingest_document_sync",
        )
