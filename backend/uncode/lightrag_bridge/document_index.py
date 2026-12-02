"""Onyx DocumentIndex implementation backed in-process by LightRAG."""

from __future__ import annotations

import inspect
import math
import random
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus_client import Counter
from pydantic import BaseModel, Field

import onyx.db.engine.sql_engine as sql_engine_mod
from onyx.configs.constants import DocumentSource
from onyx.context.search.enums import QueryType
from onyx.context.search.models import IndexFilters, InferenceChunk
from onyx.document_index.interfaces import (
    DocumentIndex,
    DocumentInsertionRecord,
    DocumentSectionRequest,
    IndexingMetadata,
    KeywordTermCounts,
    MetadataUpdateRequest,
    TenantState,
)
from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.indexing.models import DocMetadataAwareIndexChunk
from onyx.natural_language_processing.english_stopwords import strip_stopwords
from onyx.utils.logger import setup_logger
from shared_configs.configs import MULTI_TENANT, POSTGRES_DEFAULT_SCHEMA
from shared_configs.contextvars import get_current_tenant_id
from shared_configs.model_server_models import Embedding
from uncode.lightrag_bridge.ingestion import (
    LightRAGIngestionBridge,
    _run_coro_sync,
    observe_generation,
    update_generation,
)
from uncode.rbac.acl import filter_chunks_by_acl, upsert_document_access
from uncode.tenancy.rls import (
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR,
    get_current_uncode_org_id,
    set_transaction_tenant,
    validate_org_id,
)

logger = setup_logger()

_DEFAULT_MAX_DOCS_PER_ORG = 10_000
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

UNCODE_RETRIEVAL_QUERIES_TOTAL = Counter(
    "uncode_retrieval_queries_total",
    "Total retrieval queries executed through LightRAGDocumentIndex",
    ["mode", "status"],
)


class _StoredChunkRecord(BaseModel):
    """In-memory tenant-scoped Onyx chunk metadata for LightRAG provenance & ACLs."""

    document_id: str
    chunk_id: int
    blurb: str
    content: str
    source_links: dict[int, str] | None = None
    image_file_id: str | None = None
    section_continuation: bool = False
    source_type: DocumentSource = DocumentSource.FILE
    source_types: tuple[DocumentSource, ...] | None = None
    semantic_identifier: str
    title: str | None = None
    boost: int = 0
    hidden: bool = False
    metadata: dict[str, str | list[str]] = Field(default_factory=dict)
    doc_summary: str = ""
    chunk_context: str = ""
    updated_at: datetime | None = None
    created_at: datetime | None = None
    primary_owners: list[str] | None = None
    secondary_owners: list[str] | None = None
    large_chunk_reference_ids: list[int] = Field(default_factory=list)
    access_control_list: set[str] = Field(default_factory=set)
    document_sets: set[str] = Field(default_factory=set)
    user_project: list[int] = Field(default_factory=list)
    personas: list[int] = Field(default_factory=list)
    ancestor_hierarchy_node_ids: list[int] = Field(default_factory=list)
    cc_pair_ids: list[int] = Field(default_factory=list)
    embedding: list[float] | None = None
    dirty: bool = False

    def to_inference_chunk(
        self,
        *,
        score: float | None = None,
        match_highlights: list[str] | None = None,
        extra_metadata: dict[str, str | list[str]] | None = None,
    ) -> InferenceChunk:
        merged_metadata = dict(self.metadata)
        if extra_metadata:
            merged_metadata.update(extra_metadata)
        return InferenceChunk(
            chunk_id=self.chunk_id,
            blurb=self.blurb,
            content=self.content,
            source_links=self.source_links,
            image_file_id=self.image_file_id,
            section_continuation=self.section_continuation,
            document_id=self.document_id,
            source_type=self.source_type,
            source_types=self.source_types,
            semantic_identifier=self.semantic_identifier,
            title=self.title,
            boost=self.boost,
            score=score,
            hidden=self.hidden,
            metadata=merged_metadata,
            match_highlights=match_highlights or [],
            doc_summary=self.doc_summary,
            chunk_context=self.chunk_context,
            updated_at=self.updated_at,
            primary_owners=self.primary_owners,
            secondary_owners=self.secondary_owners,
            large_chunk_reference_ids=list(self.large_chunk_reference_ids),
        )


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _run_coro(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run an async coroutine on the persistent background LightRAG event loop."""
    return _run_coro_sync(coro)


def _normalize_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _record_retrieval_metric(*, mode: str, status: str) -> None:
    UNCODE_RETRIEVAL_QUERIES_TOTAL.labels(mode=mode, status=status).inc()


def _extract_lightrag_payload(
    raw_result: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(raw_result, dict):
        return [], [], []
    data = raw_result.get("data")
    container = data if isinstance(data, dict) else raw_result
    chunks = container.get("chunks")
    entities = container.get("entities")
    relationships = container.get("relationships")
    return (
        [c for c in chunks if isinstance(c, dict)] if isinstance(chunks, list) else [],
        (
            [e for e in entities if isinstance(e, dict)]
            if isinstance(entities, list)
            else []
        ),
        (
            [r for r in relationships if isinstance(r, dict)]
            if isinstance(relationships, list)
            else []
        ),
    )


def _parse_chunk_index(raw_chunk_id: Any, fallback: int) -> int:
    if isinstance(raw_chunk_id, int):
        return raw_chunk_id
    if isinstance(raw_chunk_id, str):
        if raw_chunk_id.isdigit():
            return int(raw_chunk_id)
        match = re.search(r"(\d+)$", raw_chunk_id)
        if match:
            return int(match.group(1))
    return fallback


def _parse_source_type(raw_source: Any) -> DocumentSource:
    if isinstance(raw_source, DocumentSource):
        return raw_source
    if isinstance(raw_source, str):
        try:
            return DocumentSource(raw_source)
        except ValueError:
            pass
    return DocumentSource.FILE


def _parse_acl_set(raw_acl: Any) -> set[str]:
    if isinstance(raw_acl, (list, set, frozenset, tuple)):
        return {str(item) for item in raw_acl if str(item)}
    return set()


def _extract_doc_id_from_chunk_id(raw_chunk_id: Any) -> str | None:
    if not isinstance(raw_chunk_id, str) or not raw_chunk_id:
        return None
    if "-chunk-" in raw_chunk_id:
        candidate = raw_chunk_id.rsplit("-chunk-", 1)[0]
        if candidate:
            return candidate
    if "__" in raw_chunk_id:
        candidate = raw_chunk_id.split("__", 1)[0]
        if candidate:
            return candidate
    return None


def _datetime_in_range(value: datetime | None, time_range: Any) -> bool:
    if time_range is None or not time_range.has_bounds():
        return True
    normalized = _normalize_utc(value)
    if normalized is None:
        return False
    if time_range.start is not None and normalized < time_range.start:
        return False
    if time_range.end is not None and normalized > time_range.end:
        return False
    return True


def _tags_match(metadata: dict[str, str | list[str]], tags: list[Any] | None) -> bool:
    if not tags:
        return True
    for tag in tags:
        meta_val = metadata.get(tag.tag_key)
        if isinstance(meta_val, list):
            if tag.tag_value not in meta_val:
                return False
        elif meta_val != tag.tag_value:
            return False
    return True


def _record_matches_filters(
    record: _StoredChunkRecord,
    filters: IndexFilters,
    *,
    include_hidden: bool = False,
    check_acl: bool = True,
) -> bool:
    if not include_hidden and record.hidden:
        return False
    if check_acl:
        if not filters.access_control_list:
            return False
        if not (record.access_control_list & set(filters.access_control_list)):
            return False
    if filters.source_type and record.source_type not in filters.source_type:
        return False
    if filters.document_set and not (record.document_sets & set(filters.document_set)):
        return False
    if filters.forced_document_set and not (
        record.document_sets & set(filters.forced_document_set)
    ):
        return False
    if not _datetime_in_range(record.updated_at, filters.updated_at_range):
        return False
    if not _datetime_in_range(record.created_at, filters.created_at_range):
        return False
    if (
        filters.project_id_filter is not None
        and filters.project_id_filter not in record.user_project
    ):
        return False
    if (
        filters.persona_id_filter is not None
        and filters.persona_id_filter not in record.personas
    ):
        return False
    if (
        filters.attached_document_ids is not None
        and record.document_id not in filters.attached_document_ids
    ):
        return False
    if filters.hierarchy_node_ids and not (
        set(record.ancestor_hierarchy_node_ids) & set(filters.hierarchy_node_ids)
    ):
        return False
    return _tags_match(record.metadata, filters.tags)


def _build_record_from_index_chunk(
    chunk: DocMetadataAwareIndexChunk,
) -> _StoredChunkRecord:
    source_doc = chunk.source_document
    primary_owners = (
        [owner.get_semantic_name() for owner in source_doc.primary_owners]
        if source_doc.primary_owners
        else None
    )
    secondary_owners = (
        [owner.get_semantic_name() for owner in source_doc.secondary_owners]
        if source_doc.secondary_owners
        else None
    )
    return _StoredChunkRecord(
        document_id=source_doc.id,
        chunk_id=chunk.chunk_id,
        blurb=chunk.blurb,
        content=chunk.content,
        source_links=chunk.source_links,
        image_file_id=chunk.image_file_id,
        section_continuation=chunk.section_continuation,
        source_type=source_doc.source,
        source_types=chunk.source_types or (source_doc.source,),
        semantic_identifier=source_doc.semantic_identifier,
        title=source_doc.get_title_for_document_index(),
        boost=chunk.boost,
        hidden=False,
        metadata=dict(source_doc.metadata),
        doc_summary=chunk.doc_summary,
        chunk_context=chunk.chunk_context,
        updated_at=source_doc.doc_updated_at,
        created_at=source_doc.doc_created_at,
        primary_owners=primary_owners,
        secondary_owners=secondary_owners,
        large_chunk_reference_ids=list(chunk.large_chunk_reference_ids),
        access_control_list=chunk.access.to_acl(),
        document_sets=set(chunk.document_sets),
        user_project=list(chunk.user_project),
        personas=list(chunk.personas),
        ancestor_hierarchy_node_ids=list(chunk.ancestor_hierarchy_node_ids),
        cc_pair_ids=list(chunk.cc_pair_ids),
        embedding=list(chunk.embeddings.full_embedding),
    )


class LightRAGDocumentIndex(DocumentIndex):
    """In-process Onyx ``DocumentIndex`` backed by LightRAG + RAG-Anything."""

    def __init__(
        self,
        tenant_state: TenantState | None = None,
        *,
        rag_factory: Callable[[str], Any] | None = None,
        ingestion_bridge: LightRAGIngestionBridge | None = None,
        working_dir: str | Path | None = None,
        storage_mode: str | None = None,
        llm_model_func: Callable[..., Any] | None = None,
        llm_model_name: str | None = None,
        embedding_func: Any | None = None,
        lightrag_kwargs: dict[str, Any] | None = None,
        max_cached_docs_per_org: int = _DEFAULT_MAX_DOCS_PER_ORG,
        doc_acl_resolver: Callable[[str, list[str]], dict[str, set[str]]] | None = None,
    ) -> None:
        self.tenant_state = tenant_state or TenantState(
            tenant_id=get_current_tenant_id(),
            multitenant=MULTI_TENANT,
        )
        self._bridge = ingestion_bridge or LightRAGIngestionBridge(
            rag_factory=rag_factory,
            working_dir=working_dir,
            storage_mode=storage_mode,
            llm_model_func=llm_model_func,
            llm_model_name=llm_model_name,
            embedding_func=embedding_func,
            lightrag_kwargs=lightrag_kwargs,
        )
        self._max_cached_docs_per_org = max(1, max_cached_docs_per_org)
        self._doc_acl_resolver = doc_acl_resolver
        self._store_lock = threading.Lock()
        self._docs_by_org: dict[
            str, OrderedDict[str, dict[int, _StoredChunkRecord]]
        ] = {}
        self._file_path_to_doc_id_by_org: dict[str, dict[str, str]] = {}

    def get_in_memory_acls(
        self, org_id: str, document_ids: Iterable[str]
    ) -> dict[str, set[str]]:
        """Return cached document ACL sets for ``document_ids`` within ``org_id``."""
        acls: dict[str, set[str]] = {}
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id, {})
            for doc_id in document_ids:
                chunk_map = org_docs.get(doc_id)
                if not chunk_map:
                    continue
                merged: set[str] = set()
                for record in chunk_map.values():
                    merged.update(record.access_control_list)
                acls[doc_id] = merged
        return acls

    def _apply_acl_resolver(
        self,
        *,
        org_id: str,
        chunks: list[InferenceChunk],
        filters: IndexFilters,
        record_acls: dict[str, set[str]] | None = None,
    ) -> list[InferenceChunk]:
        if not chunks or not filters.access_control_list:
            return []
        if self._doc_acl_resolver is not None:
            doc_ids = list(dict.fromkeys(c.document_id for c in chunks))
            resolved = self._doc_acl_resolver(org_id, doc_ids)
            return filter_chunks_by_acl(chunks, filters, resolved)
        acls = (
            record_acls
            if record_acls is not None
            else self.get_in_memory_acls(org_id, [c.document_id for c in chunks])
        )
        return filter_chunks_by_acl(chunks, filters, acls)

    def _resolve_org_id(self, filters: IndexFilters | None = None) -> str:
        candidates = (
            filters.tenant_id
            if filters
            and filters.tenant_id
            and filters.tenant_id != POSTGRES_DEFAULT_SCHEMA
            else None,
            get_current_uncode_org_id(),
            self.tenant_state.tenant_id
            if self.tenant_state.tenant_id
            and self.tenant_state.tenant_id != POSTGRES_DEFAULT_SCHEMA
            else None,
            filters.tenant_id if filters and filters.tenant_id else None,
            self.tenant_state.tenant_id or None,
            "default",
        )
        raw_org = next((c for c in candidates if c), "default")
        return validate_org_id(raw_org)

    def _get_org_docs_locked(
        self, org_id: str
    ) -> OrderedDict[str, dict[int, _StoredChunkRecord]]:
        org_docs = self._docs_by_org.get(org_id)
        if org_docs is None:
            org_docs = OrderedDict()
            self._docs_by_org[org_id] = org_docs
        return org_docs

    def _store_doc_chunks(
        self,
        *,
        org_id: str,
        doc_id: str,
        records: list[_StoredChunkRecord],
        file_path_aliases: tuple[str, ...],
        new_chunk_count: int | None = None,
    ) -> bool:
        with self._store_lock:
            org_docs = self._get_org_docs_locked(org_id)
            already_existed = doc_id in org_docs
            chunk_map = dict(org_docs.get(doc_id, {}))
            if new_chunk_count is not None:
                chunk_map = {
                    cid: rec for cid, rec in chunk_map.items() if cid < new_chunk_count
                }
            for rec in records:
                chunk_map[rec.chunk_id] = rec
            org_docs[doc_id] = chunk_map
            org_docs.move_to_end(doc_id)
            while len(org_docs) > self._max_cached_docs_per_org:
                evicted_doc_id, _ = org_docs.popitem(last=False)
                aliases = self._file_path_to_doc_id_by_org.get(org_id)
                if aliases:
                    for key in [k for k, v in aliases.items() if v == evicted_doc_id]:
                        aliases.pop(key, None)

            alias_map = self._file_path_to_doc_id_by_org.setdefault(org_id, {})
            for alias in file_path_aliases:
                if alias:
                    alias_map[alias] = doc_id
            return already_existed

    def _resolve_raw_chunk_doc_id(
        self,
        *,
        raw_chunk: dict[str, Any],
        org_docs: Mapping[str, Any] | None,
        alias_map: Mapping[str, str] | None,
    ) -> str | None:
        explicit = (
            raw_chunk.get("document_id")
            or raw_chunk.get("full_doc_id")
            or raw_chunk.get("doc_id")
        )
        if isinstance(explicit, str) and explicit:
            return explicit

        from_chunk_id = _extract_doc_id_from_chunk_id(raw_chunk.get("chunk_id"))
        if from_chunk_id:
            return from_chunk_id

        file_path = raw_chunk.get("file_path")
        if isinstance(file_path, str) and file_path and alias_map:
            mapped = alias_map.get(file_path)
            if mapped:
                return mapped

        ref_id = raw_chunk.get("reference_id")
        if ref_id is not None:
            ref_str = str(ref_id)
            if ref_str and (
                (org_docs is not None and ref_str in org_docs)
                or not ref_str.isdigit()
            ):
                return ref_str

        return None

    def _find_stored_record(
        self,
        *,
        org_id: str,
        raw_chunk: dict[str, Any],
        fallback_idx: int,
    ) -> _StoredChunkRecord | None:
        chunk_index = _parse_chunk_index(raw_chunk.get("chunk_id"), fallback_idx)

        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id)
            if not org_docs:
                return None

            alias_map = self._file_path_to_doc_id_by_org.get(org_id, {})
            resolved_doc_id = self._resolve_raw_chunk_doc_id(
                raw_chunk=raw_chunk,
                org_docs=org_docs,
                alias_map=alias_map,
            )

            if resolved_doc_id and resolved_doc_id in org_docs:
                chunk_map = org_docs[resolved_doc_id]
                if chunk_index in chunk_map:
                    return chunk_map[chunk_index]
                if chunk_map:
                    return next(iter(chunk_map.values()))
        return None

    def _map_lightrag_chunk_to_record(
        self,
        *,
        org_id: str,
        raw_chunk: dict[str, Any],
        fallback_idx: int,
    ) -> _StoredChunkRecord:
        stored = self._find_stored_record(
            org_id=org_id,
            raw_chunk=raw_chunk,
            fallback_idx=fallback_idx,
        )
        content = str(raw_chunk.get("content") or (stored.content if stored else ""))
        if stored is not None:
            if content and content != stored.content:
                return stored.model_copy(update={"content": content})
            return stored

        file_path_raw = raw_chunk.get("file_path")
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id)
            alias_map = self._file_path_to_doc_id_by_org.get(org_id, {})
            resolved_doc_id = self._resolve_raw_chunk_doc_id(
                raw_chunk=raw_chunk,
                org_docs=org_docs,
                alias_map=alias_map,
            )

        doc_id = str(
            resolved_doc_id
            or (
                file_path_raw
                if isinstance(file_path_raw, str) and file_path_raw
                else None
            )
            or f"lightrag-{fallback_idx}"
        )
        chunk_idx = _parse_chunk_index(raw_chunk.get("chunk_id"), fallback_idx)
        file_path = str(raw_chunk.get("file_path") or doc_id)
        blurb = content[:200]
        raw_meta = raw_chunk.get("metadata")
        metadata: dict[str, str | list[str]] = {}
        if isinstance(raw_meta, dict):
            for k, v in raw_meta.items():
                if isinstance(v, list):
                    metadata[str(k)] = [str(item) for item in v]
                else:
                    metadata[str(k)] = str(v)
        if "reference_id" in raw_chunk and raw_chunk["reference_id"] is not None:
            metadata["reference_id"] = str(raw_chunk["reference_id"])
        if file_path:
            metadata["file_path"] = file_path

        raw_doc_sets = raw_chunk.get("document_sets")
        doc_sets = (
            {str(s) for s in raw_doc_sets}
            if isinstance(raw_doc_sets, (list, set, tuple))
            else set()
        )
        updated_at: datetime | None = None
        raw_updated = raw_chunk.get("updated_at")
        if isinstance(raw_updated, datetime):
            updated_at = raw_updated
        elif isinstance(raw_updated, str):
            try:
                updated_at = datetime.fromisoformat(raw_updated)
            except ValueError:
                updated_at = None

        return _StoredChunkRecord(
            document_id=doc_id,
            chunk_id=chunk_idx,
            blurb=blurb,
            content=content,
            source_type=_parse_source_type(raw_chunk.get("source_type")),
            semantic_identifier=file_path,
            title=str(raw_chunk.get("title") or file_path),
            boost=int(raw_chunk.get("boost") or 0),
            hidden=bool(raw_chunk.get("hidden", False)),
            metadata=metadata,
            updated_at=updated_at,
            access_control_list=_parse_acl_set(raw_chunk.get("access_control_list")),
            document_sets=doc_sets,
        )

    def verify_and_create_index_if_necessary(self, embedding_dim: int) -> None:
        if embedding_dim <= 0:
            raise OnyxError(
                OnyxErrorCode.INVALID_INPUT,
                f"embedding_dim must be positive, got {embedding_dim}",
            )
        org_id = self._resolve_org_id()
        _run_coro(self._bridge._get_or_create_rag(org_id))

    def _persist_doc_acls_to_db(
        self,
        org_id: str,
        doc_id: str,
        acl_entries: Iterable[str],
    ) -> None:
        entries = sorted({str(entry) for entry in acl_entries if str(entry)})
        token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set(org_id)
        try:
            with sql_engine_mod.get_session_with_current_tenant() as db:
                set_transaction_tenant(db, org_id)
                upsert_document_access(
                    db,
                    org_id=org_id,
                    document_id=doc_id,
                    access=entries,
                )
                db.commit()
        except RuntimeError as exc:
            if str(exc).startswith("Engine not initialized"):
                logger.debug(
                    "Skipping UncodeDocumentAccess persistence (engine not initialized) "
                    "for org_id=%s doc_id=%s",
                    org_id,
                    doc_id,
                )
                return
            raise
        finally:
            CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)

    def _group_chunks_by_org_and_doc(
        self,
        chunks: Iterable[DocMetadataAwareIndexChunk],
    ) -> dict[tuple[str, str], list[DocMetadataAwareIndexChunk]]:
        grouped: dict[tuple[str, str], list[DocMetadataAwareIndexChunk]] = {}
        for chunk in chunks:
            raw_tenant = (
                chunk.tenant_id
                if chunk.tenant_id and chunk.tenant_id != POSTGRES_DEFAULT_SCHEMA
                else self._resolve_org_id()
            )
            org_id = validate_org_id(raw_tenant)
            grouped.setdefault((org_id, chunk.source_document.id), []).append(chunk)
        return grouped

    def register_chunks_metadata(
        self,
        chunks: Iterable[DocMetadataAwareIndexChunk],
        indexing_metadata: IndexingMetadata,
    ) -> list[DocumentInsertionRecord]:
        """Store chunk metadata & persist document ACLs without calling ``rag.ainsert``."""
        chunk_list = list(chunks)
        if not chunk_list:
            return []

        grouped = self._group_chunks_by_org_and_doc(chunk_list)
        results: list[DocumentInsertionRecord] = []
        for (org_id, doc_id), doc_chunks in grouped.items():
            ordered_chunks = sorted(doc_chunks, key=lambda c: c.chunk_id)
            counts = indexing_metadata.doc_id_to_chunk_cnt_diff.get(doc_id)
            new_chunk_count = counts.new_chunk_cnt if counts is not None else None
            records = [
                _build_record_from_index_chunk(chunk) for chunk in ordered_chunks
            ]
            source_doc = ordered_chunks[0].source_document
            file_label = (
                source_doc.get_title_for_document_index()
                or source_doc.semantic_identifier
                or doc_id
            )
            already_existed = self._store_doc_chunks(
                org_id=org_id,
                doc_id=doc_id,
                records=records,
                file_path_aliases=(
                    file_label,
                    source_doc.semantic_identifier,
                    doc_id,
                ),
                new_chunk_count=new_chunk_count,
            )
            if counts is not None and counts.old_chunk_cnt > 0:
                already_existed = True

            merged_acls = {
                entry for rec in records for entry in rec.access_control_list
            }
            self._persist_doc_acls_to_db(org_id, doc_id, merged_acls)
            results.append(
                DocumentInsertionRecord(
                    document_id=doc_id,
                    already_existed=already_existed,
                )
            )
        return results

    def index(
        self,
        chunks: Iterable[DocMetadataAwareIndexChunk],
        indexing_metadata: IndexingMetadata,
    ) -> list[DocumentInsertionRecord]:
        chunk_list = list(chunks)
        if not chunk_list:
            return []

        grouped = self._group_chunks_by_org_and_doc(chunk_list)
        acls_to_persist: list[tuple[str, str, set[str]]] = []

        async def _index_all() -> list[DocumentInsertionRecord]:
            results: list[DocumentInsertionRecord] = []
            for (org_id, doc_id), doc_chunks in grouped.items():
                ordered_chunks = sorted(doc_chunks, key=lambda c: c.chunk_id)
                rag = await self._bridge._get_or_create_rag(org_id)

                counts = indexing_metadata.doc_id_to_chunk_cnt_diff.get(doc_id)
                new_chunk_count = counts.new_chunk_cnt if counts is not None else None

                records = [
                    _build_record_from_index_chunk(chunk) for chunk in ordered_chunks
                ]
                source_doc = ordered_chunks[0].source_document
                file_label = (
                    source_doc.get_title_for_document_index()
                    or source_doc.semantic_identifier
                    or doc_id
                )
                combined_text = "\n\n".join(
                    c.content for c in ordered_chunks if c.content
                ).strip()
                if combined_text:
                    await self._bridge.insert_with_gradual_retry(
                        rag,
                        input_text=combined_text,
                        doc_id=doc_id,
                        file_path=file_label,
                    )

                already_existed = self._store_doc_chunks(
                    org_id=org_id,
                    doc_id=doc_id,
                    records=records,
                    file_path_aliases=(
                        file_label,
                        source_doc.semantic_identifier,
                        doc_id,
                    ),
                    new_chunk_count=new_chunk_count,
                )
                if counts is not None and counts.old_chunk_cnt > 0:
                    already_existed = True

                acls_to_persist.append(
                    (
                        org_id,
                        doc_id,
                        {entry for rec in records for entry in rec.access_control_list},
                    )
                )
                results.append(
                    DocumentInsertionRecord(
                        document_id=doc_id,
                        already_existed=already_existed,
                    )
                )
            return results

        insertion_records = _run_coro(_index_all())
        for org_id, doc_id, acl_entries in acls_to_persist:
            self._persist_doc_acls_to_db(org_id, doc_id, acl_entries)
        return insertion_records

    def delete(
        self,
        document_id: str,
        chunk_count: int | None = None,
    ) -> int:
        _ = chunk_count
        return self.delete_documents([document_id])

    def delete_documents(self, document_ids: list[str]) -> int:
        if not document_ids:
            return 0
        org_id = self._resolve_org_id()

        async def _delete_all() -> int:
            rag = await self._bridge._get_or_create_rag(org_id)
            total_deleted = 0
            for doc_id in document_ids:
                removed_chunks = 0
                with self._store_lock:
                    org_docs = self._docs_by_org.get(org_id)
                    if org_docs and doc_id in org_docs:
                        removed_chunks = len(org_docs.pop(doc_id))
                    aliases = self._file_path_to_doc_id_by_org.get(org_id)
                    if aliases:
                        for key in [k for k, v in aliases.items() if v == doc_id]:
                            aliases.pop(key, None)

                adelete = getattr(rag, "adelete_by_doc_id", None)
                if callable(adelete):
                    try:
                        del_res = await _maybe_await(adelete(doc_id))
                        if removed_chunks == 0:
                            status_attr = getattr(del_res, "status", None)
                            if str(status_attr).lower() == "success":
                                removed_chunks = 1
                    except Exception as exc:
                        logger.debug(
                            "LightRAG adelete_by_doc_id skipped for org_id=%s doc_id=%s: %s",
                            org_id,
                            doc_id,
                            exc,
                        )
                total_deleted += removed_chunks
            return total_deleted

        return _run_coro(_delete_all())

    def update(self, update_requests: list[MetadataUpdateRequest]) -> None:
        if not update_requests:
            return
        org_id = self._resolve_org_id()
        acls_to_persist: list[tuple[str, set[str]]] = []
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id)
            if not org_docs:
                return
            for req in update_requests:
                for doc_id in req.document_ids:
                    chunk_map = org_docs.get(doc_id)
                    if not chunk_map:
                        continue
                    if req.access is not None:
                        acls_to_persist.append((doc_id, req.access.to_acl()))
                    for cid, record in list(chunk_map.items()):
                        updates: dict[str, Any] = {}
                        if req.access is not None:
                            updates["access_control_list"] = req.access.to_acl()
                        if req.document_sets is not None:
                            updates["document_sets"] = set(req.document_sets)
                        if req.boost is not None:
                            updates["boost"] = int(req.boost)
                        if req.hidden is not None:
                            updates["hidden"] = req.hidden
                        if req.project_ids is not None:
                            updates["user_project"] = list(req.project_ids)
                        if req.persona_ids is not None:
                            updates["personas"] = list(req.persona_ids)
                        if req.source_types is not None:
                            updates["source_types"] = req.source_types
                            if req.source_types:
                                updates["source_type"] = req.source_types[0]
                        if req.cc_pair_ids is not None:
                            updates["cc_pair_ids"] = list(req.cc_pair_ids)
                        if req.created_at is not None:
                            updates["created_at"] = req.created_at
                        if updates:
                            chunk_map[cid] = record.model_copy(update=updates)

        for doc_id, acl_entries in acls_to_persist:
            self._persist_doc_acls_to_db(org_id, doc_id, acl_entries)

    def id_based_retrieval(
        self,
        chunk_requests: list[DocumentSectionRequest],
        filters: IndexFilters,
        batch_retrieval: bool = False,
    ) -> list[InferenceChunk]:
        _ = batch_retrieval
        org_id = self._resolve_org_id(filters)
        check_inline_acl = self._doc_acl_resolver is None
        results: list[InferenceChunk] = []
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id, {})
            for req in chunk_requests:
                chunk_map = org_docs.get(req.document_id)
                if not chunk_map:
                    continue
                for cid in sorted(chunk_map):
                    if req.min_chunk_ind is not None and cid < req.min_chunk_ind:
                        continue
                    if req.max_chunk_ind is not None and cid > req.max_chunk_ind:
                        continue
                    record = chunk_map[cid]
                    if _record_matches_filters(
                        record, filters, check_acl=check_inline_acl
                    ):
                        results.append(record.to_inference_chunk())
        results = self._apply_acl_resolver(
            org_id=org_id, chunks=results, filters=filters
        )
        _record_retrieval_metric(mode="id", status="success")
        return results

    def leading_chunks_retrieval(
        self,
        filters: IndexFilters,
        max_chunk_index: int,
    ) -> list[InferenceChunk]:
        if not filters.attached_document_ids:
            raise ValueError(
                "attached_document_ids must be set for leading_chunks_retrieval."
            )
        if (
            filters.hierarchy_node_ids
            or filters.document_set
            or filters.forced_document_set
            or filters.persona_id_filter is not None
            or filters.project_id_filter is not None
        ):
            raise ValueError(
                "Only attached_document_ids may be set for leading_chunks_retrieval."
            )

        org_id = self._resolve_org_id(filters)
        check_inline_acl = self._doc_acl_resolver is None
        results: list[InferenceChunk] = []
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id, {})
            for doc_id in filters.attached_document_ids:
                chunk_map = org_docs.get(doc_id)
                if not chunk_map:
                    continue
                for cid in sorted(chunk_map):
                    if 0 <= cid <= max_chunk_index:
                        record = chunk_map[cid]
                        if _record_matches_filters(
                            record, filters, check_acl=check_inline_acl
                        ):
                            results.append(record.to_inference_chunk())
        results = self._apply_acl_resolver(
            org_id=org_id, chunks=results, filters=filters
        )
        _record_retrieval_metric(mode="leading", status="success")
        return results

    @observe_generation("uncode.lightrag_bridge.hybrid_retrieval")
    async def _ahybrid_retrieval(
        self,
        *,
        org_id: str,
        query: str,
        mode: str,
        filters: IndexFilters,
        num_to_retrieve: int,
        include_hidden: bool = False,
    ) -> list[InferenceChunk]:
        from lightrag import QueryParam  # ty: ignore[unresolved-import]

        update_generation(
            input_data={"org_id": org_id, "query": query, "mode": mode},
            metadata={"org_id": org_id, "mode": mode, "top_k": num_to_retrieve},
        )
        try:
            rag = await self._bridge._get_or_create_rag(org_id)
            param = QueryParam(
                mode=mode,
                chunk_top_k=max(1, num_to_retrieve),
                only_need_context=True,
            )
            raw_result = await _maybe_await(rag.aquery_data(query, param=param))
        except Exception as exc:
            _record_retrieval_metric(mode=mode, status="error")
            logger.error(
                "LightRAG retrieval failed for org_id=%s mode=%s: %s",
                org_id,
                mode,
                exc,
            )
            raise OnyxError(
                OnyxErrorCode.INTERNAL_ERROR,
                f"LightRAG retrieval failed: {exc}",
            ) from exc

        raw_chunks, entities, relationships = _extract_lightrag_payload(raw_result)
        entity_names = [
            str(ent["entity_name"])
            for ent in entities
            if isinstance(ent.get("entity_name"), str)
        ]
        extra_graph_meta: dict[str, str | list[str]] = {"lightrag_mode": mode}
        if entity_names:
            extra_graph_meta["lightrag_entities"] = entity_names[:10]
        if relationships:
            extra_graph_meta["lightrag_relationship_count"] = str(len(relationships))

        matched: list[InferenceChunk] = []
        record_acls: dict[str, set[str]] = {}
        check_inline_acl = self._doc_acl_resolver is None
        total_raw = max(len(raw_chunks), 1)
        for idx, raw_chunk in enumerate(raw_chunks):
            record = self._map_lightrag_chunk_to_record(
                org_id=org_id,
                raw_chunk=raw_chunk,
                fallback_idx=idx,
            )
            if not _record_matches_filters(
                record,
                filters,
                include_hidden=include_hidden,
                check_acl=check_inline_acl,
            ):
                continue
            record_acls.setdefault(record.document_id, set()).update(
                record.access_control_list
            )
            raw_score = raw_chunk.get("score")
            score = (
                float(raw_score)
                if isinstance(raw_score, (int, float))
                else round(1.0 - (idx / (total_raw + 1)), 6)
            )
            matched.append(
                record.to_inference_chunk(
                    score=score,
                    extra_metadata=extra_graph_meta,
                )
            )

        matched = self._apply_acl_resolver(
            org_id=org_id,
            chunks=matched,
            filters=filters,
            record_acls=record_acls,
        )
        matched = matched[:num_to_retrieve]

        _record_retrieval_metric(mode=mode, status="success")
        update_generation(output_data={"chunks_returned": len(matched)})
        return matched

    async def ahybrid_retrieval(
        self,
        query: str,
        query_embedding: Embedding,
        final_keywords: list[str] | None,
        query_type: QueryType,
        filters: IndexFilters,
        num_to_retrieve: int,
    ) -> list[InferenceChunk]:
        """Async counterpart to :meth:`hybrid_retrieval` for FastAPI callers."""
        _ = query_embedding
        effective_query = (
            " ".join(final_keywords) if final_keywords and not query.strip() else query
        )
        org_id = self._resolve_org_id(filters)
        mode = "hybrid" if query_type == QueryType.KEYWORD else "mix"
        return await self._ahybrid_retrieval(
            org_id=org_id,
            query=effective_query,
            mode=mode,
            filters=filters,
            num_to_retrieve=max(0, num_to_retrieve),
        )

    def hybrid_retrieval(
        self,
        query: str,
        query_embedding: Embedding,
        final_keywords: list[str] | None,
        query_type: QueryType,
        filters: IndexFilters,
        num_to_retrieve: int,
    ) -> list[InferenceChunk]:
        _ = query_embedding
        effective_query = (
            " ".join(final_keywords) if final_keywords and not query.strip() else query
        )
        org_id = self._resolve_org_id(filters)
        mode = "hybrid" if query_type == QueryType.KEYWORD else "mix"
        return _run_coro(
            self._ahybrid_retrieval(
                org_id=org_id,
                query=effective_query,
                mode=mode,
                filters=filters,
                num_to_retrieve=max(0, num_to_retrieve),
            )
        )

    def keyword_retrieval(
        self,
        query: str,
        filters: IndexFilters,
        num_to_retrieve: int,
        include_hidden: bool = False,
    ) -> list[InferenceChunk]:
        if num_to_retrieve <= 0:
            return []
        org_id = self._resolve_org_id(filters)
        lr_chunks = _run_coro(
            self._ahybrid_retrieval(
                org_id=org_id,
                query=query,
                mode="hybrid",
                filters=filters,
                num_to_retrieve=num_to_retrieve,
                include_hidden=include_hidden,
            )
        )
        if lr_chunks:
            return lr_chunks[:num_to_retrieve]

        query_terms = {t.lower() for t in _TOKEN_RE.findall(query)}
        scored: list[tuple[float, InferenceChunk]] = []
        check_inline_acl = self._doc_acl_resolver is None
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id, {})
            for chunk_map in org_docs.values():
                for record in chunk_map.values():
                    if not _record_matches_filters(
                        record,
                        filters,
                        include_hidden=include_hidden,
                        check_acl=check_inline_acl,
                    ):
                        continue
                    chunk_terms = {t.lower() for t in _TOKEN_RE.findall(record.content)}
                    overlap = len(query_terms & chunk_terms)
                    if query_terms and overlap == 0:
                        continue
                    score = float(overlap) / max(len(query_terms), 1)
                    scored.append((score, record.to_inference_chunk(score=score)))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        filtered = self._apply_acl_resolver(
            org_id=org_id,
            chunks=[chunk for _, chunk in scored],
            filters=filters,
        )
        return filtered[:num_to_retrieve]

    def count_keyword_terms(self, query: str) -> KeywordTermCounts:
        if not query.strip():
            return KeywordTermCounts(total=0, distinct=0)
        filtered_words = strip_stopwords(query)
        text_to_tokenize = " ".join(filtered_words) if filtered_words else query
        tokens = [t.lower() for t in _TOKEN_RE.findall(text_to_tokenize)]
        return KeywordTermCounts(
            total=len(tokens),
            distinct=len(set(tokens)),
        )

    def semantic_retrieval(
        self,
        query_embedding: Embedding,
        filters: IndexFilters,
        num_to_retrieve: int,
    ) -> list[InferenceChunk]:
        if num_to_retrieve <= 0:
            return []
        org_id = self._resolve_org_id(filters)
        query_vec = list(query_embedding)
        scored: list[tuple[float, InferenceChunk]] = []
        check_inline_acl = self._doc_acl_resolver is None
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id, {})
            for chunk_map in org_docs.values():
                for record in chunk_map.values():
                    if not _record_matches_filters(
                        record, filters, check_acl=check_inline_acl
                    ):
                        continue
                    score = (
                        _cosine_similarity(query_vec, record.embedding)
                        if record.embedding is not None
                        else 0.0
                    )
                    scored.append((score, record.to_inference_chunk(score=score)))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        filtered = self._apply_acl_resolver(
            org_id=org_id,
            chunks=[chunk for _, chunk in scored],
            filters=filters,
        )
        _record_retrieval_metric(mode="semantic", status="success")
        return filtered[:num_to_retrieve]

    def random_retrieval(
        self,
        filters: IndexFilters,
        num_to_retrieve: int = 10,
        dirty: bool | None = None,
    ) -> list[InferenceChunk]:
        if num_to_retrieve <= 0:
            return []
        org_id = self._resolve_org_id(filters)
        candidates: list[InferenceChunk] = []
        check_inline_acl = self._doc_acl_resolver is None
        with self._store_lock:
            org_docs = self._docs_by_org.get(org_id, {})
            for chunk_map in org_docs.values():
                for record in chunk_map.values():
                    if dirty is not None and record.dirty != dirty:
                        continue
                    if _record_matches_filters(
                        record, filters, check_acl=check_inline_acl
                    ):
                        candidates.append(record.to_inference_chunk())

        candidates = self._apply_acl_resolver(
            org_id=org_id, chunks=candidates, filters=filters
        )
        _record_retrieval_metric(mode="random", status="success")
        if len(candidates) <= num_to_retrieve:
            return candidates
        return random.sample(candidates, num_to_retrieve)
