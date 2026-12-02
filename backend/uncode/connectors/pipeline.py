"""Top-5 MIT connector ingestion pipeline routing batches into LightRAG."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pydantic
from prometheus_client import Counter
from pydantic import BaseModel, Field

import onyx.connectors.factory as _connector_factory
from onyx.access.models import DocumentAccess, default_public_access
from onyx.configs.constants import DocumentSource
from onyx.connectors.credential_families import to_source_credential_json
from onyx.connectors.credentials_provider import OnyxStaticCredentialsProvider
from onyx.connectors.interfaces import (
    BaseConnector,
    CheckpointedConnector,
    CredentialsConnector,
    LoadConnector,
    PollConnector,
)
from onyx.connectors.models import (
    ConnectorCheckpoint,
    ConnectorFailure,
    Document,
    HierarchyNode,
    ImageSection,
    TabularSection,
    TextSection,
)
from onyx.document_index.interfaces import IndexingMetadata, TenantState
from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.indexing.models import ChunkEmbedding, DocMetadataAwareIndexChunk
from onyx.utils.logger import setup_logger
from shared_configs.configs import MULTI_TENANT
from shared_configs.contextvars import get_current_tenant_id
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex
from uncode.lightrag_bridge.ingestion import (
    LightRAGIngestionBridge,
    _run_coro_sync,
    compute_sha256_doc_id,
    observe_generation,
    update_generation,
)
from uncode.tenancy.rls import validate_org_id

logger = setup_logger()

SUPPORTED_UNCODE_SOURCES: frozenset[DocumentSource] = frozenset(
    {
        DocumentSource.GOOGLE_DRIVE,
        DocumentSource.SLACK,
        DocumentSource.NOTION,
        DocumentSource.CONFLUENCE,
        DocumentSource.FILE,
    }
)

UNCODE_CONNECTOR_DOCS_TOTAL = Counter(
    "uncode_connector_docs_total",
    "Total documents processed by UncodeConnectorPipeline",
    ["source", "status"],
)

identify_connector_class = _connector_factory.identify_connector_class
build_connector_kwargs = _connector_factory.build_connector_kwargs
_ORIGINAL_IDENTIFY_CONNECTOR_CLASS = identify_connector_class
_ORIGINAL_BUILD_CONNECTOR_KWARGS = build_connector_kwargs

_MAX_CHECKPOINT_ITERATIONS = 1000


class ConnectorSyncResult(BaseModel):
    """Structured outcome returned by :class:`UncodeConnectorPipeline`."""

    org_id: str
    source: DocumentSource
    processed_docs: int = 0
    deduplicated_docs: int = 0
    failed_docs: int = 0
    doc_ids: list[str] = Field(default_factory=list)


def validate_supported_source(source: DocumentSource | str) -> DocumentSource:
    """Validate that ``source`` is one of the supported Uncode MIT connectors."""
    if isinstance(source, DocumentSource):
        resolved = source
    elif isinstance(source, str):
        normalized = source.strip().lower()
        try:
            resolved = DocumentSource(normalized)
        except ValueError as exc:
            raise OnyxError(
                OnyxErrorCode.BAD_REQUEST,
                f"Unsupported connector source: {source!r}",
            ) from exc
    else:
        raise OnyxError(
            OnyxErrorCode.BAD_REQUEST,
            f"Unsupported connector source type: {type(source).__name__}",
        )

    if resolved not in SUPPORTED_UNCODE_SOURCES:
        supported_list = ", ".join(sorted(s.value for s in SUPPORTED_UNCODE_SOURCES))
        raise OnyxError(
            OnyxErrorCode.BAD_REQUEST,
            f"Connector source {resolved.value!r} is not supported; expected one of: {supported_list}",
        )
    return resolved


def _record_connector_metric(*, source: DocumentSource, status: str) -> None:
    UNCODE_CONNECTOR_DOCS_TOTAL.labels(source=source.value, status=status).inc()


def _configure_connector_credentials(
    connector: Any,
    *,
    source: DocumentSource,
    org_id: str,
    credentials: dict[str, Any] | None,
) -> None:
    cred_payload = to_source_credential_json(source, dict(credentials or {}))
    if isinstance(connector, CredentialsConnector) or callable(
        getattr(connector, "set_credentials_provider", None)
    ):
        provider = OnyxStaticCredentialsProvider(
            tenant_id=org_id,
            connector_name=source.value,
            credential_json=cred_payload,
        )
        connector.set_credentials_provider(provider)
    elif callable(getattr(connector, "load_credentials", None)):
        connector.load_credentials(cred_payload)


def _instantiate_uncode_connector(
    *,
    source: DocumentSource,
    org_id: str,
    config: dict[str, Any] | None,
    credentials: dict[str, Any] | None,
) -> Any:
    resolve_cls = (
        identify_connector_class
        if identify_connector_class is not _ORIGINAL_IDENTIFY_CONNECTOR_CLASS
        else _connector_factory.identify_connector_class
    )
    resolve_kwargs = (
        build_connector_kwargs
        if build_connector_kwargs is not _ORIGINAL_BUILD_CONNECTOR_KWARGS
        else _connector_factory.build_connector_kwargs
    )
    try:
        connector_class = resolve_cls(source)
        raw_config = dict(config or {})
        kwargs = resolve_kwargs(source, raw_config)
        try:
            connector = connector_class(**kwargs)
        except TypeError:
            connector = connector_class(**raw_config) if raw_config else connector_class()
        _configure_connector_credentials(
            connector,
            source=source,
            org_id=org_id,
            credentials=credentials,
        )
    except OnyxError:
        raise
    except (pydantic.ValidationError, TypeError, ValueError) as exc:
        raise OnyxError(
            OnyxErrorCode.BAD_REQUEST,
            f"Invalid configuration or credentials for connector {source.value}: {exc}",
        ) from exc
    except Exception as exc:
        logger.error(
            "Failed to initialize connector %s for org_id=%s: %s",
            source.value,
            org_id,
            exc,
        )
        raise OnyxError(
            OnyxErrorCode.CONNECTOR_VALIDATION_FAILED,
            f"Failed to initialize connector {source.value}: {exc}",
        ) from exc
    return connector


def _extract_docs_from_items(
    items: Document | HierarchyNode | list[Document | HierarchyNode] | tuple[Document | HierarchyNode, ...],
) -> list[Document]:
    if isinstance(items, Document):
        return [items]
    if isinstance(items, (list, tuple)):
        return [item for item in items if isinstance(item, Document)]
    return []


def _iter_checkpointed_batches(
    connector: Any,
    *,
    start_ts: float,
    end_ts: float,
    batch_size: int = 50,
) -> Iterator[list[Document]]:
    checkpoint = (
        connector.build_dummy_checkpoint()
        if callable(getattr(connector, "build_dummy_checkpoint", None))
        else ConnectorCheckpoint(has_more=False)
    )
    for _ in range(_MAX_CHECKPOINT_ITERATIONS):
        gen = iter(connector.load_from_checkpoint(start_ts, end_ts, checkpoint))
        batch: list[Document] = []
        next_checkpoint: Any = None
        while True:
            try:
                item = next(gen)
            except StopIteration as stop:
                next_checkpoint = stop.value
                break

            if isinstance(item, Document):
                batch.append(item)
            elif isinstance(item, (list, tuple)):
                batch.extend(sub for sub in item if isinstance(sub, Document))
            elif isinstance(item, ConnectorFailure):
                logger.warning(
                    "Connector yielded failure item: %s",
                    item.failure_message,
                )
            elif isinstance(item, HierarchyNode):
                continue

            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

        if next_checkpoint is None or not getattr(next_checkpoint, "has_more", False):
            break
        if next_checkpoint == checkpoint:
            break
        checkpoint = next_checkpoint


def _iter_connector_batches(
    connector: Any,
    *,
    start: float | None = None,
    end: float | None = None,
) -> Iterator[list[Document]]:
    start_ts = float(start) if start is not None else 0.0
    end_ts = float(end) if end is not None else time.time()

    has_checkpointed = isinstance(connector, CheckpointedConnector) or callable(
        getattr(connector, "load_from_checkpoint", None)
    )
    has_poll = isinstance(connector, PollConnector) or callable(
        getattr(connector, "poll_source", None)
    )
    has_load = isinstance(connector, LoadConnector) or callable(
        getattr(connector, "load_from_state", None)
    )

    if has_checkpointed:
        yield from _iter_checkpointed_batches(
            connector,
            start_ts=start_ts,
            end_ts=end_ts,
        )
        return

    if has_poll and (start is not None or end is not None or not has_load):
        for raw_batch in connector.poll_source(start_ts, end_ts):
            docs = _extract_docs_from_items(raw_batch)
            if docs:
                yield docs
        return

    if has_load:
        for raw_batch in connector.load_from_state():
            docs = _extract_docs_from_items(raw_batch)
            if docs:
                yield docs
        return

    raise OnyxError(
        OnyxErrorCode.BAD_REQUEST,
        f"Connector {type(connector).__name__} does not implement Load, Poll, or Checkpointed interface",
    )


def _extract_section_payload(
    doc: Document,
) -> tuple[str, dict[int, str] | None, str | None]:
    parts: list[str] = []
    source_links: dict[int, str] = {}
    first_image_id: str | None = None
    offset = 0

    for section in doc.sections:
        section_text = ""
        if isinstance(section, TextSection):
            section_text = section.text.strip()
        elif isinstance(section, TabularSection):
            try:
                section_text = section.materialize_text().strip()
            except Exception as exc:
                logger.debug(
                    "Unable to materialize tabular section %s for doc %s: %s",
                    section.csv_file_id,
                    doc.id,
                    exc,
                )
                section_text = (section.text or f"[Tabular: {section.csv_file_id}]").strip()
        elif isinstance(section, ImageSection):
            if first_image_id is None:
                first_image_id = section.image_file_id
            section_text = (section.text or f"[Image: {section.image_file_id}]").strip()
        elif section.text:
            section_text = section.text.strip()

        if section.heading and section_text:
            section_text = f"{section.heading}\n{section_text}"
        elif section.heading and not section_text:
            section_text = section.heading.strip()

        if not section_text:
            continue

        if section.link:
            source_links[offset] = section.link
        parts.append(section_text)
        offset += len(section_text) + 2

    title = doc.get_title_for_document_index()
    body = "\n\n".join(parts).strip()
    if title and body and not body.startswith(title):
        combined = f"{title}\n\n{body}"
    else:
        combined = body or title or ""

    return combined, (source_links or None), first_image_id


def _build_document_access(doc: Document) -> DocumentAccess:
    ext = doc.external_access
    if ext is None:
        return default_public_access
    return DocumentAccess.build(
        user_emails=[],
        user_groups=[],
        external_user_emails=list(ext.external_user_emails),
        external_user_group_ids=list(ext.external_user_group_ids),
        is_public=ext.is_public,
    )


def _resolve_local_file_path(doc: Document) -> Path | None:
    raw_path = doc.metadata.get("file_path")
    if isinstance(raw_path, str) and raw_path.strip():
        candidate = Path(raw_path.strip())
        if candidate.is_file():
            return candidate
    return None


def _build_index_chunk(
    *,
    doc: Document,
    scoped_doc_id: str,
    content_sha256: str,
    org_id: str,
    source: DocumentSource,
    text_content: str,
    source_links: dict[int, str] | None,
    image_file_id: str | None,
) -> DocMetadataAwareIndexChunk:
    merged_metadata: dict[str, str | list[str]] = dict(doc.metadata)
    merged_metadata["org_id"] = org_id
    merged_metadata["source_doc_id"] = doc.id
    merged_metadata["content_sha256"] = content_sha256

    scoped_doc = doc.model_copy(
        update={
            "id": scoped_doc_id,
            "source": source,
            "metadata": merged_metadata,
        }
    )
    access = _build_document_access(doc)
    return DocMetadataAwareIndexChunk(
        chunk_id=0,
        blurb=text_content[:200],
        content=text_content,
        source_links=source_links,
        image_file_id=image_file_id,
        section_continuation=False,
        source_document=scoped_doc,
        title_prefix=scoped_doc.get_title_for_document_index() or "",
        metadata_suffix_semantic="",
        metadata_suffix_keyword="",
        contextual_rag_reserved_tokens=0,
        doc_summary="",
        chunk_context="",
        mini_chunk_texts=None,
        large_chunk_id=None,
        large_chunk_reference_ids=[],
        embeddings=ChunkEmbedding(full_embedding=[], mini_chunk_embeddings=[]),
        tenant_id=org_id,
        access=access,
        document_sets=set(),
        user_project=[],
        personas=[],
        boost=0,
        aggregated_chunk_boost_factor=1.0,
        source_types=(source,),
        ancestor_hierarchy_node_ids=[],
        cc_pair_ids=[],
    )


class UncodeConnectorPipeline:
    """Runs Onyx MIT connectors and ingests documents into LightRAG per org."""

    def __init__(
        self,
        *,
        ingestion_bridge: LightRAGIngestionBridge | None = None,
        bridge: LightRAGIngestionBridge | None = None,
        document_index: LightRAGDocumentIndex | None = None,
        index: LightRAGDocumentIndex | None = None,
    ) -> None:
        resolved_bridge = ingestion_bridge or bridge
        resolved_index = document_index or index
        if resolved_bridge is not None:
            self._bridge = resolved_bridge
            self._document_index = resolved_index or LightRAGDocumentIndex(
                ingestion_bridge=resolved_bridge
            )
        elif resolved_index is not None:
            self._document_index = resolved_index
            self._bridge = resolved_index._bridge
        else:
            from uncode.lightrag_bridge.router import get_uncode_document_index

            try:
                shared_index = get_uncode_document_index()
            except Exception:
                shared_index = LightRAGDocumentIndex(
                    tenant_state=TenantState(
                        tenant_id=get_current_tenant_id(),
                        multitenant=MULTI_TENANT,
                    )
                )
            self._document_index = shared_index
            self._bridge = shared_index._bridge

    async def _ingest_single_document(
        self,
        *,
        org_id: str,
        source: DocumentSource,
        doc: Document,
    ) -> tuple[str, bool]:
        extracted_text, source_links, image_file_id = _extract_section_payload(doc)
        local_file_path = _resolve_local_file_path(doc)
        file_label = doc.semantic_identifier or doc.title or doc.id

        ingest_metadata: dict[str, Any] = {
            "source": source.value,
            "source_doc_id": doc.id,
            "semantic_identifier": doc.semantic_identifier,
        }

        if local_file_path is not None and not extracted_text:
            ingest_result = await self._bridge.ingest_file(
                org_id=org_id,
                file_path=local_file_path,
                source_doc_id=doc.id,
                metadata=ingest_metadata,
            )
            index_text = f"[File: {local_file_path.name}]"
        else:
            if not extracted_text:
                raise OnyxError(
                    OnyxErrorCode.INVALID_INPUT,
                    f"Document {doc.id} contains no extractable content",
                )
            ingest_result = await self._bridge.ingest_text(
                org_id=org_id,
                text=extracted_text,
                source_doc_id=doc.id,
                file_path=file_label,
                metadata=ingest_metadata,
            )
            index_text = extracted_text

        if ingest_result.doc_id and ingest_result.content_sha256:
            scoped_doc_id = ingest_result.doc_id
            content_sha256 = ingest_result.content_sha256
        else:
            fallback_content: bytes | str = (
                await asyncio.to_thread(local_file_path.read_bytes)
                if local_file_path is not None and not extracted_text
                else index_text
            )
            expected_doc_id, expected_sha = compute_sha256_doc_id(
                org_id,
                fallback_content,
                source_key=doc.id,
            )
            scoped_doc_id = ingest_result.doc_id or expected_doc_id
            content_sha256 = ingest_result.content_sha256 or expected_sha

        register_chunks_metadata = getattr(
            self._document_index, "register_chunks_metadata", None
        )
        if callable(register_chunks_metadata) or not ingest_result.deduplicated:
            index_chunk = _build_index_chunk(
                doc=doc,
                scoped_doc_id=scoped_doc_id,
                content_sha256=content_sha256,
                org_id=org_id,
                source=source,
                text_content=index_text,
                source_links=source_links,
                image_file_id=image_file_id,
            )
            indexing_metadata = IndexingMetadata(
                doc_id_to_chunk_cnt_diff={
                    scoped_doc_id: IndexingMetadata.ChunkCounts(
                        old_chunk_cnt=1 if ingest_result.deduplicated else 0,
                        new_chunk_cnt=1,
                    )
                }
            )
            if callable(register_chunks_metadata):
                await asyncio.to_thread(
                    register_chunks_metadata,
                    [index_chunk],
                    indexing_metadata,
                )
            else:
                await asyncio.to_thread(
                    self._document_index.index,
                    [index_chunk],
                    indexing_metadata,
                )

        return scoped_doc_id, ingest_result.deduplicated

    @observe_generation("uncode.connectors.sync")
    async def sync_async(
        self,
        org_id: str,
        source: DocumentSource | str,
        *,
        config: dict[str, Any] | None = None,
        connector_specific_config: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
        connector: BaseConnector | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> ConnectorSyncResult:
        """Execute a tenant-scoped connector sync asynchronously."""
        validated_org_id = validate_org_id(org_id)
        resolved_source = validate_supported_source(source)
        effective_config = (
            connector_specific_config if connector_specific_config is not None else config
        )

        update_generation(
            input_data={
                "org_id": validated_org_id,
                "source": resolved_source.value,
            },
            metadata={
                "org_id": validated_org_id,
                "source": resolved_source.value,
            },
        )

        active_connector = connector or _instantiate_uncode_connector(
            source=resolved_source,
            org_id=validated_org_id,
            config=effective_config,
            credentials=credentials,
        )

        processed_docs = 0
        deduplicated_docs = 0
        failed_docs = 0
        doc_ids: list[str] = []

        batches = await asyncio.to_thread(
            lambda: list(
                _iter_connector_batches(
                    active_connector,
                    start=start,
                    end=end,
                )
            )
        )

        for batch in batches:
            for doc in batch:
                try:
                    scoped_doc_id, was_deduplicated = await self._ingest_single_document(
                        org_id=validated_org_id,
                        source=resolved_source,
                        doc=doc,
                    )
                    doc_ids.append(scoped_doc_id)
                    if was_deduplicated:
                        deduplicated_docs += 1
                        _record_connector_metric(
                            source=resolved_source, status="deduplicated"
                        )
                    else:
                        processed_docs += 1
                        _record_connector_metric(
                            source=resolved_source, status="processed"
                        )
                except Exception as exc:
                    failed_docs += 1
                    _record_connector_metric(source=resolved_source, status="failed")
                    logger.warning(
                        "Failed to ingest connector doc org_id=%s source=%s doc_id=%s: %s",
                        validated_org_id,
                        resolved_source.value,
                        doc.id,
                        exc,
                    )

        result = ConnectorSyncResult(
            org_id=validated_org_id,
            source=resolved_source,
            processed_docs=processed_docs,
            deduplicated_docs=deduplicated_docs,
            failed_docs=failed_docs,
            doc_ids=doc_ids,
        )
        update_generation(output_data=result.model_dump(mode="json"))
        logger.info(
            "Connector sync completed org_id=%s source=%s processed=%s deduplicated=%s failed=%s",
            validated_org_id,
            resolved_source.value,
            processed_docs,
            deduplicated_docs,
            failed_docs,
        )
        return result

    def sync(
        self,
        org_id: str,
        source: DocumentSource | str,
        *,
        config: dict[str, Any] | None = None,
        connector_specific_config: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
        connector: BaseConnector | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> ConnectorSyncResult:
        """Synchronous entrypoint for Celery workers and sync callers."""
        return _run_coro_sync(
            self.sync_async(
                org_id=org_id,
                source=source,
                config=config,
                connector_specific_config=connector_specific_config,
                credentials=credentials,
                connector=connector,
                start=start,
                end=end,
            )
        )

    def run(
        self,
        org_id: str,
        source: DocumentSource | str,
        *,
        config: dict[str, Any] | None = None,
        connector_specific_config: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
        connector: BaseConnector | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> ConnectorSyncResult:
        """Alias for :meth:`sync`."""
        return self.sync(
            org_id=org_id,
            source=source,
            config=config,
            connector_specific_config=connector_specific_config,
            credentials=credentials,
            connector=connector,
            start=start,
            end=end,
        )

    async def arun(
        self,
        org_id: str,
        source: DocumentSource | str,
        *,
        config: dict[str, Any] | None = None,
        connector_specific_config: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
        connector: BaseConnector | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> ConnectorSyncResult:
        """Alias for :meth:`sync_async`."""
        return await self.sync_async(
            org_id=org_id,
            source=source,
            config=config,
            connector_specific_config=connector_specific_config,
            credentials=credentials,
            connector=connector,
            start=start,
            end=end,
        )

    def sync_source(
        self,
        org_id: str,
        source: DocumentSource | str,
        *,
        config: dict[str, Any] | None = None,
        connector_specific_config: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
        connector: BaseConnector | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> ConnectorSyncResult:
        """Alias for :meth:`sync`."""
        return self.sync(
            org_id=org_id,
            source=source,
            config=config,
            connector_specific_config=connector_specific_config,
            credentials=credentials,
            connector=connector,
            start=start,
            end=end,
        )
