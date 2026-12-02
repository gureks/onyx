"""In-process LightRAG + RAG-Anything bridge for Uncode."""

from uncode.lightrag_bridge.ingestion import (
    MULTIMODAL_EXTENSIONS,
    UNCODE_INGESTION_DOCS_TOTAL,
    IngestionResult,
    LightRAGIngestionBridge,
    compute_sha256_doc_id,
)

__all__ = [
    "IngestionResult",
    "LightRAGIngestionBridge",
    "MULTIMODAL_EXTENSIONS",
    "UNCODE_INGESTION_DOCS_TOTAL",
    "compute_sha256_doc_id",
]
