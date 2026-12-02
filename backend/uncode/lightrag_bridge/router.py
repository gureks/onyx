"""FastAPI query router exposing tenant- and ACL-scoped LightRAG retrieval."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from onyx.configs.constants import DocumentSource
from onyx.context.search.enums import QueryType
from onyx.context.search.models import IndexFilters, InferenceChunk
from onyx.db.engine.sql_engine import get_session
from onyx.document_index.factory import get_shared_lightrag_document_index
from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.utils.logger import setup_logger
from uncode.auth.jwt_verifier import UncodePrincipal
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex
from uncode.rbac.acl import (
    build_user_acl_principals,
    filter_chunks_by_acl,
    get_document_acls_for_org,
)
from uncode.rbac.roles import UncodePermission, require_uncode_permission

logger = setup_logger()

router = APIRouter(prefix="/uncode/query", tags=["uncode-query"])

_require_read_docs = require_uncode_permission(UncodePermission.READ_DOCS)


def get_document_index() -> LightRAGDocumentIndex:
    """Return the process-shared LightRAGDocumentIndex instance."""
    return get_shared_lightrag_document_index()


get_uncode_document_index = get_document_index


class UncodeQueryRequest(BaseModel):
    """Query payload for ``POST /uncode/query``."""

    query: str
    mode: Literal["mix", "hybrid"] = "mix"
    query_type: QueryType | None = None
    top_k: int = Field(default=10, ge=1, le=100)
    source_type: list[DocumentSource] | None = None
    document_set: list[str] | None = None


class UncodeQueryResponse(BaseModel):
    """Tenant-scoped retrieval response containing matched Onyx InferenceChunks."""

    org_id: str
    mode: str
    chunks: list[InferenceChunk]


def _extract_verified_groups(principal: UncodePrincipal) -> tuple[str, ...]:
    raw_groups = principal.claims.get("groups")
    if isinstance(raw_groups, (list, tuple, set)):
        return tuple(str(item) for item in raw_groups if isinstance(item, str) and item)
    return ()


def _resolve_doc_acls_for_query(
    *,
    db_session: Session,
    org_id: str,
    chunks: list[InferenceChunk],
    document_index: LightRAGDocumentIndex,
) -> dict[str, set[str]]:
    doc_ids = list(dict.fromkeys(chunk.document_id for chunk in chunks))
    if not doc_ids:
        return {}
    in_mem_acls = document_index.get_in_memory_acls(org_id, doc_ids)
    if not isinstance(db_session, Session):
        return in_mem_acls
    try:
        db_acls = get_document_acls_for_org(db_session, org_id, doc_ids)
    except SQLAlchemyError as exc:
        logger.debug(
            "UncodeDocumentAccess table unavailable during query ACL lookup; "
            "falling back to index record ACLs: %s",
            exc,
        )
        return in_mem_acls
    return {**in_mem_acls, **db_acls}


@router.post("")
async def query_uncode_documents(
    request: UncodeQueryRequest,
    principal: UncodePrincipal = Depends(_require_read_docs),
    db_session: Session = Depends(get_session),
    document_index: LightRAGDocumentIndex = Depends(get_document_index),
) -> UncodeQueryResponse:
    """Execute tenant- and ACL-scoped LightRAG hybrid retrieval."""
    if not request.query.strip():
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            "Query must not be empty.",
        )

    effective_query_type = (
        request.query_type
        if request.query_type is not None
        else (QueryType.KEYWORD if request.mode == "hybrid" else QueryType.SEMANTIC)
    )
    effective_mode = "hybrid" if effective_query_type == QueryType.KEYWORD else "mix"

    claim_groups = _extract_verified_groups(principal)
    acl_principals = sorted(build_user_acl_principals(principal, groups=claim_groups))

    filters = IndexFilters(
        access_control_list=acl_principals,
        tenant_id=principal.org_id,
        source_type=request.source_type,
        document_set=request.document_set,
    )

    chunks = await document_index.ahybrid_retrieval(
        query=request.query,
        query_embedding=[],
        final_keywords=None,
        query_type=effective_query_type,
        filters=filters,
        num_to_retrieve=request.top_k,
    )
    doc_acls = await asyncio.to_thread(
        _resolve_doc_acls_for_query,
        db_session=db_session,
        org_id=principal.org_id,
        chunks=chunks,
        document_index=document_index,
    )
    filtered_chunks = filter_chunks_by_acl(chunks, filters, doc_acls)
    return UncodeQueryResponse(
        org_id=principal.org_id,
        mode=effective_mode,
        chunks=filtered_chunks,
    )
