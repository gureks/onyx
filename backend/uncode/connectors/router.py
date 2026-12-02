"""FastAPI router for managing and triggering Uncode MIT connector syncs."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any
from uuid import uuid4

from celery.backends.base import DisabledBackend
from celery.result import AsyncResult
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from onyx.configs.constants import OnyxCeleryQueues
from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.redis.redis_pool import get_raw_redis_client
from onyx.utils.logger import setup_logger
from shared_configs.configs import POSTGRES_DEFAULT_SCHEMA
from uncode.auth.jwt_verifier import UncodePrincipal
from uncode.connectors.pipeline import (
    SUPPORTED_UNCODE_SOURCES,
    ConnectorSyncResult,
    UncodeConnectorPipeline,
    validate_supported_source,
)
from uncode.connectors.tasks import (
    UNCODE_CONNECTOR_TASK_EXPIRES,
    ingest_connector_batch_task,
)
from uncode.rbac.roles import UncodePermission, require_uncode_permission
from uncode.tenancy.rls import validate_org_id

logger = setup_logger()

router = APIRouter(prefix="/uncode/connectors", tags=["uncode-connectors"])

_require_read_docs = require_uncode_permission(UncodePermission.READ_DOCS)
_require_manage_connectors = require_uncode_permission(
    UncodePermission.MANAGE_CONNECTORS
)

_MAX_TRACKED_TASK_ORGS = 10_000
_TASK_ORG_CACHE: OrderedDict[str, str] = OrderedDict()
_TASK_ORG_LOCK = threading.Lock()
_TASK_ORG_REDIS_PREFIX = "uncode:connector_task_org:"
_TASK_ORG_REDIS_TTL_SECONDS = 86400


def _record_task_org(task_id: str, org_id: str) -> None:
    if not task_id:
        return
    with _TASK_ORG_LOCK:
        _TASK_ORG_CACHE[task_id] = org_id
        _TASK_ORG_CACHE.move_to_end(task_id)
        while len(_TASK_ORG_CACHE) > _MAX_TRACKED_TASK_ORGS:
            _TASK_ORG_CACHE.popitem(last=False)

    try:
        redis_client = get_raw_redis_client()
        redis_client.set(
            f"{_TASK_ORG_REDIS_PREFIX}{task_id}",
            org_id,
            ex=_TASK_ORG_REDIS_TTL_SECONDS,
        )
    except Exception as exc:
        logger.debug(
            "Unable to persist connector task_id=%s org mapping to Redis: %s",
            task_id,
            exc,
        )


def _lookup_recorded_task_org(task_id: str) -> str | None:
    with _TASK_ORG_LOCK:
        cached = _TASK_ORG_CACHE.get(task_id)
        if cached is not None:
            _TASK_ORG_CACHE.move_to_end(task_id)
            return cached

    try:
        redis_client = get_raw_redis_client()
        raw_val = redis_client.get(f"{_TASK_ORG_REDIS_PREFIX}{task_id}")
        if raw_val is None:
            return None
        resolved = (
            raw_val.decode("utf-8", errors="ignore")
            if isinstance(raw_val, (bytes, bytearray))
            else str(raw_val)
        )
        if resolved:
            with _TASK_ORG_LOCK:
                _TASK_ORG_CACHE[task_id] = resolved
                _TASK_ORG_CACHE.move_to_end(task_id)
                while len(_TASK_ORG_CACHE) > _MAX_TRACKED_TASK_ORGS:
                    _TASK_ORG_CACHE.popitem(last=False)
            return resolved
    except Exception as exc:
        logger.debug(
            "Unable to read connector task_id=%s org mapping from Redis: %s",
            task_id,
            exc,
        )
    return None


def _resolve_task_org_id(
    task_id: str,
    async_result: Any,
    raw_result: Any,
) -> str | None:
    if isinstance(raw_result, dict) and raw_result.get("org_id") is not None:
        return str(raw_result["org_id"])

    kwargs = getattr(async_result, "kwargs", None)
    if isinstance(kwargs, dict) and kwargs.get("org_id") is not None:
        return str(kwargs["org_id"])

    request_obj = getattr(async_result, "request", None)
    req_kwargs = (
        getattr(request_obj, "kwargs", None) if request_obj is not None else None
    )
    if isinstance(req_kwargs, dict) and req_kwargs.get("org_id") is not None:
        return str(req_kwargs["org_id"])

    return _lookup_recorded_task_org(task_id)


def _sanitize_task_error(raw_result: Any) -> str:
    """Return a concise, stack-trace-free error summary for an owned failed task."""
    if isinstance(raw_result, BaseException):
        exc_name = type(raw_result).__name__
        raw_str = str(raw_result).strip()
        first_line = raw_str.splitlines()[0].strip() if raw_str else ""
        if len(first_line) > 200:
            first_line = first_line[:197] + "..."
        return f"{exc_name}: {first_line}" if first_line else exc_name

    raw_text = str(raw_result).strip()
    if not raw_text:
        return "Connector sync failed."
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if "Traceback (most recent call last):" in raw_text and lines:
        concise = lines[-1]
    else:
        concise = lines[0] if lines else "Connector sync failed."
    if len(concise) > 200:
        concise = concise[:197] + "..."
    return concise


class SupportedConnectorsResponse(BaseModel):
    """Response listing the supported Uncode MIT connector sources."""

    org_id: str
    sources: list[str]


class ConnectorSyncRequest(BaseModel):
    """Request payload for ``POST /uncode/connectors/sync``."""

    source: str
    config: dict[str, Any] = Field(default_factory=dict)
    connector_specific_config: dict[str, Any] | None = None
    credentials: dict[str, Any] = Field(default_factory=dict)
    start_timestamp: float | None = None
    end_timestamp: float | None = None
    run_sync: bool = False


class ConnectorSyncEnqueueResponse(BaseModel):
    """Response returned when a connector sync is enqueued or run inline."""

    task_id: str
    org_id: str
    source: str
    status: str
    result: ConnectorSyncResult | None = None


class ConnectorSyncStatusResponse(BaseModel):
    """Celery task status response for ``GET /uncode/connectors/status/{task_id}``."""

    task_id: str
    org_id: str
    status: str
    ready: bool
    successful: bool | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


def get_uncode_connector_pipeline() -> UncodeConnectorPipeline:
    """Dependency returning the UncodeConnectorPipeline instance."""
    return UncodeConnectorPipeline()


@router.get("")
async def list_supported_connectors(
    principal: UncodePrincipal = Depends(_require_read_docs),
) -> SupportedConnectorsResponse:
    """List the Top-5 MIT connector sources enabled for Uncode."""
    org_id = validate_org_id(principal.org_id)
    return SupportedConnectorsResponse(
        org_id=org_id,
        sources=sorted(source.value for source in SUPPORTED_UNCODE_SOURCES),
    )


@router.post("/sync")
async def trigger_connector_sync(
    request: ConnectorSyncRequest,
    principal: UncodePrincipal = Depends(_require_manage_connectors),
    pipeline: UncodeConnectorPipeline = Depends(get_uncode_connector_pipeline),
) -> ConnectorSyncEnqueueResponse:
    """Validate source & org, then enqueue Celery sync (or execute inline when run_sync=True)."""
    org_id = validate_org_id(principal.org_id)
    validated_source = validate_supported_source(request.source)
    effective_config = (
        request.connector_specific_config
        if request.connector_specific_config is not None
        else request.config
    )

    if request.run_sync:
        sync_result = await pipeline.sync_async(
            org_id=org_id,
            source=validated_source,
            config=effective_config,
            credentials=request.credentials,
            start=request.start_timestamp,
            end=request.end_timestamp,
        )
        return ConnectorSyncEnqueueResponse(
            task_id=f"sync-{uuid4().hex}",
            org_id=org_id,
            source=validated_source.value,
            status="SUCCESS",
            result=sync_result,
        )

    async_result = ingest_connector_batch_task.apply_async(
        kwargs={
            "org_id": org_id,
            "source": validated_source.value,
            "config": effective_config,
            "credentials": request.credentials,
            "start_timestamp": request.start_timestamp,
            "end_timestamp": request.end_timestamp,
            "tenant_id": POSTGRES_DEFAULT_SCHEMA,
        },
        queue=OnyxCeleryQueues.PRIMARY,
        expires=UNCODE_CONNECTOR_TASK_EXPIRES,
    )
    task_id = str(async_result.id)
    _record_task_org(task_id, org_id)
    return ConnectorSyncEnqueueResponse(
        task_id=task_id,
        org_id=org_id,
        source=validated_source.value,
        status=str(getattr(async_result, "status", "PENDING")),
    )


@router.get("/status/{task_id}")
async def get_connector_sync_status(
    task_id: str,
    principal: UncodePrincipal = Depends(_require_manage_connectors),
) -> ConnectorSyncStatusResponse:
    """Inspect Celery task execution state scoped to the authenticated organization."""
    org_id = validate_org_id(principal.org_id)
    clean_task_id = task_id.strip()
    if not clean_task_id:
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            "task_id must not be empty.",
        )

    async_result = AsyncResult(clean_task_id)
    backend = getattr(async_result, "backend", None)
    if isinstance(backend, DisabledBackend):
        task_org_id = _resolve_task_org_id(clean_task_id, async_result, None)
        if task_org_id is not None and str(task_org_id) != org_id:
            raise OnyxError(
                OnyxErrorCode.UNAUTHORIZED,
                "Connector task does not belong to the authenticated organization.",
            )
        return ConnectorSyncStatusResponse(
            task_id=clean_task_id,
            org_id=org_id,
            status="PENDING",
            ready=False,
        )

    try:
        state = str(async_result.state or "PENDING")
        is_ready = bool(async_result.ready())
    except (AttributeError, NotImplementedError):
        task_org_id = _resolve_task_org_id(clean_task_id, async_result, None)
        if task_org_id is not None and str(task_org_id) != org_id:
            raise OnyxError(
                OnyxErrorCode.UNAUTHORIZED,
                "Connector task does not belong to the authenticated organization.",
            )
        return ConnectorSyncStatusResponse(
            task_id=clean_task_id,
            org_id=org_id,
            status="PENDING",
            ready=False,
        )

    raw_result: Any = None
    successful: bool | None = None
    if is_ready:
        successful = bool(async_result.successful())
        try:
            raw_result = async_result.result
        except Exception as exc:
            raw_result = exc
    else:
        try:
            maybe_result = getattr(async_result, "result", None)
            if isinstance(maybe_result, dict):
                raw_result = maybe_result
        except Exception:
            raw_result = None

    task_org_id = _resolve_task_org_id(clean_task_id, async_result, raw_result)
    if task_org_id is not None and str(task_org_id) != org_id:
        raise OnyxError(
            OnyxErrorCode.UNAUTHORIZED,
            "Connector task does not belong to the authenticated organization.",
        )

    result_payload: dict[str, Any] | None = None
    error_message: str | None = None

    if is_ready:
        if successful and isinstance(raw_result, dict):
            if task_org_id is not None:
                result_payload = raw_result
        elif not successful:
            if task_org_id is None:
                error_message = "Connector sync failed."
            elif raw_result is not None:
                error_message = _sanitize_task_error(raw_result)
            else:
                error_message = "Connector sync failed."

    return ConnectorSyncStatusResponse(
        task_id=clean_task_id,
        org_id=org_id,
        status=state,
        ready=is_ready,
        successful=successful,
        result=result_payload,
        error=error_message,
    )
