"""Celery tasks for Uncode MIT connector ingestion."""

from __future__ import annotations

from typing import Any

from celery import shared_task

from onyx.background.celery.apps.app_base import TenantAwareTask
from onyx.utils.logger import setup_logger
from uncode.connectors.pipeline import UncodeConnectorPipeline
from uncode.tenancy.rls import CURRENT_UNCODE_ORG_ID_CONTEXTVAR, validate_org_id

logger = setup_logger()

UNCODE_CONNECTOR_INGEST_TASK_NAME = "uncode.connectors.ingest_batch"
UNCODE_CONNECTOR_TASK_EXPIRES = 3600


@shared_task(
    name=UNCODE_CONNECTOR_INGEST_TASK_NAME,
    base=TenantAwareTask,
    soft_time_limit=1800,
    time_limit=3600,
)
def ingest_connector_batch_task(
    org_id: str,
    source: str,
    config: dict[str, Any] | None = None,
    credentials: dict[str, Any] | None = None,
    connector_specific_config: dict[str, Any] | None = None,
    start_timestamp: float | None = None,
    end_timestamp: float | None = None,
    tenant_id: str | None = None,  # noqa: ARG001 - consumed by TenantAwareTask
) -> dict[str, Any]:
    """Run an Uncode MIT connector batch sync inside a Celery worker."""
    validated_org_id = validate_org_id(org_id)
    effective_config = (
        connector_specific_config if connector_specific_config is not None else config
    )
    token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set(validated_org_id)
    try:
        logger.info(
            "Starting Celery connector ingestion org_id=%s source=%s",
            validated_org_id,
            source,
        )
        pipeline = UncodeConnectorPipeline()
        result = pipeline.sync(
            org_id=validated_org_id,
            source=source,
            config=effective_config,
            credentials=credentials,
            start=start_timestamp,
            end=end_timestamp,
        )
        payload = result.model_dump(mode="json")
        payload["org_id"] = validated_org_id
        return payload
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)


UNCODE_LIGHTRAG_RECONCILE_TASK_NAME = "uncode.lightrag.reconcile_failed_docs"


@shared_task(
    name=UNCODE_LIGHTRAG_RECONCILE_TASK_NAME,
    base=TenantAwareTask,
    soft_time_limit=1200,
    time_limit=1800,
)
def reconcile_failed_lightrag_docs_task(
    batch_limit: int = 5,
    tenant_id: str | None = None,  # noqa: ARG001 - consumed by TenantAwareTask
) -> dict[str, int]:
    """Periodically check failed LightRAG doc_status rows and retry gradually."""
    from sqlalchemy import text

    from onyx.db.engine.sql_engine import get_session_with_current_tenant
    from onyx.document_index.factory import get_shared_lightrag_document_index
    from uncode.lightrag_bridge.ingestion import _run_coro_sync
    from uncode.tenancy.rls import set_transaction_tenant

    checked = 0
    recovered = 0
    still_failed = 0

    with get_session_with_current_tenant() as db:
        rows = db.execute(
            text(
                """
                SELECT s.workspace, s.id, COALESCE(s.file_path, f.doc_name, s.id), f.content
                FROM lightrag_doc_status s
                JOIN lightrag_doc_full f
                  ON f.workspace = s.workspace AND f.id = s.id
                WHERE s.status = 'failed'
                  AND f.content IS NOT NULL
                  AND length(trim(f.content)) > 0
                ORDER BY s.updated_at ASC
                LIMIT :batch_limit
                """
            ),
            {"batch_limit": max(1, batch_limit)},
        ).fetchall()

    if not rows:
        return {"checked": 0, "recovered": 0, "still_failed": 0}

    bridge = get_shared_lightrag_document_index()._bridge
    for workspace, doc_id, file_path, content in rows:
        checked += 1
        try:
            validated_org = validate_org_id(str(workspace))
            with get_session_with_current_tenant() as db:
                set_transaction_tenant(db, validated_org)
                db.execute(
                    text(
                        """
                        DELETE FROM lightrag_doc_status
                        WHERE workspace = :ws AND id = :doc_id AND status = 'failed'
                        """
                    ),
                    {"ws": validated_org, "doc_id": str(doc_id)},
                )
                db.commit()

            async def _retry_one(
                org: str = validated_org,
                did: str = str(doc_id),
                fpath: str = str(file_path),
                body: str = str(content),
            ) -> None:
                rag = await bridge._get_or_create_rag(org)
                await bridge.insert_with_gradual_retry(
                    rag,
                    input_text=body,
                    doc_id=did,
                    file_path=fpath,
                    max_retries=1,
                    base_delay_seconds=2.0,
                )

            _run_coro_sync(_retry_one())
            recovered += 1
        except Exception as exc:
            still_failed += 1
            logger.warning(
                "LightRAG reconcile retry failed for workspace=%s doc_id=%s: %s",
                workspace,
                doc_id,
                exc,
            )

    logger.info(
        "LightRAG reconcile finished: checked=%d recovered=%d still_failed=%d",
        checked,
        recovered,
        still_failed,
    )
    return {
        "checked": checked,
        "recovered": recovered,
        "still_failed": still_failed,
    }
