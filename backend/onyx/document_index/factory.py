import os
import threading

from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex
from uncode.rbac.acl import get_document_acls_for_org
from uncode.tenancy.rls import (
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR,
    set_transaction_tenant,
)

import onyx.db.engine.sql_engine as sql_engine_mod
from onyx.configs.app_configs import DISABLE_VECTOR_DB
from onyx.db.models import SearchSettings
from onyx.document_index.disabled import DisabledDocumentIndex
from onyx.document_index.interfaces import DocumentIndex, TenantState
from onyx.document_index.opensearch.opensearch_document_index import (
    OpenSearchDocumentIndex,
    OpenSearchIndexPair,
)
from onyx.indexing.models import IndexingSetting
from shared_configs.configs import MULTI_TENANT
from shared_configs.contextvars import get_current_tenant_id

_INITIAL_UNCODE_USE_LIGHTRAG_INDEX: bool = (
    os.environ.get("UNCODE_USE_LIGHTRAG_INDEX", "true").lower() == "true"
)
UNCODE_USE_LIGHTRAG_INDEX: bool = _INITIAL_UNCODE_USE_LIGHTRAG_INDEX

_SHARED_LIGHTRAG_LOCK = threading.Lock()
_SHARED_LIGHTRAG_DOCUMENT_INDEX: dict[tuple[str, bool], LightRAGDocumentIndex] = {}


def is_uncode_lightrag_index_enabled() -> bool:
    """Resolve whether LightRAGDocumentIndex replaces OpenSearch."""
    if UNCODE_USE_LIGHTRAG_INDEX != _INITIAL_UNCODE_USE_LIGHTRAG_INDEX:
        return UNCODE_USE_LIGHTRAG_INDEX
    env_val = os.environ.get("UNCODE_USE_LIGHTRAG_INDEX")
    if env_val is not None:
        return env_val.lower() == "true"
    return UNCODE_USE_LIGHTRAG_INDEX


def _build_tenant_state() -> TenantState:
    return TenantState(tenant_id=get_current_tenant_id(), multitenant=MULTI_TENANT)


def _resolve_doc_acls_from_db(
    org_id: str,
    doc_ids: list[str],
) -> dict[str, set[str]]:
    if not doc_ids:
        return {}
    token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set(org_id)
    try:
        with sql_engine_mod.get_session_with_current_tenant() as db:
            set_transaction_tenant(db, org_id)
            return get_document_acls_for_org(db, org_id, doc_ids)
    except RuntimeError as exc:
        if str(exc).startswith("Engine not initialized"):
            return {}
        raise
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)


def build_opensearch_document_index(
    search_settings: SearchSettings,
) -> OpenSearchDocumentIndex:
    """A single OpenSearch index handle for one search settings.

    The reindex port needs the lone index (to scan a PIT / call index_raw_chunks),
    not the primary+secondary pair `get_default_document_index` returns. Shared
    with `get_default_document_index` so the construction lives in one place.
    """
    indexing_setting = IndexingSetting.from_db_model(search_settings)
    return OpenSearchDocumentIndex(
        tenant_state=_build_tenant_state(),
        index_name=search_settings.index_name,
        embedding_dim=indexing_setting.final_embedding_dim,
        vector_quantization=indexing_setting.vector_quantization,
    )


def get_shared_lightrag_document_index(
    tenant_state: TenantState | None = None,
) -> LightRAGDocumentIndex:
    """Return the process-shared LightRAGDocumentIndex instance for the active tenant."""
    resolved_tenant = tenant_state or _build_tenant_state()
    cache_key = (resolved_tenant.tenant_id, resolved_tenant.multitenant)
    with _SHARED_LIGHTRAG_LOCK:
        cached = _SHARED_LIGHTRAG_DOCUMENT_INDEX.get(cache_key)
        if cached is None:
            cached = LightRAGDocumentIndex(
                tenant_state=resolved_tenant,
                doc_acl_resolver=_resolve_doc_acls_from_db,
            )
            _SHARED_LIGHTRAG_DOCUMENT_INDEX[cache_key] = cached
        return cached


def get_default_document_index(
    search_settings: SearchSettings,
    secondary_search_settings: SearchSettings | None,
    *,
    primary_backfill_in_progress: bool = False,
) -> DocumentIndex:
    """Gets the document index for retrieval and indexing.

    Returns ``LightRAGDocumentIndex`` when ``UNCODE_USE_LIGHTRAG_INDEX`` is true
    (unless ``DISABLE_VECTOR_DB`` is true). Otherwise returns the primary+secondary
    OpenSearch pair, with secondary None when no second search settings exist.

    ``primary_backfill_in_progress`` marks the primary as an INSTANT
    reindex-port target still backfilling (see OpenSearchIndexPair.update).
    """
    if DISABLE_VECTOR_DB:
        return DisabledDocumentIndex()

    if is_uncode_lightrag_index_enabled():
        return get_shared_lightrag_document_index()

    primary = build_opensearch_document_index(search_settings)
    if secondary_search_settings is None:
        return OpenSearchIndexPair(
            primary=primary,
            secondary=None,
            primary_backfill_in_progress=primary_backfill_in_progress,
        )
    secondary_indexing_setting = IndexingSetting.from_db_model(
        secondary_search_settings
    )
    secondary = build_opensearch_document_index(secondary_search_settings)
    return OpenSearchIndexPair(
        primary=primary,
        secondary=secondary,
        secondary_embedding_dim=secondary_indexing_setting.final_embedding_dim,
        primary_backfill_in_progress=primary_backfill_in_progress,
    )
