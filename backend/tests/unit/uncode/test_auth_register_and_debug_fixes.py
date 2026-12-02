"""Unit tests for P0-P2 live QA & code-review debugging fixes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from alembic.config import Config
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi.exceptions import RequestValidationError
from sqlalchemy.engine import Connection, make_url
from starlette.requests import Request
from uncode.lightrag_bridge import router as query_router_mod
from uncode.lightrag_bridge.document_index import LightRAGDocumentIndex

from onyx import setup as setup_mod
from onyx.db import swap_index as swap_index_mod
from onyx.db.engine import async_sql_engine as async_sql_engine_mod
from onyx.db.engine.shard_registry import ShardSpec
from onyx.db.engine.sql_engine import ASYNC_DB_API, SYNC_DB_API, build_connection_string
from onyx.db.enums import IndexModelStatus, SwitchoverType, VectorQuantization
from onyx.db.models import SearchSettings
from onyx.document_index import factory as factory_mod
from onyx.main import validation_exception_handler

_BACKEND_DIR = Path(__file__).resolve().parents[3]
_MIGRATION_PATH = (
    _BACKEND_DIR / "alembic" / "versions" / "u0004_uncode_fix_user_trigger.py"
)


def _load_u0004_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "u0004_uncode_fix_user_trigger", _MIGRATION_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_search_settings(
    *,
    settings_id: int = 2,
    status: IndexModelStatus = IndexModelStatus.FUTURE,
    index_name: str = "uncode_future_idx",
) -> SearchSettings:
    return SearchSettings(
        id=settings_id,
        model_name="text-embedding-004",
        model_dim=768,
        normalize=True,
        status=status,
        index_name=index_name,
        switchover_type=SwitchoverType.INSTANT,
        multipass_indexing=False,
        vector_quantization=VectorQuantization.NONE,
        enable_contextual_rag=False,
        use_port_flow=False,
    )


def test_alembic_single_head_is_u0004_user_trigger() -> None:
    alembic_cfg = Config(str(_BACKEND_DIR / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(_BACKEND_DIR / "alembic"))
    script = ScriptDirectory.from_config(alembic_cfg)

    heads = script.get_heads()
    assert heads == ["u0004_user_trigger"]

    rev = script.get_revision("u0004_user_trigger")
    assert rev is not None
    assert rev.down_revision == "u0003_rbac_acl"


def test_u0004_upgrade_drops_trigger_function_and_cleans_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    u0004 = _load_u0004_module()
    executed_sql: list[str] = []

    class _FakePostgresConn:
        dialect = SimpleNamespace(name="postgresql")

        def execute(self, statement: object, *_args: object, **_kwargs: object) -> None:
            executed_sql.append(str(statement))

    ctx = MigrationContext.configure(
        connection=cast(Connection, _FakePostgresConn()),
        opts={"as_sql": False},
    )
    ops = Operations(ctx)
    monkeypatch.setattr(u0004, "op", ops)

    u0004.upgrade()

    combined = "\n".join(executed_sql)
    assert 'DROP TRIGGER IF EXISTS trg_migrate_no_auth_data ON public."user"' in combined
    assert "DROP FUNCTION IF EXISTS public.migrate_no_auth_data_to_user()" in combined
    assert "00000000-0000-0000-0000-000000000001" in combined
    assert "no-auth-placeholder@onyx.app" in combined
    assert "to_regclass(" in combined
    for table in (
        "chat_session",
        "credential",
        "document_set",
        "persona",
        "tool",
        "notification",
        "inputprompt",
    ):
        assert table in combined

    # downgrade is a safe no-op
    executed_sql.clear()
    u0004.downgrade()
    assert executed_sql == []


def test_u0004_upgrade_skips_non_postgresql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    u0004 = _load_u0004_module()
    executed_sql: list[str] = []

    class _FakeSqliteConn:
        dialect = SimpleNamespace(name="sqlite")

        def execute(self, statement: object, *_args: object, **_kwargs: object) -> None:
            executed_sql.append(str(statement))

    ctx = MigrationContext.configure(
        connection=cast(Connection, _FakeSqliteConn()),
        opts={"as_sql": False},
    )
    ops = Operations(ctx)
    monkeypatch.setattr(u0004, "op", ops)

    u0004.upgrade()
    assert executed_sql == []


def test_swap_index_skips_vector_quantization_when_lightrag_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_ss = _make_search_settings(
        settings_id=1, status=IndexModelStatus.PRESENT, index_name="uncode_present_idx"
    )
    new_ss = _make_search_settings(
        settings_id=2, status=IndexModelStatus.FUTURE, index_name="uncode_future_idx"
    )
    db_session = MagicMock()
    quant_mock = MagicMock()
    doc_index_mock = MagicMock()
    notice_mock = MagicMock()

    monkeypatch.setattr(
        swap_index_mod, "get_current_search_settings", lambda _db: current_ss
    )
    monkeypatch.setattr(
        swap_index_mod, "update_search_settings_status__no_commit", MagicMock()
    )
    monkeypatch.setattr(swap_index_mod, "update_default_contextual_model", MagicMock())
    monkeypatch.setattr(
        swap_index_mod, "set_new_deployment_vector_quantization", quant_mock
    )
    monkeypatch.setattr(
        swap_index_mod, "get_default_document_index", lambda *_a, **_kw: doc_index_mock
    )
    monkeypatch.setattr(swap_index_mod.logger, "notice", notice_mock)

    monkeypatch.setattr(
        swap_index_mod, "is_uncode_lightrag_index_enabled", lambda: True
    )
    result = swap_index_mod._perform_index_swap(
        db_session=db_session,
        new_search_settings=new_ss,
        all_cc_pairs=[],
    )
    assert result is current_ss
    quant_mock.assert_not_called()
    assert any(
        "skipping OpenSearch vector quantization setup during index swap"
        in str(call.args[0])
        for call in notice_mock.call_args_list
    )

    # When LightRAG index is disabled, OpenSearch quantization still runs
    monkeypatch.setattr(
        swap_index_mod, "is_uncode_lightrag_index_enabled", lambda: False
    )
    swap_index_mod._perform_index_swap(
        db_session=db_session,
        new_search_settings=new_ss,
        all_cc_pairs=[],
    )
    quant_mock.assert_called_once_with(db_session, new_ss)


def test_build_connection_string_url_encodes_special_chars() -> None:
    special_user = "app:user@org/1#%"
    special_password = "p@ss:w/rd#100%&+"

    async_uri = build_connection_string(
        db_api=ASYNC_DB_API,
        user=special_user,
        password=special_password,
        host="alloydb.internal",
        port="5432",
        db="uncode",
        use_iam_auth=False,
    )
    parsed_async = make_url(async_uri)
    assert parsed_async.host == "alloydb.internal"
    assert parsed_async.port == 5432
    assert parsed_async.database == "uncode"
    assert parsed_async.username == special_user
    assert parsed_async.password == special_password

    sync_uri = build_connection_string(
        db_api=SYNC_DB_API,
        user=special_user,
        password=special_password,
        host="alloydb.internal",
        port="5432",
        db="uncode",
        app_name="api_sync",
        use_iam_auth=True,
    )
    parsed_sync = make_url(sync_uri)
    assert parsed_sync.host == "alloydb.internal"
    assert parsed_sync.username == special_user
    assert parsed_sync.password is None
    assert parsed_sync.query["application_name"] == "api_sync"


def test_get_default_document_index_caches_shared_lightrag_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_settings = _make_search_settings(settings_id=1)
    monkeypatch.setattr(factory_mod, "DISABLE_VECTOR_DB", False)
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)
    monkeypatch.setattr(factory_mod, "_SHARED_LIGHTRAG_DOCUMENT_INDEX", {})

    current_tenant = "public"
    monkeypatch.setattr(factory_mod, "get_current_tenant_id", lambda: current_tenant)
    monkeypatch.setattr(factory_mod, "MULTI_TENANT", False)

    idx1 = factory_mod.get_default_document_index(search_settings, None)
    idx2 = factory_mod.get_default_document_index(search_settings, None)

    assert isinstance(idx1, LightRAGDocumentIndex)
    assert idx1 is idx2
    assert idx1._docs_by_org is idx2._docs_by_org
    assert idx1._bridge._rag_instances is idx2._bridge._rag_instances
    assert idx1._bridge._dedup_store is idx2._bridge._dedup_store

    # Distinct tenant_id gets a separate cached instance
    current_tenant = "tenant_beta"
    idx_beta = factory_mod.get_default_document_index(search_settings, None)
    assert isinstance(idx_beta, LightRAGDocumentIndex)
    assert idx_beta is not idx1
    assert factory_mod.get_default_document_index(search_settings, None) is idx_beta


def test_validation_exception_handler_surfaces_safe_field_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("onyx.main.logger", MagicMock())
    request = Request({"type": "http", "method": "POST", "path": "/api/auth/register"})

    # 1. Invalid email (.test TLD) & missing password
    exc = RequestValidationError(
        [
            {
                "type": "value_error",
                "loc": ("body", "email"),
                "msg": "value is not a valid email address: The part after the @-sign is a special-use or reserved name that cannot be used with email.",
                "input": "qa@example.test",
            },
            {
                "type": "missing",
                "loc": ("body", "password"),
                "msg": "Field required",
                "input": {"email": "qa@example.test"},
            },
        ]
    )
    resp = validation_exception_handler(request, exc)
    payload = json.loads(bytes(resp.body))
    assert resp.status_code == 422
    assert payload["error_code"] == "VALIDATION_ERROR"
    assert payload["message"] == payload["detail"]
    assert "body.email:" in payload["detail"]
    assert "special-use or reserved name" in payload["detail"]
    assert "body.password: Field required" in payload["detail"]
    assert "qa@example.test" not in payload["detail"]

    # 2. Truncates to first 3 errors and falls back when errors() is empty
    many_exc = RequestValidationError(
        [
            {"type": "missing", "loc": ("body", f"f{i}"), "msg": "Field required"}
            for i in range(5)
        ]
    )
    many_payload = json.loads(bytes(validation_exception_handler(request, many_exc).body))
    assert "body.f0: Field required" in many_payload["detail"]
    assert "body.f2: Field required" in many_payload["detail"]
    assert "body.f3" not in many_payload["detail"]

    empty_exc = RequestValidationError([])
    empty_payload = json.loads(
        bytes(validation_exception_handler(request, empty_exc).body)
    )
    assert empty_payload["message"] == "Request validation failed."
    assert empty_payload["detail"] == "Request validation failed."


def test_factory_and_query_router_share_same_lightrag_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_settings = _make_search_settings(settings_id=1)
    monkeypatch.setattr(factory_mod, "DISABLE_VECTOR_DB", False)
    monkeypatch.setattr(factory_mod, "UNCODE_USE_LIGHTRAG_INDEX", True)
    monkeypatch.setattr(factory_mod, "_SHARED_LIGHTRAG_DOCUMENT_INDEX", {})

    current_tenant = "public"
    monkeypatch.setattr(factory_mod, "get_current_tenant_id", lambda: current_tenant)
    monkeypatch.setattr(factory_mod, "MULTI_TENANT", False)

    idx_factory = factory_mod.get_default_document_index(search_settings, None)
    idx_router = query_router_mod.get_document_index()
    idx_uncode = query_router_mod.get_uncode_document_index()

    assert isinstance(idx_factory, LightRAGDocumentIndex)
    assert idx_router is idx_factory
    assert idx_uncode is idx_factory

    # Also verify router-first cold initialization shares with factory for another tenant
    current_tenant = "tenant_gamma"
    idx_router_gamma = query_router_mod.get_document_index()
    idx_factory_gamma = factory_mod.get_default_document_index(search_settings, None)
    assert idx_router_gamma is idx_factory_gamma
    assert idx_router_gamma is not idx_factory


def test_setup_onyx_and_multitenant_skip_opensearch_when_lightrag_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_session = MagicMock()
    search_settings = _make_search_settings(settings_id=1)
    quant_mock = MagicMock()
    doc_index_mock = MagicMock()
    setup_doc_index_mock = MagicMock(return_value=True)

    monkeypatch.setattr(setup_mod, "check_and_perform_index_swap", MagicMock())
    monkeypatch.setattr(
        setup_mod,
        "get_active_search_settings",
        lambda _db: SimpleNamespace(primary=search_settings, secondary=None),
    )
    monkeypatch.setattr(setup_mod, "cancel_indexing_attempts_past_model", MagicMock())
    monkeypatch.setattr(setup_mod, "setup_postgres", MagicMock())
    monkeypatch.setattr(setup_mod, "mark_reindex_flag", MagicMock())
    monkeypatch.setattr(setup_mod, "update_default_multipass_indexing", MagicMock())
    monkeypatch.setattr(setup_mod, "DISABLE_VECTOR_DB", False)
    monkeypatch.setattr(setup_mod, "DISABLE_MODEL_SERVER", True)
    monkeypatch.setattr(
        setup_mod, "set_new_deployment_vector_quantization", quant_mock
    )
    monkeypatch.setattr(
        setup_mod, "get_default_document_index", lambda *_a, **_kw: doc_index_mock
    )
    monkeypatch.setattr(setup_mod, "setup_document_index", setup_doc_index_mock)

    monkeypatch.setattr(setup_mod, "is_uncode_lightrag_index_enabled", lambda: True)
    setup_mod.setup_onyx(db_session, tenant_id="public")
    quant_mock.assert_not_called()
    setup_doc_index_mock.assert_called_once()

    monkeypatch.setattr(setup_mod, "is_uncode_lightrag_index_enabled", lambda: False)
    setup_mod.setup_onyx(db_session, tenant_id="public")
    quant_mock.assert_called_once_with(db_session, search_settings)

    os_client_cls = MagicMock()
    wait_mock = MagicMock(return_value=True)
    cluster_mock = MagicMock()
    monkeypatch.setattr(setup_mod, "OpenSearchClient", os_client_cls)
    monkeypatch.setattr(setup_mod, "wait_for_opensearch_with_timeout", wait_mock)
    monkeypatch.setattr(setup_mod, "set_cluster_state", cluster_mock)

    monkeypatch.setattr(setup_mod, "is_uncode_lightrag_index_enabled", lambda: True)
    setup_mod.setup_multitenant_onyx()
    os_client_cls.assert_not_called()
    wait_mock.assert_not_called()
    cluster_mock.assert_not_called()

    monkeypatch.setattr(setup_mod, "is_uncode_lightrag_index_enabled", lambda: False)
    setup_mod.setup_multitenant_onyx()
    os_client_cls.assert_called_once()
    wait_mock.assert_called_once()
    cluster_mock.assert_called_once()


def test_async_sql_engine_build_registers_rls_session_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sync_engine = MagicMock()
    fake_async_engine = MagicMock(sync_engine=fake_sync_engine)
    create_async_engine_mock = MagicMock(return_value=fake_async_engine)
    rls_hook_mock = MagicMock()

    monkeypatch.setattr(
        async_sql_engine_mod, "create_async_engine", create_async_engine_mock
    )
    monkeypatch.setattr(
        async_sql_engine_mod, "register_rls_session_hooks", rls_hook_mock
    )
    monkeypatch.setattr(async_sql_engine_mod, "create_pg_ssl_context", lambda: None)
    monkeypatch.setattr(async_sql_engine_mod, "USE_IAM_AUTH", False)

    built = async_sql_engine_mod._build_async_engine(
        ShardSpec(
            name="default",
            host="alloydb.internal",
            port="5432",
            db="uncode",
            user="uncode_app",
            password="pw",
        )
    )
    assert built is fake_async_engine
    create_async_engine_mock.assert_called_once()
    rls_hook_mock.assert_called_once_with(fake_sync_engine)
