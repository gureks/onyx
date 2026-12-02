"""Black-box unit and acceptance tests for Uncode multi-org tenancy & RLS (P1-W1-02)."""

import ast
import sqlite3
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Table, create_engine, event, text
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from uncode.tenancy import (
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR,
    Organization,
    OrgMembership,
    TenantRLSMiddleware,
    aset_transaction_tenant,
    get_current_uncode_org_id,
    register_rls_session_hooks,
    rls_policy_sql,
    set_transaction_tenant,
    validate_org_id,
)

from onyx.error_handling.exceptions import OnyxError
from shared_configs.configs import MULTI_TENANT
from shared_configs.contextvars import CURRENT_TENANT_ID_CONTEXTVAR


@compiles(PGUUID, "sqlite")
def _compile_pguuid_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "CHAR(36)"


@compiles(PGJSONB, "sqlite")
def _compile_jsonb_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "JSON"


class _FakePostgresSession:
    """Minimal sync Session-like stub with PostgreSQL dialect for offline RLS tests."""

    def __init__(self) -> None:
        self.dialect = SimpleNamespace(name="postgresql")
        self.executed: list[tuple[str, dict[str, object]]] = []
        self.engine: Engine | None = None

    def get_bind(self) -> object:
        return SimpleNamespace(dialect=self.dialect)

    def execute(self, stmt: object, params: dict[str, object] | None = None) -> None:
        self.executed.append((str(stmt), params or {}))


@pytest.fixture
def sqlite_rls_engine() -> Generator[
    tuple[Engine, list[tuple[str, str, bool]]], None, None
]:
    calls: list[tuple[str, str, bool]] = []
    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _register_set_config(dbapi_connection: object, _: object) -> None:
        def _set_config(name: str, val: str, is_local: int | bool) -> str:
            calls.append((name, val, bool(is_local)))
            return val

        cast(sqlite3.Connection, dbapi_connection).create_function(
            "set_config", 3, _set_config
        )

    for model in (Organization, OrgMembership):
        cast(Table, model.__table__).create(bind=engine)

    try:
        yield engine, calls
    finally:
        engine.dispose()


def test_multi_tenant_flag_keeps_onyx_on_public_schema() -> None:
    assert MULTI_TENANT is False
    assert CURRENT_TENANT_ID_CONTEXTVAR.get() == "public"


def test_org_id_contextvar_isolated_from_onyx_schema_contextvar() -> None:
    token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_acme")
    try:
        assert get_current_uncode_org_id() == "org_acme"
        assert CURRENT_TENANT_ID_CONTEXTVAR.get() == "public"
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)
    assert get_current_uncode_org_id() is None


@pytest.mark.parametrize(
    "valid_org_id",
    [
        "a",
        "org_123",
        "acme-corp-01",
        "Tenant_ABC_99",
        "x" * 64,
    ],
)
def test_validate_org_id_accepts_valid_identifiers(valid_org_id: str) -> None:
    assert validate_org_id(valid_org_id) == valid_org_id


@pytest.mark.parametrize(
    "invalid_org_id",
    [
        "",
        "x" * 65,
        "org with spaces",
        "org.dotted",
        "org/slash",
        "org'; DROP TABLE uncode_organization; --",
        "org\nnewline",
    ],
)
def test_validate_org_id_rejects_invalid_or_injection_inputs(
    invalid_org_id: str,
) -> None:
    with pytest.raises((ValueError, OnyxError)):
        validate_org_id(invalid_org_id)


def test_rls_policy_sql_enforces_force_rls_and_current_setting() -> None:
    sql = rls_policy_sql("uncode_brand_config")
    normalized = " ".join(sql.split())
    assert "ENABLE ROW LEVEL SECURITY" in normalized
    assert "FORCE ROW LEVEL SECURITY" in normalized
    assert "current_setting('app.current_tenant', true)" in normalized
    assert "uncode_brand_config" in normalized
    assert "org_id" in normalized


def test_rls_policy_sql_supports_custom_tenant_column_and_rejects_bad_names() -> None:
    sql = rls_policy_sql("custom_docs", tenant_column="tenant_org_id")
    assert "custom_docs" in sql
    assert "tenant_org_id" in sql

    with pytest.raises((ValueError, OnyxError)):
        rls_policy_sql("bad; DROP TABLE users")
    with pytest.raises((ValueError, OnyxError)):
        rls_policy_sql("valid_table", tenant_column="bad col")


def test_set_transaction_tenant_executes_local_set_config_on_postgres() -> None:
    pg_session = _FakePostgresSession()
    set_transaction_tenant(pg_session, "org_alpha")  # type: ignore[arg-type]

    assert len(pg_session.executed) == 1
    sql_str, params = pg_session.executed[0]
    assert "set_config" in sql_str
    assert "app.current_tenant" in sql_str
    assert params.get("org_id") == "org_alpha"


def test_set_transaction_tenant_rejects_invalid_org_before_sql() -> None:
    pg_session = _FakePostgresSession()
    with pytest.raises((ValueError, OnyxError)):
        set_transaction_tenant(pg_session, "bad'; --")  # type: ignore[arg-type]
    assert pg_session.executed == []


@pytest.mark.asyncio
async def test_aset_transaction_tenant_executes_local_set_config() -> None:
    executed: list[tuple[str, dict[str, object]]] = []

    class _FakeAsyncSession:
        def get_bind(self) -> object:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        async def execute(
            self, stmt: object, params: dict[str, object] | None = None
        ) -> None:
            executed.append((str(stmt), params or {}))

    fake_session = _FakeAsyncSession()
    await aset_transaction_tenant(fake_session, "org_async_1")  # type: ignore[arg-type]

    assert len(executed) == 1
    sql_str, params = executed[0]
    assert "set_config" in sql_str
    assert "app.current_tenant" in sql_str
    assert params.get("org_id") == "org_async_1"

    with pytest.raises((ValueError, OnyxError)):
        await aset_transaction_tenant(fake_session, "invalid org!")  # type: ignore[arg-type]


def test_pooled_session_hooks_switch_and_reset_tenant_across_transactions(
    sqlite_rls_engine: tuple[Engine, list[tuple[str, str, bool]]],
) -> None:
    engine, _ = sqlite_rls_engine
    register_rls_session_hooks(engine)
    SessionLocal = sessionmaker(bind=engine)

    # First verify real SQLAlchemy sessions execute cleanly under registered hooks
    token_a = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_one")
    try:
        with SessionLocal() as s1:
            s1.execute(text("SELECT 1"))
            s1.commit()
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token_a)

    with SessionLocal() as s2:
        s2.execute(text("SELECT 1"))
        s2.commit()

    # Exercise the registered SQLAlchemy hook (Session after_begin or Engine begin)
    # against a PostgreSQL-dialect connection bound to this engine.
    probe_session = SessionLocal()
    try:
        after_begin_listeners = list(cast(Any, probe_session.dispatch).after_begin)
    finally:
        probe_session.close()
    engine_begin_listeners = list(cast(Any, engine.dispatch).begin)
    assert after_begin_listeners or engine_begin_listeners

    pg_conn = _FakePostgresSession()
    pg_conn.engine = engine
    fake_session = SimpleNamespace(get_bind=lambda: engine, bind=engine)

    def _fire_hooks() -> None:
        for listener in after_begin_listeners:
            listener(fake_session, None, pg_conn)
        for listener in engine_begin_listeners:
            listener(pg_conn)

    # 1) Transaction for org_one
    t1 = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_one")
    try:
        _fire_hooks()
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(t1)

    # 2) Reused pooled connection with no active tenant must reset app.current_tenant
    _fire_hooks()

    # 3) Reused pooled connection for org_two must switch to org_two
    t2 = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_two")
    try:
        _fire_hooks()
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(t2)

    recorded_orgs = [params.get("org_id", "") for _sql, params in pg_conn.executed]
    assert "org_one" in recorded_orgs
    assert "org_two" in recorded_orgs
    idx_one = recorded_orgs.index("org_one")
    idx_two = recorded_orgs.index("org_two")
    assert "" in recorded_orgs[idx_one + 1 : idx_two]


def test_organization_and_membership_models_constraints(
    sqlite_rls_engine: tuple[Engine, list[tuple[str, str, bool]]],
) -> None:
    engine, _ = sqlite_rls_engine
    SessionLocal = sessionmaker(bind=engine)

    with SessionLocal() as session:
        org = Organization(
            id="org_acme",
            slug="acme",
            name="Acme Corp",
            clerk_org_id="org_clerk_123",
            is_active=True,
        )
        session.add(org)
        session.commit()

        membership = OrgMembership(
            org_id="org_acme",
            user_email="alice@acme.com",
            external_user_id="user_clerk_1",
            role="admin",
        )
        session.add(membership)
        session.commit()

        fetched_org = session.get(Organization, "org_acme")
        assert fetched_org is not None
        assert fetched_org.slug == "acme"
        assert fetched_org.clerk_org_id == "org_clerk_123"

        # Duplicate (org_id, user_email) must fail unique constraint
        dup_membership = OrgMembership(
            org_id="org_acme",
            user_email="alice@acme.com",
            role="member",
        )
        session.add(dup_membership)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_tenant_rls_middleware_resets_contextvar_before_and_after_requests() -> None:
    app = FastAPI()
    app.add_middleware(TenantRLSMiddleware)

    @app.get("/set-org")
    def _set_org() -> dict[str, str | None]:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("leaked_org")
        return {"org": get_current_uncode_org_id()}

    @app.get("/boom")
    def _boom() -> dict[str, str]:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("leaked_on_error")
        raise RuntimeError("boom")

    @app.get("/check")
    def _check() -> dict[str, str | None]:
        return {"org": get_current_uncode_org_id()}

    stale_token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("stale_before_request")
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            r1 = client.get("/check")
            assert r1.status_code == 200
            assert r1.json()["org"] is None

            r2 = client.get("/set-org")
            assert r2.status_code == 200
            assert r2.json()["org"] == "leaked_org"

            r3 = client.get("/boom")
            assert r3.status_code == 500

            r4 = client.get("/check")
            assert r4.status_code == 200
            assert r4.json()["org"] is None
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(stale_token)


def test_alembic_u0001_tenancy_migration_contract() -> None:
    backend_root = Path(__file__).resolve().parents[3]
    migration_path = (
        backend_root / "alembic" / "versions" / "u0001_uncode_tenancy_rls.py"
    )
    assert migration_path.exists(), f"Missing migration: {migration_path}"

    source = migration_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assignments: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                assignments[target.id] = node.value.value

    assert assignments.get("revision") == "u0001_tenancy"
    assert assignments.get("down_revision") == "c2caf6a8285c"

    assert "NOBYPASSRLS" in source
    assert "uncode_app" in source
    assert "uncode_organization" in source
    assert "uncode_org_membership" in source
    assert "SECURITY DEFINER" in source
    assert "SET search_path = public, pg_temp" in source
    assert "uncode_resolve_brand_by_domain" in source
    assert "uncode_resolve_org_by_clerk_id" in source
    assert "uncode_resolve_org_by_slug" in source
    assert "uncode_resolve_org_membership" in source
    assert "CREATE EXTENSION IF NOT EXISTS vector" in source
    assert "GRANT USAGE, CREATE ON SCHEMA public" in source

    sql_engine_src = (
        backend_root / "onyx" / "db" / "engine" / "sql_engine.py"
    ).read_text(encoding="utf-8")
    async_engine_src = (
        backend_root / "onyx" / "db" / "engine" / "async_sql_engine.py"
    ).read_text(encoding="utf-8")
    assert "register_rls_session_hooks(engine)" in sql_engine_src
    assert "register_rls_session_hooks(engine.sync_engine)" in async_engine_src
