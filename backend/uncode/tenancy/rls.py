"""Row-Level Security (RLS) tenant context and PostgreSQL session helpers."""

import re
from contextvars import ContextVar
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession
from sqlalchemy.orm import Session, sessionmaker

from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.utils.logger import setup_logger

logger = setup_logger()

# Dedicated context variable for Uncode organization isolation.
# Intentionally separate from shared_configs.contextvars.CURRENT_TENANT_ID_CONTEXTVAR
# so Onyx stays on the single "public" schema (MULTI_TENANT=false).
CURRENT_UNCODE_ORG_ID_CONTEXTVAR: ContextVar[str | None] = ContextVar(
    "uncode_org_id", default=None
)

ORG_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SQL_IDENTIFIER_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")

_SET_TENANT_SQL = text("SELECT set_config('app.current_tenant', :org_id, true)")
_RESET_TENANT_SQL = text("SELECT set_config('app.current_tenant', '', true)")


def get_current_uncode_org_id() -> str | None:
    """Return the active Uncode organization ID for the current execution context."""
    return CURRENT_UNCODE_ORG_ID_CONTEXTVAR.get()


def validate_org_id(org_id: str) -> str:
    """Validate an Uncode organization identifier before binding it to RLS."""
    if not isinstance(org_id, str) or ORG_ID_PATTERN.fullmatch(org_id) is None:
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            "Invalid organization ID; expected 1-64 characters matching [a-zA-Z0-9_-].",
        )
    return org_id


def _validate_sql_identifier(identifier: str, label: str) -> str:
    if (
        not isinstance(identifier, str)
        or _SQL_IDENTIFIER_PATTERN.fullmatch(identifier) is None
    ):
        raise ValueError(f"Invalid SQL {label}: {identifier!r}")
    return identifier


def _get_dialect_name(session_or_conn: Any) -> str | None:
    if isinstance(session_or_conn, (Connection, AsyncConnection)):
        return session_or_conn.dialect.name
    if isinstance(session_or_conn, (Session, AsyncSession)):
        try:
            bind = session_or_conn.get_bind()
        except SQLAlchemyError:
            return None
        return bind.dialect.name
    return None


def _is_non_postgres_dialect(session_or_conn: Any) -> bool:
    dialect_name = _get_dialect_name(session_or_conn)
    return isinstance(dialect_name, str) and dialect_name != "postgresql"


def set_transaction_tenant(
    session_or_conn: Session | Connection | Any, org_id: str
) -> None:
    """Bind ``app.current_tenant`` locally to the current PostgreSQL transaction.

    Validates ``org_id`` unconditionally and no-ops cleanly on non-PostgreSQL
    dialects (such as SQLite in unit tests).
    """
    validated_org_id = validate_org_id(org_id)
    if _is_non_postgres_dialect(session_or_conn):
        logger.debug(
            "Skipping PostgreSQL RLS set_config on non-PostgreSQL dialect (%s)",
            _get_dialect_name(session_or_conn),
        )
        return
    session_or_conn.execute(_SET_TENANT_SQL, {"org_id": validated_org_id})


async def aset_transaction_tenant(
    session_or_conn: AsyncSession | AsyncConnection | Any, org_id: str
) -> None:
    """Async counterpart to :func:`set_transaction_tenant`."""
    validated_org_id = validate_org_id(org_id)
    if _is_non_postgres_dialect(session_or_conn):
        logger.debug(
            "Skipping PostgreSQL RLS set_config on non-PostgreSQL dialect (%s)",
            _get_dialect_name(session_or_conn),
        )
        return
    await session_or_conn.execute(_SET_TENANT_SQL, {"org_id": validated_org_id})


def rls_policy_sql(table_name: str, tenant_column: str = "org_id") -> str:
    """Return idempotent PostgreSQL DDL enabling and forcing tenant RLS on ``table_name``."""
    safe_table = _validate_sql_identifier(table_name, "table name")
    safe_column = _validate_sql_identifier(tenant_column, "tenant column")
    policy_name = f"{safe_table}_tenant_isolation"
    return "\n".join(
        [
            f"ALTER TABLE {safe_table} ENABLE ROW LEVEL SECURITY;",
            f"ALTER TABLE {safe_table} FORCE ROW LEVEL SECURITY;",
            f"DROP POLICY IF EXISTS {policy_name} ON {safe_table};",
            (
                f"CREATE POLICY {policy_name} ON {safe_table} "
                f"USING ({safe_column} = NULLIF(current_setting('app.current_tenant', true), '')) "
                f"WITH CHECK ({safe_column} = NULLIF(current_setting('app.current_tenant', true), ''));"
            ),
        ]
    )


def _apply_context_tenant_to_connection(conn: Connection) -> None:
    if conn.dialect.name != "postgresql":
        return
    org_id = get_current_uncode_org_id()
    if org_id is not None:
        validated_org_id = validate_org_id(org_id)
        conn.execute(_SET_TENANT_SQL, {"org_id": validated_org_id})
    else:
        conn.execute(_RESET_TENANT_SQL)


def _on_engine_begin(conn: Connection) -> None:
    _apply_context_tenant_to_connection(conn)


def _on_session_after_begin(
    session: Session,  # noqa: ARG001
    transaction: Any,  # noqa: ARG001
    connection: Connection,
) -> None:
    _apply_context_tenant_to_connection(connection)


def register_rls_session_hooks(
    engine: Engine | AsyncEngine | sessionmaker[Any] | type[Session],
) -> None:
    """Register SQLAlchemy transaction-begin hooks that bind ``app.current_tenant``.

    On every PostgreSQL transaction start, reads ``CURRENT_UNCODE_ORG_ID_CONTEXTVAR``
    and executes ``set_config('app.current_tenant', ..., true)`` (or resets it to
    ``''`` when unset so pooled connections remain fail-closed).
    """
    if engine is Session or isinstance(engine, sessionmaker):
        if not event.contains(engine, "after_begin", _on_session_after_begin):
            event.listen(engine, "after_begin", _on_session_after_begin)
        return

    target_engine = engine.sync_engine if isinstance(engine, AsyncEngine) else engine
    if not event.contains(target_engine, "begin", _on_engine_begin):
        event.listen(target_engine, "begin", _on_engine_begin)
