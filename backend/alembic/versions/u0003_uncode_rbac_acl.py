"""uncode rbac document access acl

Revision ID: u0003_rbac_acl
Revises: u0002_branding
Create Date: 2026-12-01 21:25:00.000000

Creates ``uncode_document_access`` with PostgreSQL Row-Level Security on
``org_id`` and grants DML privileges to ``uncode_app``.
"""

import os
import re

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "u0003_rbac_acl"
down_revision = "u0002_branding"
branch_labels = None
depends_on = None

_ROLE_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


def _app_db_user() -> str:
    raw = os.environ.get("UNCODE_APP_DB_USER", "uncode_app").strip() or "uncode_app"
    if _ROLE_PATTERN.fullmatch(raw) is None:
        raise ValueError(f"Invalid UNCODE_APP_DB_USER identifier: {raw!r}")
    return raw


def _pg_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.create_table(
        "uncode_document_access",
        sa.Column(
            "id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False
        ),
        sa.Column("org_id", sa.String(length=64), nullable=False),
        sa.Column("document_id", sa.String(length=512), nullable=False),
        sa.Column(
            "acl_entries",
            postgresql.ARRAY(sa.Text()).with_variant(sa.JSON(), "sqlite"),
            nullable=False,
        ),
        sa.Column(
            "is_public",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "org_id",
            "document_id",
            name="uq_uncode_document_access_org_doc",
        ),
    )
    op.create_index(
        "ix_uncode_document_access_org_id",
        "uncode_document_access",
        ["org_id"],
    )
    op.create_index(
        "ix_uncode_document_access_document_id",
        "uncode_document_access",
        ["document_id"],
    )

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE uncode_document_access ENABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE uncode_document_access FORCE ROW LEVEL SECURITY")
        op.execute(
            "DROP POLICY IF EXISTS uncode_document_access_tenant_isolation "
            "ON uncode_document_access"
        )
        op.execute(
            "CREATE POLICY uncode_document_access_tenant_isolation "
            "ON uncode_document_access "
            "USING (org_id = NULLIF(current_setting('app.current_tenant', true), '')) "
            "WITH CHECK (org_id = NULLIF(current_setting('app.current_tenant', true), ''))"
        )

        app_user = _app_db_user()
        user_literal = _pg_literal(app_user)
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {user_literal}) THEN
                    GRANT SELECT, INSERT, UPDATE, DELETE
                        ON TABLE uncode_document_access TO {app_user};
                END IF;
            END
            $$
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP POLICY IF EXISTS uncode_document_access_tenant_isolation "
            "ON uncode_document_access"
        )

    op.drop_index(
        "ix_uncode_document_access_document_id",
        table_name="uncode_document_access",
    )
    op.drop_index(
        "ix_uncode_document_access_org_id",
        table_name="uncode_document_access",
    )
    op.drop_table("uncode_document_access")
