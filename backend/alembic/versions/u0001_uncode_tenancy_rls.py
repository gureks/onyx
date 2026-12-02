"""uncode tenancy and row-level security

Revision ID: u0001_tenancy
Revises: c2caf6a8285c
Create Date: 2026-12-01 21:15:00.000000

Creates ``uncode_organization`` and ``uncode_org_membership``, enables and
forces PostgreSQL Row-Level Security using ``app.current_tenant``, ensures the
non-superuser ``NOBYPASSRLS`` runtime role ``uncode_app``, and installs
``SECURITY DEFINER`` pre-auth lookup helpers.
"""

import os
import re

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "u0001_tenancy"
down_revision = "c2caf6a8285c"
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


def _enable_rls(table_name: str, tenant_column: str) -> None:
    policy_name = f"{table_name}_tenant_isolation"
    op.execute(f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table_name} FORCE ROW LEVEL SECURITY")
    op.execute(f"DROP POLICY IF EXISTS {policy_name} ON {table_name}")
    op.execute(
        f"CREATE POLICY {policy_name} ON {table_name} "
        f"USING ({tenant_column} = NULLIF(current_setting('app.current_tenant', true), '')) "
        f"WITH CHECK ({tenant_column} = NULLIF(current_setting('app.current_tenant', true), ''))"
    )


def _ensure_app_role(app_user: str) -> None:
    app_password = os.environ.get("UNCODE_APP_DB_PASSWORD", "")
    password_clause = f" PASSWORD {_pg_literal(app_password)}" if app_password else ""
    user_literal = _pg_literal(app_user)
    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {user_literal}) THEN
                CREATE ROLE {app_user} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS{password_clause};
            ELSE
                ALTER ROLE {app_user} WITH LOGIN NOSUPERUSER NOBYPASSRLS{password_clause};
            END IF;
        END
        $$
        """
    )
    op.execute(f"GRANT USAGE, CREATE ON SCHEMA public TO {app_user}")
    op.execute(
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {app_user}"
    )
    op.execute(
        f"GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public TO {app_user}"
    )
    op.execute(
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {app_user}"
    )
    op.execute(
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        f"GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO {app_user}"
    )


def _create_security_definer_functions(app_user: str) -> None:
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.uncode_resolve_brand_by_domain(p_domain text)
        RETURNS TABLE (
            org_id text,
            app_name text,
            logo_url text,
            favicon_url text,
            primary_color text,
            accent_color text,
            custom_domain text,
            support_email text,
            hide_powered_by boolean
        )
        LANGUAGE plpgsql
        STABLE
        SECURITY DEFINER
        SET search_path = public, pg_temp
        AS $$
        BEGIN
            IF to_regclass('public.uncode_brand_config') IS NULL THEN
                RETURN;
            END IF;
            RETURN QUERY
            SELECT
                bc.org_id::text,
                bc.app_name::text,
                bc.logo_url::text,
                bc.favicon_url::text,
                bc.primary_color::text,
                bc.accent_color::text,
                bc.custom_domain::text,
                bc.support_email::text,
                bc.hide_powered_by::boolean
            FROM public.uncode_brand_config bc
            WHERE lower(bc.custom_domain) = lower(p_domain)
            LIMIT 1;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.uncode_resolve_org_by_clerk_id(p_clerk_org_id text)
        RETURNS text
        LANGUAGE plpgsql
        STABLE
        SECURITY DEFINER
        SET search_path = public, pg_temp
        AS $$
        DECLARE
            v_org_id text;
        BEGIN
            SELECT o.id::text
            INTO v_org_id
            FROM public.uncode_organization o
            WHERE (o.clerk_org_id = p_clerk_org_id OR o.id = p_clerk_org_id)
              AND o.is_active IS TRUE
            LIMIT 1;
            RETURN v_org_id;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.uncode_resolve_org_by_slug(p_slug text)
        RETURNS text
        LANGUAGE plpgsql
        STABLE
        SECURITY DEFINER
        SET search_path = public, pg_temp
        AS $$
        DECLARE
            v_org_id text;
        BEGIN
            SELECT o.id::text
            INTO v_org_id
            FROM public.uncode_organization o
            WHERE lower(o.slug) = lower(p_slug)
              AND o.is_active IS TRUE
            LIMIT 1;
            RETURN v_org_id;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.uncode_resolve_org_membership(
            p_org_id text,
            p_email text
        )
        RETURNS TABLE (org_id text, role text)
        LANGUAGE plpgsql
        STABLE
        SECURITY DEFINER
        SET search_path = public, pg_temp
        AS $$
        BEGIN
            RETURN QUERY
            SELECT
                m.org_id::text,
                m.role::text
            FROM public.uncode_org_membership m
            INNER JOIN public.uncode_organization o ON o.id = m.org_id
            WHERE m.org_id = p_org_id
              AND lower(m.user_email) = lower(p_email)
              AND o.is_active IS TRUE
            LIMIT 1;
        END;
        $$
        """
    )
    for signature in (
        "public.uncode_resolve_brand_by_domain(text)",
        "public.uncode_resolve_org_by_clerk_id(text)",
        "public.uncode_resolve_org_by_slug(text)",
        "public.uncode_resolve_org_membership(text, text)",
    ):
        op.execute(f"REVOKE ALL ON FUNCTION {signature} FROM PUBLIC")
        op.execute(f"GRANT EXECUTE ON FUNCTION {signature} TO {app_user}")


def upgrade() -> None:
    op.create_table(
        "uncode_organization",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("slug", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("clerk_org_id", sa.String(length=128), nullable=True),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("slug", name="uq_uncode_organization_slug"),
        sa.UniqueConstraint("clerk_org_id", name="uq_uncode_organization_clerk_org_id"),
    )
    op.create_index(
        "ix_uncode_organization_slug",
        "uncode_organization",
        ["slug"],
    )

    op.create_table(
        "uncode_org_membership",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("org_id", sa.String(length=64), nullable=False),
        sa.Column("user_email", sa.String(length=320), nullable=False),
        sa.Column("external_user_id", sa.String(length=256), nullable=True),
        sa.Column(
            "role",
            sa.String(length=32),
            server_default=sa.text("'member'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "org_id",
            "user_email",
            name="uq_uncode_org_membership_org_email",
        ),
        sa.CheckConstraint(
            "role IN ('admin', 'curator', 'member')",
            name="ck_uncode_org_membership_role",
        ),
    )
    op.create_index(
        "ix_uncode_org_membership_org_id",
        "uncode_org_membership",
        ["org_id"],
    )
    op.create_index(
        "ix_uncode_org_membership_user_email",
        "uncode_org_membership",
        ["user_email"],
    )

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
        _enable_rls("uncode_organization", "id")
        _enable_rls("uncode_org_membership", "org_id")
        app_user = _app_db_user()
        _ensure_app_role(app_user)
        _create_security_definer_functions(app_user)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP FUNCTION IF EXISTS public.uncode_resolve_org_membership(text, text)"
        )
        op.execute(
            "DROP FUNCTION IF EXISTS public.uncode_resolve_org_by_slug(text)"
        )
        op.execute(
            "DROP FUNCTION IF EXISTS public.uncode_resolve_org_by_clerk_id(text)"
        )
        op.execute(
            "DROP FUNCTION IF EXISTS public.uncode_resolve_brand_by_domain(text)"
        )
        op.execute(
            "DROP POLICY IF EXISTS uncode_org_membership_tenant_isolation ON uncode_org_membership"
        )
        op.execute(
            "DROP POLICY IF EXISTS uncode_organization_tenant_isolation ON uncode_organization"
        )

    op.drop_index(
        "ix_uncode_org_membership_user_email", table_name="uncode_org_membership"
    )
    op.drop_index("ix_uncode_org_membership_org_id", table_name="uncode_org_membership")
    op.drop_table("uncode_org_membership")

    op.drop_index("ix_uncode_organization_slug", table_name="uncode_organization")
    op.drop_table("uncode_organization")
