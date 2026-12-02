"""uncode white-label branding config

Revision ID: u0002_branding
Revises: u0001_tenancy
Create Date: 2026-12-01 21:15:00.000000
"""

import os
import re

from alembic import op
import sqlalchemy as sa


revision = "u0002_branding"
down_revision = "u0001_tenancy"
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
        "uncode_brand_config",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("org_id", sa.String(length=64), nullable=False),
        sa.Column(
            "app_name",
            sa.String(length=120),
            nullable=False,
            server_default=sa.text("'Uncode'"),
        ),
        sa.Column("logo_url", sa.Text(), nullable=True),
        sa.Column("favicon_url", sa.Text(), nullable=True),
        sa.Column(
            "primary_color",
            sa.String(length=7),
            nullable=False,
            server_default=sa.text("'#0F172A'"),
        ),
        sa.Column(
            "accent_color",
            sa.String(length=7),
            nullable=False,
            server_default=sa.text("'#2563EB'"),
        ),
        sa.Column("custom_domain", sa.String(length=255), nullable=True),
        sa.Column("support_email", sa.String(length=255), nullable=True),
        sa.Column(
            "hide_powered_by",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_uncode_brand_config_org_id",
        "uncode_brand_config",
        ["org_id"],
        unique=True,
    )
    op.create_index(
        "ix_uncode_brand_config_custom_domain",
        "uncode_brand_config",
        ["custom_domain"],
        unique=True,
    )

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE uncode_brand_config ENABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE uncode_brand_config FORCE ROW LEVEL SECURITY")
        op.execute(
            "DROP POLICY IF EXISTS uncode_brand_config_tenant_isolation "
            "ON uncode_brand_config"
        )
        op.execute(
            """
            CREATE POLICY uncode_brand_config_tenant_isolation
            ON uncode_brand_config
            USING (org_id = NULLIF(current_setting('app.current_tenant', true), ''))
            WITH CHECK (org_id = NULLIF(current_setting('app.current_tenant', true), ''))
            """
        )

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
                WHERE lower(bc.custom_domain) = lower(trim(p_domain))
                LIMIT 1;
            END;
            $$
            """
        )

        app_user = _app_db_user()
        user_literal = _pg_literal(app_user)
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {user_literal}) THEN
                    GRANT SELECT, INSERT, UPDATE, DELETE
                        ON TABLE uncode_brand_config TO {app_user};
                    REVOKE ALL ON FUNCTION public.uncode_resolve_brand_by_domain(text)
                        FROM PUBLIC;
                    GRANT EXECUTE
                        ON FUNCTION public.uncode_resolve_brand_by_domain(text)
                        TO {app_user};
                END IF;
            END
            $$
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            "DROP POLICY IF EXISTS uncode_brand_config_tenant_isolation "
            "ON uncode_brand_config"
        )
    op.drop_index(
        "ix_uncode_brand_config_custom_domain", table_name="uncode_brand_config"
    )
    op.drop_index("ix_uncode_brand_config_org_id", table_name="uncode_brand_config")
    op.drop_table("uncode_brand_config")
    if bind.dialect.name == "postgresql":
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
        app_user = _app_db_user()
        user_literal = _pg_literal(app_user)
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {user_literal}) THEN
                    REVOKE ALL ON FUNCTION public.uncode_resolve_brand_by_domain(text)
                        FROM PUBLIC;
                    GRANT EXECUTE
                        ON FUNCTION public.uncode_resolve_brand_by_domain(text)
                        TO {app_user};
                END IF;
            END
            $$
            """
        )
