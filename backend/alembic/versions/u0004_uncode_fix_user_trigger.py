"""uncode remove no-auth user trigger for NOSUPERUSER runtime

Revision ID: u0004_user_trigger
Revises: u0003_rbac_acl
Create Date: 2026-12-02 14:30:00.000000

Drops ``trg_migrate_no_auth_data`` and ``public.migrate_no_auth_data_to_user()``
installed by ``f7ca3e2f45d9``. Under Uncode's ``NOSUPERUSER`` ``uncode_app``
runtime role, the self-destructing ``AFTER INSERT`` trigger fails on
``POST /api/auth/register`` with ``InsufficientPrivilegeError: must be owner of
relation user``. Also safely resets any placeholder ``user_id`` references back
to ``NULL`` and removes the ``no-auth-placeholder@onyx.app`` row if present.
"""

from alembic import op

# revision identifiers, used by Alembic.
revision = "u0004_user_trigger"
down_revision = "u0003_rbac_acl"
branch_labels = None
depends_on = None

_NO_AUTH_PLACEHOLDER_UUID = "00000000-0000-0000-0000-000000000001"
_NO_AUTH_PLACEHOLDER_EMAIL = "no-auth-placeholder@onyx.app"


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute('DROP TRIGGER IF EXISTS trg_migrate_no_auth_data ON public."user"')
    op.execute("DROP FUNCTION IF EXISTS public.migrate_no_auth_data_to_user()")
    op.execute(
        f"""
        DO $$
        DECLARE
            v_placeholder_uuid CONSTANT uuid := '{_NO_AUTH_PLACEHOLDER_UUID}'::uuid;
            v_table text;
        BEGIN
            FOREACH v_table IN ARRAY ARRAY[
                'chat_session',
                'credential',
                'document_set',
                'persona',
                'tool',
                'notification',
                'inputprompt'
            ]
            LOOP
                IF to_regclass(format('public.%I', v_table)) IS NOT NULL THEN
                    EXECUTE format(
                        'UPDATE public.%I SET user_id = NULL WHERE user_id = $1',
                        v_table
                    ) USING v_placeholder_uuid;
                END IF;
            END LOOP;

            IF to_regclass('public."user"') IS NOT NULL THEN
                DELETE FROM public."user"
                WHERE id = v_placeholder_uuid
                  AND email = '{_NO_AUTH_PLACEHOLDER_EMAIL}';
            END IF;
        END
        $$
        """
    )


def downgrade() -> None:
    """Safe no-op.

    The legacy ``trg_migrate_no_auth_data`` trigger attempts ``DROP TRIGGER``
    from an ``AFTER INSERT`` function on ``public."user"``, which fails under
    Uncode's ``uncode_app`` ``NOSUPERUSER`` role because ``uncode_app`` does
    not own ``public."user"``. Re-installing that trigger would re-introduce
    ``POST /api/auth/register`` 500 errors.
    """
    return
