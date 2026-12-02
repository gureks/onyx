"""Role-Based Access Control (RBAC) roles, permissions, and FastAPI dependencies."""

from collections.abc import Callable, Coroutine
from enum import Enum
from typing import Any

from fastapi import Depends

from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from uncode.auth.dependencies import get_current_uncode_user
from uncode.auth.jwt_verifier import UncodePrincipal


class UncodeRole(str, Enum):
    """Organization-scoped Uncode RBAC roles."""

    ADMIN = "admin"
    CURATOR = "curator"
    MEMBER = "member"


class UncodePermission(str, Enum):
    """Fine-grained Uncode permissions assigned to roles."""

    MANAGE_ORG = "manage:org"
    MANAGE_BRANDING = "manage:branding"
    MANAGE_CONNECTORS = "manage:connectors"
    MANAGE_ACL = "manage:acl"
    INGEST_DOCS = "ingest:docs"
    READ_DOCS = "read:docs"


ROLE_PERMISSIONS: dict[UncodeRole, frozenset[UncodePermission]] = {
    UncodeRole.ADMIN: frozenset(UncodePermission),
    UncodeRole.CURATOR: frozenset(
        {
            UncodePermission.MANAGE_CONNECTORS,
            UncodePermission.MANAGE_ACL,
            UncodePermission.INGEST_DOCS,
            UncodePermission.READ_DOCS,
        }
    ),
    UncodeRole.MEMBER: frozenset({UncodePermission.READ_DOCS}),
}


def get_permissions_for_role(role: UncodeRole | str) -> frozenset[UncodePermission]:
    """Return the permission set granted to ``role`` (fail-closed on unknown roles)."""
    try:
        parsed_role = (
            role if isinstance(role, UncodeRole) else UncodeRole(str(role).lower())
        )
    except ValueError:
        return frozenset()
    return ROLE_PERMISSIONS.get(parsed_role, frozenset())


def require_uncode_role(
    *allowed_roles: UncodeRole,
) -> Callable[..., Coroutine[Any, Any, UncodePrincipal]]:
    """FastAPI dependency factory requiring the authenticated principal's role to match."""
    if not allowed_roles:
        raise ValueError("require_uncode_role requires at least one UncodeRole.")
    allowed_set = frozenset(allowed_roles)

    async def _require_role(
        principal: UncodePrincipal = Depends(get_current_uncode_user),
    ) -> UncodePrincipal:
        try:
            current_role = UncodeRole(principal.role)
        except ValueError as exc:
            raise OnyxError(
                OnyxErrorCode.INSUFFICIENT_PERMISSIONS,
                "Unrecognized organization role.",
            ) from exc

        if current_role not in allowed_set:
            raise OnyxError(
                OnyxErrorCode.INSUFFICIENT_PERMISSIONS,
                f"Role '{current_role.value}' is not permitted for this action.",
            )
        return principal

    _require_role._is_require_permission = True  # ty: ignore[unresolved-attribute]
    return _require_role


def require_uncode_permission(
    permission: UncodePermission,
) -> Callable[..., Coroutine[Any, Any, UncodePrincipal]]:
    """FastAPI dependency factory requiring ``permission`` via the principal's role."""

    async def _require_permission(
        principal: UncodePrincipal = Depends(get_current_uncode_user),
    ) -> UncodePrincipal:
        granted = get_permissions_for_role(principal.role)
        if permission not in granted:
            raise OnyxError(
                OnyxErrorCode.INSUFFICIENT_PERMISSIONS,
                f"Missing required permission '{permission.value}'.",
            )
        return principal

    _require_permission._is_require_permission = True  # ty: ignore[unresolved-attribute]
    return _require_permission
