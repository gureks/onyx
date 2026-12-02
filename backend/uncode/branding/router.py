from fastapi import APIRouter, Depends, Header, Query
from sqlalchemy.orm import Session

from onyx.auth.permissions import require_permission
from onyx.auth.users import current_user
from onyx.db.engine.sql_engine import get_session
from onyx.db.enums import Permission
from onyx.db.models import User
from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from uncode.auth.dependencies import get_current_uncode_user
from uncode.auth.jwt_verifier import UncodePrincipal
from uncode.branding.models import (
    BrandConfigDeleteResponse,
    BrandConfigResponse,
    BrandConfigUpsert,
)
from uncode.branding.service import BrandingService
from uncode.rbac.roles import UncodeRole, require_uncode_role
from uncode.tenancy.rls import (
    get_current_uncode_org_id,
    set_transaction_tenant,
    validate_org_id,
)

router = APIRouter(prefix="/uncode/branding", tags=["uncode-branding"])

_branding_service = BrandingService()
_require_admin = require_uncode_role(UncodeRole.ADMIN)


async def require_branding_org(
    x_uncode_org_id: str | None = Header(default=None, alias="X-Uncode-Org-Id"),
    _user: User = Depends(current_user),
) -> str:
    """Legacy Wave 1 auth + org-context dependency retained for auth_check import compatibility."""
    org_id = x_uncode_org_id or get_current_uncode_org_id()
    if not org_id:
        raise OnyxError(
            OnyxErrorCode.INVALID_INPUT,
            "Missing organization identifier (X-Uncode-Org-Id header).",
        )
    return validate_org_id(org_id)


require_branding_org._is_require_permission = True  # ty: ignore[unresolved-attribute]


@router.get("")
def get_branding(
    principal: UncodePrincipal = Depends(get_current_uncode_user),
    db_session: Session = Depends(get_session),
) -> BrandConfigResponse:
    return _branding_service.get_brand_config(db_session, principal.org_id)


@router.put("")
def upsert_branding(
    payload: BrandConfigUpsert,
    principal: UncodePrincipal = Depends(_require_admin),
    db_session: Session = Depends(get_session),
) -> BrandConfigResponse:
    return _branding_service.upsert_brand_config(db_session, principal.org_id, payload)


@router.delete("")
def delete_branding(
    principal: UncodePrincipal = Depends(_require_admin),
    db_session: Session = Depends(get_session),
) -> BrandConfigDeleteResponse:
    deleted = _branding_service.delete_brand_config(db_session, principal.org_id)
    return BrandConfigDeleteResponse(org_id=principal.org_id, deleted=deleted)


@router.get("/public")
def get_public_branding(
    domain: str | None = Query(default=None),
    org_id: str | None = Query(default=None),
    db_session: Session = Depends(get_session),
) -> BrandConfigResponse:
    if domain and domain.strip():
        resolved = _branding_service.get_brand_config_by_domain(db_session, domain)
        if resolved is not None:
            return resolved
        return BrandConfigResponse.default_for_org("default")

    if org_id is not None and org_id.strip():
        validated_org_id = validate_org_id(org_id.strip())
        return _branding_service.get_brand_config(db_session, validated_org_id)

    return BrandConfigResponse.default_for_org("default")


def _resolve_admin_org_id(
    org_id: str | None,
    x_uncode_org_id: str | None,
) -> str:
    raw = (org_id or x_uncode_org_id or "default").strip()
    return validate_org_id(raw or "default")


@router.get("/admin")
def get_admin_branding(
    org_id: str | None = Query(default=None),
    x_uncode_org_id: str | None = Header(default=None, alias="X-Uncode-Org-Id"),
    _admin: User = Depends(require_permission(Permission.FULL_ADMIN_PANEL_ACCESS)),
    db_session: Session = Depends(get_session),
) -> BrandConfigResponse:
    """Get brand config for an organization using standard Onyx admin session."""
    validated_org_id = _resolve_admin_org_id(org_id, x_uncode_org_id)
    set_transaction_tenant(db_session, validated_org_id)
    return _branding_service.get_brand_config(db_session, validated_org_id)


@router.put("/admin")
def upsert_admin_branding(
    payload: BrandConfigUpsert,
    org_id: str | None = Query(default=None),
    x_uncode_org_id: str | None = Header(default=None, alias="X-Uncode-Org-Id"),
    _admin: User = Depends(require_permission(Permission.FULL_ADMIN_PANEL_ACCESS)),
    db_session: Session = Depends(get_session),
) -> BrandConfigResponse:
    """Upsert brand config for an organization using standard Onyx admin session."""
    validated_org_id = _resolve_admin_org_id(org_id, x_uncode_org_id)
    set_transaction_tenant(db_session, validated_org_id)
    return _branding_service.upsert_brand_config(db_session, validated_org_id, payload)


@router.delete("/admin")
def delete_admin_branding(
    org_id: str | None = Query(default=None),
    x_uncode_org_id: str | None = Header(default=None, alias="X-Uncode-Org-Id"),
    _admin: User = Depends(require_permission(Permission.FULL_ADMIN_PANEL_ACCESS)),
    db_session: Session = Depends(get_session),
) -> BrandConfigDeleteResponse:
    """Delete brand config for an organization using standard Onyx admin session."""
    validated_org_id = _resolve_admin_org_id(org_id, x_uncode_org_id)
    set_transaction_tenant(db_session, validated_org_id)
    deleted = _branding_service.delete_brand_config(db_session, validated_org_id)
    return BrandConfigDeleteResponse(org_id=validated_org_id, deleted=deleted)
