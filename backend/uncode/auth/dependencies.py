"""FastAPI authentication and RLS-scoped session dependencies for Uncode routes."""

import os
from collections.abc import AsyncGenerator

from fastapi import Depends, Header
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from onyx.db.engine.sql_engine import get_session
from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from shared_configs.contextvars import CURRENT_USER_ID_CONTEXTVAR
from uncode.auth.jwt_verifier import (
    DEFAULT_GOOGLE_JWKS_URL,
    JWKSJwtVerifier,
    UncodePrincipal,
)
from uncode.tenancy.rls import (
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR,
    set_transaction_tenant,
)

_VERIFIER_CACHE: dict[
    tuple[str | None, str | None, str | None, str, str | None],
    JWKSJwtVerifier,
] = {}


def get_jwt_verifier() -> JWKSJwtVerifier:
    """Return a cached JWKSJwtVerifier keyed by current environment settings."""
    key = (
        os.environ.get("CLERK_JWKS_URL") or None,
        os.environ.get("CLERK_ISSUER") or None,
        os.environ.get("CLERK_AUDIENCE") or None,
        os.environ.get("GOOGLE_OIDC_JWKS_URL") or DEFAULT_GOOGLE_JWKS_URL,
        os.environ.get("GOOGLE_OIDC_CLIENT_ID") or None,
    )
    verifier = _VERIFIER_CACHE.get(key)
    if verifier is None:
        verifier = JWKSJwtVerifier(
            clerk_jwks_url=key[0],
            clerk_issuer=key[1],
            clerk_audience=key[2],
            google_jwks_url=key[3],
            google_client_id=key[4],
        )
        _VERIFIER_CACHE[key] = verifier
    return verifier


def _extract_bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise OnyxError(
            OnyxErrorCode.UNAUTHENTICATED,
            "Missing Authorization header.",
        )
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise OnyxError(
            OnyxErrorCode.UNAUTHENTICATED,
            "Authorization header must use Bearer token scheme.",
        )
    return token.strip()


def _verify_and_bind_tenant(
    verifier: JWKSJwtVerifier,
    token: str,
    x_uncode_org_id: str | None,
    db_session: Session,
) -> UncodePrincipal:
    principal = verifier.verify_token(
        token,
        requested_org_id=x_uncode_org_id,
        db_session=db_session,
    )
    set_transaction_tenant(db_session, principal.org_id)
    return principal


async def get_current_uncode_user(
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_uncode_org_id: str | None = Header(default=None, alias="X-Uncode-Org-Id"),
    db_session: Session = Depends(get_session),
) -> UncodePrincipal:
    """Verify the Bearer JWT, bind Uncode org/user ContextVars, and set PG RLS tenant.

    Defined as ``async def`` so ContextVar updates persist on the request's event-loop
    context and propagate into both async and threadpool-dispatched sync routes.
    """
    token = _extract_bearer_token(authorization)
    verifier = get_jwt_verifier()
    principal = await run_in_threadpool(
        _verify_and_bind_tenant,
        verifier,
        token,
        x_uncode_org_id,
        db_session,
    )
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set(principal.org_id)
    CURRENT_USER_ID_CONTEXTVAR.set(principal.subject)
    return principal


get_current_uncode_user._is_require_permission = True  # ty: ignore[unresolved-attribute]


async def get_uncode_rls_session(
    principal: UncodePrincipal = Depends(get_current_uncode_user),
    db_session: Session = Depends(get_session),
) -> AsyncGenerator[Session, None]:
    """Yield a SQLAlchemy Session with ``app.current_tenant`` bound to the principal's org."""
    await run_in_threadpool(set_transaction_tenant, db_session, principal.org_id)
    yield db_session


get_uncode_rls_session._is_require_permission = True  # ty: ignore[unresolved-attribute]
