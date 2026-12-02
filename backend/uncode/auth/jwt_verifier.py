"""Clerk and Google OIDC JWT verification with offline JWKS injection support."""

import os
from collections.abc import Callable
from typing import Any, Literal

import jwt
from jwt.types import Options
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.utils.logger import setup_logger
from uncode.tenancy.models import Organization, OrgMembership
from uncode.tenancy.rls import validate_org_id

logger = setup_logger()

DEFAULT_GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
DEFAULT_GOOGLE_ISSUERS: tuple[str, ...] = (
    "https://accounts.google.com",
    "accounts.google.com",
)
DEFAULT_ALLOWED_ALGORITHMS: tuple[str, ...] = ("RS256", "ES256")


class UncodePrincipal(BaseModel):
    """Authenticated Uncode principal extracted from a verified Clerk or Google JWT."""

    subject: str
    email: str
    org_id: str
    role: Literal["admin", "curator", "member"]
    provider: Literal["clerk", "google"]
    claims: dict[str, Any] = Field(default_factory=dict)


def _normalize_role(raw_role: Any) -> Literal["admin", "curator", "member"]:
    if raw_role is None:
        return "member"
    cleaned = str(raw_role).strip().lower().removeprefix("org:")
    if cleaned in {"admin", "owner", "org_admin"}:
        return "admin"
    if cleaned in {"curator", "editor", "manager"}:
        return "curator"
    return "member"


def _extract_key_from_jwk_set(jwks_data: dict[str, Any], kid: str | None) -> Any:
    try:
        jwk_set = jwt.PyJWKSet.from_dict(jwks_data)
    except (jwt.PyJWTError, TypeError, ValueError) as exc:
        raise OnyxError(
            OnyxErrorCode.UNAUTHENTICATED,
            "Invalid JWKS key set payload.",
        ) from exc

    if not jwk_set.keys:
        raise OnyxError(
            OnyxErrorCode.UNAUTHENTICATED,
            "JWKS key set contains no signing keys.",
        )

    if kid is not None:
        for jwk in jwk_set.keys:
            if jwk.key_id == kid:
                return jwk.key
        raise OnyxError(
            OnyxErrorCode.UNAUTHENTICATED,
            "Token signing key ID was not found in JWKS.",
        )

    if len(jwk_set.keys) == 1 and not getattr(jwk_set.keys[0], "key_id", None):
        return jwk_set.keys[0].key

    raise OnyxError(
        OnyxErrorCode.UNAUTHENTICATED,
        "Token header missing key ID for JWKS.",
    )


def _extract_key_from_entry(entry: Any, kid: str | None) -> Any:
    if isinstance(entry, dict):
        if "keys" in entry:
            return _extract_key_from_jwk_set(entry, kid)
        try:
            jwk = jwt.PyJWK.from_dict(entry)
        except (jwt.PyJWTError, TypeError, ValueError) as exc:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Invalid JWK signing key entry.",
            ) from exc
        entry_kid = getattr(jwk, "key_id", None)
        if kid is not None and entry_kid != kid:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Token signing key ID was not found in JWKS.",
            )
        if kid is None and entry_kid:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Token header missing key ID for JWKS.",
            )
        return jwk.key
    if isinstance(entry, list):
        return _extract_key_from_jwk_set({"keys": entry}, kid)
    return entry


def _is_postgres_session(db_session: Session) -> bool:
    try:
        bind = db_session.get_bind()
    except SQLAlchemyError:
        return False
    return bind.dialect.name == "postgresql"


def _resolve_clerk_org_from_db(db_session: Session, raw_org_id: str) -> str | None:
    if _is_postgres_session(db_session):
        resolved = db_session.execute(
            text("SELECT public.uncode_resolve_org_by_clerk_id(:clerk_org_id)"),
            {"clerk_org_id": raw_org_id},
        ).scalar_one_or_none()
        if isinstance(resolved, str) and resolved:
            return resolved
        return None

    try:
        by_clerk = db_session.execute(
            select(Organization).where(Organization.clerk_org_id == raw_org_id)
        ).scalar_one_or_none()
        if by_clerk is not None:
            if not by_clerk.is_active:
                raise OnyxError(
                    OnyxErrorCode.UNAUTHORIZED,
                    "Organization is inactive.",
                )
            return by_clerk.id

        by_id = db_session.execute(
            select(Organization).where(Organization.id == raw_org_id)
        ).scalar_one_or_none()
        if by_id is not None:
            if not by_id.is_active:
                raise OnyxError(
                    OnyxErrorCode.UNAUTHORIZED,
                    "Organization is inactive.",
                )
            return by_id.id
    except SQLAlchemyError as exc:
        if "no such table" in str(exc).lower():
            logger.debug("Skipping SQLite Organization lookup; table unavailable.")
            return raw_org_id
        logger.warning("SQLite Organization lookup failed: %s", type(exc).__name__)
    return None


def _resolve_org_id_by_domain_from_db(db_session: Session, domain: str) -> str | None:
    normalized = domain.strip().lower()
    if not normalized:
        return None

    if _is_postgres_session(db_session):
        row = db_session.execute(
            text("SELECT org_id FROM public.uncode_resolve_brand_by_domain(:domain)"),
            {"domain": normalized},
        ).first()
        if row is not None and row[0]:
            return str(row[0])
        slug_org_id = db_session.execute(
            text("SELECT public.uncode_resolve_org_by_slug(:domain)"),
            {"domain": normalized},
        ).scalar_one_or_none()
        if isinstance(slug_org_id, str) and slug_org_id:
            return slug_org_id
        return None

    try:
        org = db_session.execute(
            select(Organization).where(
                func.lower(Organization.slug) == normalized,
                Organization.is_active.is_(True),
            )
        ).scalar_one_or_none()
        if org is not None:
            return org.id

        slug_prefix = normalized.split(".")[0]
        if slug_prefix and slug_prefix != normalized:
            org_by_prefix = db_session.execute(
                select(Organization).where(
                    func.lower(Organization.slug) == slug_prefix,
                    Organization.is_active.is_(True),
                )
            ).scalar_one_or_none()
            if org_by_prefix is not None:
                return org_by_prefix.id
    except SQLAlchemyError:
        logger.debug("Skipping SQLite domain-to-org lookup; table unavailable.")
    return None


def _resolve_membership_from_db(
    db_session: Session, org_id: str, email: str
) -> tuple[str, Literal["admin", "curator", "member"]] | None:
    if _is_postgres_session(db_session):
        row = db_session.execute(
            text(
                "SELECT org_id, role FROM public.uncode_resolve_org_membership(:org_id, :email)"
            ),
            {"org_id": org_id, "email": email},
        ).first()
        if row is not None and row[0]:
            return str(row[0]), _normalize_role(row[1])
        return None

    try:
        membership = db_session.execute(
            select(OrgMembership)
            .join(Organization, Organization.id == OrgMembership.org_id)
            .where(
                OrgMembership.org_id == org_id,
                func.lower(OrgMembership.user_email) == email.lower(),
                Organization.is_active.is_(True),
            )
        ).scalar_one_or_none()
        if membership is not None:
            return membership.org_id, _normalize_role(membership.role)
    except SQLAlchemyError:
        logger.debug("Skipping SQLite membership lookup; table unavailable.")
    return None


class JWKSJwtVerifier:
    """Verifies Clerk and Google OIDC Bearer JWTs using RS256/ES256 JWKS keys."""

    def __init__(
        self,
        *,
        clerk_jwks_url: str | None = None,
        clerk_issuer: str | None = None,
        clerk_audience: str | None = None,
        google_jwks_url: str | None = None,
        google_issuers: tuple[str, ...] = DEFAULT_GOOGLE_ISSUERS,
        google_client_id: str | None = None,
        jwks_fetcher: Callable[[str], dict[str, Any]] | None = None,
        jwks_by_issuer: dict[str, Any] | None = None,
        allowed_algorithms: tuple[str, ...] = DEFAULT_ALLOWED_ALGORITHMS,
    ) -> None:
        self.clerk_jwks_url = (
            clerk_jwks_url
            if clerk_jwks_url is not None
            else (os.environ.get("CLERK_JWKS_URL") or None)
        )
        self.clerk_issuer = (
            clerk_issuer
            if clerk_issuer is not None
            else (os.environ.get("CLERK_ISSUER") or None)
        )
        self.clerk_audience = (
            clerk_audience
            if clerk_audience is not None
            else (os.environ.get("CLERK_AUDIENCE") or None)
        )
        self.google_jwks_url = (
            google_jwks_url
            if google_jwks_url is not None
            else (os.environ.get("GOOGLE_OIDC_JWKS_URL") or DEFAULT_GOOGLE_JWKS_URL)
        )
        self.google_issuers = google_issuers
        self.google_client_id = (
            google_client_id
            if google_client_id is not None
            else (os.environ.get("GOOGLE_OIDC_CLIENT_ID") or None)
        )
        self.jwks_fetcher = jwks_fetcher
        self.jwks_by_issuer = (
            dict(jwks_by_issuer) if jwks_by_issuer is not None else None
        )
        self.allowed_algorithms = allowed_algorithms
        self._jwk_clients: dict[str, jwt.PyJWKClient] = {}

    def _identify_provider(
        self, issuer: str
    ) -> tuple[Literal["clerk", "google"], str | None, str | None]:
        if issuer in self.google_issuers:
            if not self.google_client_id:
                raise OnyxError(
                    OnyxErrorCode.UNAUTHENTICATED,
                    "GOOGLE_OIDC_CLIENT_ID is not configured.",
                )
            return "google", self.google_client_id, self.google_jwks_url

        if self.clerk_issuer is not None and issuer == self.clerk_issuer:
            return "clerk", self.clerk_audience, self.clerk_jwks_url

        if (
            self.clerk_issuer is None
            and self.jwks_by_issuer is not None
            and issuer in self.jwks_by_issuer
        ):
            return "clerk", self.clerk_audience, self.clerk_jwks_url

        raise OnyxError(
            OnyxErrorCode.UNAUTHENTICATED,
            "Untrusted token issuer.",
        )

    def _resolve_signing_key(
        self,
        *,
        token: str,
        header: dict[str, Any],
        issuer: str,
        jwks_url: str | None,
    ) -> Any:
        kid_raw = header.get("kid")
        kid = str(kid_raw) if isinstance(kid_raw, str) and kid_raw else None

        if self.jwks_by_issuer is not None:
            if issuer in self.jwks_by_issuer:
                return _extract_key_from_entry(self.jwks_by_issuer[issuer], kid)
            if jwks_url and jwks_url in self.jwks_by_issuer:
                return _extract_key_from_entry(self.jwks_by_issuer[jwks_url], kid)

        if self.jwks_fetcher is not None:
            fetch_target = jwks_url or issuer
            try:
                jwks_payload = self.jwks_fetcher(fetch_target)
            except OnyxError:
                raise
            except Exception as exc:
                raise OnyxError(
                    OnyxErrorCode.UNAUTHENTICATED,
                    "Failed to fetch JWKS signing keys.",
                ) from exc
            return _extract_key_from_jwk_set(jwks_payload, kid)

        if not jwks_url:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "JWKS URL is not configured for token issuer.",
            )

        client = self._jwk_clients.get(jwks_url)
        if client is None:
            client = jwt.PyJWKClient(jwks_url)
            self._jwk_clients[jwks_url] = client
        try:
            return client.get_signing_key_from_jwt(token).key
        except jwt.PyJWTError as exc:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Unable to resolve token signing key from JWKS.",
            ) from exc

    def _decode_and_verify(
        self, token: str
    ) -> tuple[Literal["clerk", "google"], dict[str, Any]]:
        if not token or not token.strip():
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Missing authentication token.",
            )

        try:
            header = jwt.get_unverified_header(token)
            unverified_claims = jwt.decode(
                token,
                options={"verify_signature": False},
            )
        except jwt.PyJWTError as exc:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Malformed JWT token.",
            ) from exc

        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in self.allowed_algorithms:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Unsupported JWT signing algorithm.",
            )

        issuer = unverified_claims.get("iss")
        if not isinstance(issuer, str) or not issuer.strip():
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "JWT token is missing issuer claim.",
            )

        provider, expected_audience, jwks_url = self._identify_provider(issuer)
        signing_key = self._resolve_signing_key(
            token=token,
            header=header,
            issuer=issuer,
            jwks_url=jwks_url,
        )

        decode_options: Options = {
            "require": ["exp", "sub"],
            "verify_signature": True,
            "verify_exp": True,
            "verify_iat": True,
            "verify_iss": True,
            "verify_aud": expected_audience is not None,
        }
        try:
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=list(self.allowed_algorithms),
                issuer=issuer,
                audience=expected_audience,
                options=decode_options,
            )
        except jwt.PyJWTError as exc:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Invalid or expired authentication token.",
            ) from exc

        if not isinstance(claims, dict):
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Invalid JWT claims payload.",
            )
        return provider, claims

    def _build_clerk_principal(
        self,
        *,
        subject: str,
        claims: dict[str, Any],
        requested_org_id: str | None,
        db_session: Session | None,
    ) -> UncodePrincipal:
        raw_org_id = claims.get("org_id")
        if not raw_org_id and isinstance(claims.get("o"), dict):
            raw_org_id = claims["o"].get("id")

        if not isinstance(raw_org_id, str) or not raw_org_id.strip():
            raise OnyxError(
                OnyxErrorCode.UNAUTHORIZED,
                "Clerk token does not include an organization claim.",
            )
        raw_org_id = raw_org_id.strip()

        if db_session is not None:
            resolved_org_id = _resolve_clerk_org_from_db(db_session, raw_org_id)
            if resolved_org_id is None:
                raise OnyxError(
                    OnyxErrorCode.UNAUTHORIZED,
                    "Organization is inactive or not registered.",
                )
            org_id = validate_org_id(resolved_org_id)
        else:
            org_id = validate_org_id(raw_org_id)

        if requested_org_id is not None and requested_org_id.strip():
            requested_clean = validate_org_id(requested_org_id.strip())
            if requested_clean != org_id:
                raise OnyxError(
                    OnyxErrorCode.UNAUTHORIZED,
                    "Requested organization does not match authenticated Clerk organization.",
                )

        raw_role = claims.get("org_role")
        if raw_role is None and isinstance(claims.get("o"), dict):
            raw_role = claims["o"].get("rol")
        role = _normalize_role(raw_role)

        email_raw = claims.get("email") or claims.get("email_address") or ""
        email = str(email_raw).strip()

        return UncodePrincipal(
            subject=subject,
            email=email,
            org_id=org_id,
            role=role,
            provider="clerk",
            claims=claims,
        )

    def _build_google_principal(
        self,
        *,
        subject: str,
        claims: dict[str, Any],
        requested_org_id: str | None,
        db_session: Session | None,
    ) -> UncodePrincipal:
        if claims.get("email_verified") is not True:
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Google account email must be verified.",
            )

        email_raw = claims.get("email")
        if not isinstance(email_raw, str) or not email_raw.strip():
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "Google OIDC token is missing email claim.",
            )
        email = email_raw.strip()

        candidate_org_id: str | None = None
        if requested_org_id is not None and requested_org_id.strip():
            candidate_org_id = validate_org_id(requested_org_id.strip())
        elif isinstance(claims.get("org_id"), str) and claims["org_id"].strip():
            candidate_org_id = validate_org_id(claims["org_id"].strip())
        elif isinstance(claims.get("hd"), str) and claims["hd"].strip():
            hd = claims["hd"].strip()
            if db_session is not None:
                resolved = _resolve_org_id_by_domain_from_db(db_session, hd)
                if resolved is not None:
                    candidate_org_id = validate_org_id(resolved)
            if candidate_org_id is None:
                try:
                    candidate_org_id = validate_org_id(hd)
                except OnyxError:
                    candidate_org_id = None

        if candidate_org_id is None:
            raise OnyxError(
                OnyxErrorCode.UNAUTHORIZED,
                "Organization context could not be resolved for Google OIDC token.",
            )

        if db_session is None:
            raise OnyxError(
                OnyxErrorCode.UNAUTHORIZED,
                "Organization membership cannot be verified without a database session.",
            )

        membership = _resolve_membership_from_db(db_session, candidate_org_id, email)
        if membership is None:
            raise OnyxError(
                OnyxErrorCode.UNAUTHORIZED,
                "User is not an authorized member of the requested organization.",
            )

        verified_org_id, role = membership
        return UncodePrincipal(
            subject=subject,
            email=email,
            org_id=validate_org_id(verified_org_id),
            role=role,
            provider="google",
            claims=claims,
        )

    def verify_token(
        self,
        token: str,
        *,
        requested_org_id: str | None = None,
        db_session: Session | None = None,
    ) -> UncodePrincipal:
        """Verify a Clerk or Google OIDC JWT and resolve the tenant-scoped principal."""
        provider, claims = self._decode_and_verify(token)

        subject_raw = claims.get("sub")
        if not isinstance(subject_raw, str) or not subject_raw.strip():
            raise OnyxError(
                OnyxErrorCode.UNAUTHENTICATED,
                "JWT token is missing subject claim.",
            )
        subject = subject_raw.strip()

        if provider == "clerk":
            return self._build_clerk_principal(
                subject=subject,
                claims=claims,
                requested_org_id=requested_org_id,
                db_session=db_session,
            )

        return self._build_google_principal(
            subject=subject,
            claims=claims,
            requested_org_id=requested_org_id,
            db_session=db_session,
        )
