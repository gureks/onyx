"""Black-box unit and acceptance tests for Clerk & Google OIDC JWT auth (P1-W2-01)."""

import json
import sqlite3
import time
from collections.abc import Generator
from types import SimpleNamespace
from typing import Any, cast

import jwt
import jwt.algorithms as jwt_algorithms
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Table, create_engine, event
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from uncode.auth import (
    JWKSJwtVerifier,
    UncodePrincipal,
    get_current_uncode_user,
    get_uncode_rls_session,
)
from uncode.tenancy import (
    CURRENT_UNCODE_ORG_ID_CONTEXTVAR,
    Organization,
    OrgMembership,
    TenantRLSMiddleware,
    get_current_uncode_org_id,
)

from onyx.error_handling.exceptions import (
    OnyxError,
    register_onyx_exception_handlers,
)
from onyx.server.auth_check import check_router_auth

CLERK_ISSUER = "https://clerk.uncode.test"
GOOGLE_ISSUER = "https://accounts.google.com"
GOOGLE_CLIENT_ID = "test-google-client-id.apps.googleusercontent.com"


@compiles(PGUUID, "sqlite")
def _compile_pguuid_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "CHAR(36)"


@compiles(PGJSONB, "sqlite")
def _compile_jsonb_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "JSON"


def _generate_rsa_keypair(kid: str) -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rsa_alg = cast(Any, jwt_algorithms).RSAAlgorithm
    jwk_dict = json.loads(rsa_alg.to_jwk(private_key.public_key()))
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return private_key, jwk_dict


def _generate_ec_keypair(kid: str) -> tuple[ec.EllipticCurvePrivateKey, dict[str, Any]]:
    private_key = ec.generate_private_key(ec.SECP256R1())
    ec_alg = cast(Any, jwt_algorithms).ECAlgorithm
    jwk_dict = json.loads(ec_alg.to_jwk(private_key.public_key()))
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "ES256"
    return private_key, jwk_dict


@pytest.fixture
def auth_db() -> Generator[tuple[Session, list[tuple[str, str, bool]]], None, None]:
    rls_calls: list[tuple[str, str, bool]] = []
    engine: Engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _register_set_config(dbapi_connection: object, _: object) -> None:
        def _set_config(name: str, val: str, is_local: int | bool) -> str:
            rls_calls.append((name, val, bool(is_local)))
            return val

        cast(sqlite3.Connection, dbapi_connection).create_function(
            "set_config", 3, _set_config
        )

    for model in (Organization, OrgMembership):
        cast(Table, model.__table__).create(bind=engine)

    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    session.add(
        Organization(
            id="org_acme",
            slug="acme",
            name="Acme Corp",
            clerk_org_id="org_clerk_acme",
            is_active=True,
        )
    )
    session.add(
        Organization(
            id="org_beta",
            slug="beta.com",
            name="Beta Inc",
            clerk_org_id="org_clerk_beta",
            is_active=True,
        )
    )
    session.add(
        OrgMembership(
            org_id="org_acme",
            user_email="alice@acme.com",
            external_user_id="user_alice",
            role="admin",
        )
    )
    session.add(
        OrgMembership(
            org_id="org_beta",
            user_email="bob@beta.com",
            external_user_id="user_bob",
            role="curator",
        )
    )
    session.commit()
    try:
        yield session, rls_calls
    finally:
        session.close()
        engine.dispose()


def _make_verifier(
    clerk_jwks: list[dict[str, Any]],
    google_jwks: list[dict[str, Any]],
) -> JWKSJwtVerifier:
    jwks_map = {
        CLERK_ISSUER: {"keys": clerk_jwks},
        GOOGLE_ISSUER: {"keys": google_jwks},
        "accounts.google.com": {"keys": google_jwks},
    }
    return JWKSJwtVerifier(
        clerk_issuer=CLERK_ISSUER,
        google_client_id=GOOGLE_CLIENT_ID,
        jwks_by_issuer=jwks_map,
    )


def test_clerk_rs256_and_es256_verification_and_role_normalization(
    auth_db: tuple[Session, list[tuple[str, str, bool]]],
) -> None:
    db, _ = auth_db
    rsa_priv, rsa_jwk = _generate_rsa_keypair("clerk-rsa-1")
    ec_priv, ec_jwk = _generate_ec_keypair("clerk-ec-1")
    verifier = _make_verifier([rsa_jwk, ec_jwk], [])

    now = int(time.time())
    rs_token = jwt.encode(
        {
            "sub": "user_clerk_1",
            "email": "alice@acme.com",
            "iss": CLERK_ISSUER,
            "iat": now,
            "exp": now + 300,
            "org_id": "org_clerk_acme",
            "org_role": "org:admin",
        },
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "clerk-rsa-1"},
    )
    principal = verifier.verify_token(rs_token, db_session=db)
    assert isinstance(principal, UncodePrincipal)
    assert principal.provider == "clerk"
    assert principal.org_id == "org_acme"
    assert principal.role == "admin"
    assert principal.email == "alice@acme.com"

    # Also support Clerk v2 nested "o": {"id": ..., "rol": ...} claim with ES256
    ec_token = jwt.encode(
        {
            "sub": "user_clerk_2",
            "email": "bob@beta.com",
            "iss": CLERK_ISSUER,
            "iat": now,
            "exp": now + 300,
            "o": {"id": "org_clerk_beta", "rol": "curator"},
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "clerk-ec-1"},
    )
    ec_principal = verifier.verify_token(ec_token, db_session=db)
    assert ec_principal.provider == "clerk"
    assert ec_principal.org_id == "org_beta"
    assert ec_principal.role == "curator"


def test_google_oidc_requires_email_verified_and_org_membership(
    auth_db: tuple[Session, list[tuple[str, str, bool]]],
) -> None:
    db, _ = auth_db
    google_priv, google_jwk = _generate_rsa_keypair("google-rsa-1")
    verifier = _make_verifier([], [google_jwk])

    now = int(time.time())
    unverified_token = jwt.encode(
        {
            "sub": "g_1",
            "email": "alice@acme.com",
            "email_verified": False,
            "iss": GOOGLE_ISSUER,
            "aud": GOOGLE_CLIENT_ID,
            "iat": now,
            "exp": now + 300,
        },
        google_priv,
        algorithm="RS256",
        headers={"kid": "google-rsa-1"},
    )
    with pytest.raises(OnyxError) as unverified_exc:
        verifier.verify_token(
            unverified_token, db_session=db, requested_org_id="org_acme"
        )
    assert unverified_exc.value.status_code == 401

    # Verified Google user who IS a member of org_acme succeeds
    valid_token = jwt.encode(
        {
            "sub": "g_1",
            "email": "alice@acme.com",
            "email_verified": True,
            "iss": GOOGLE_ISSUER,
            "aud": GOOGLE_CLIENT_ID,
            "iat": now,
            "exp": now + 300,
        },
        google_priv,
        algorithm="RS256",
        headers={"kid": "google-rsa-1"},
    )
    principal = verifier.verify_token(
        valid_token, db_session=db, requested_org_id="org_acme"
    )
    assert principal.provider == "google"
    assert principal.org_id == "org_acme"
    assert principal.role == "admin"

    # Verified Google user trying to access org_beta (not a member) gets 403
    with pytest.raises(OnyxError) as nonmember_exc:
        verifier.verify_token(valid_token, db_session=db, requested_org_id="org_beta")
    assert nonmember_exc.value.status_code == 403

    # Google hd domain resolution against Organization.slug ("beta.com" -> "org_beta")
    hd_token = jwt.encode(
        {
            "sub": "g_2",
            "email": "bob@beta.com",
            "email_verified": True,
            "hd": "beta.com",
            "iss": GOOGLE_ISSUER,
            "aud": GOOGLE_CLIENT_ID,
            "iat": now,
            "exp": now + 300,
        },
        google_priv,
        algorithm="RS256",
        headers={"kid": "google-rsa-1"},
    )
    hd_principal = verifier.verify_token(hd_token, db_session=db)
    assert hd_principal.org_id == "org_beta"
    assert hd_principal.role == "curator"


def test_invalid_expired_wrong_sig_and_wrong_issuer_tokens_return_401(
    auth_db: tuple[Session, list[tuple[str, str, bool]]],
) -> None:
    db, _ = auth_db
    rsa_priv, rsa_jwk = _generate_rsa_keypair("clerk-rsa-1")
    untrusted_priv, _ = _generate_rsa_keypair("clerk-rsa-1")
    verifier = _make_verifier([rsa_jwk], [])

    now = int(time.time())
    expired = jwt.encode(
        {
            "sub": "u1",
            "email": "alice@acme.com",
            "iss": CLERK_ISSUER,
            "org_id": "org_clerk_acme",
            "iat": now - 600,
            "exp": now - 10,
        },
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "clerk-rsa-1"},
    )
    wrong_issuer = jwt.encode(
        {
            "sub": "u1",
            "email": "alice@acme.com",
            "iss": "https://evil.issuer.example",
            "org_id": "org_clerk_acme",
            "iat": now,
            "exp": now + 300,
        },
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "clerk-rsa-1"},
    )
    wrong_sig = jwt.encode(
        {
            "sub": "u1",
            "email": "alice@acme.com",
            "iss": CLERK_ISSUER,
            "org_id": "org_clerk_acme",
            "iat": now,
            "exp": now + 300,
        },
        untrusted_priv,
        algorithm="RS256",
        headers={"kid": "clerk-rsa-1"},
    )

    for bad_token in ("", "not-a-jwt", expired, wrong_issuer, wrong_sig):
        with pytest.raises(OnyxError) as exc_info:
            verifier.verify_token(bad_token, db_session=db)
        assert exc_info.value.status_code == 401


def test_fastapi_auth_dependency_sets_context_and_rls_and_passes_auth_check(
    auth_db: tuple[Session, list[tuple[str, str, bool]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, _ = auth_db
    rsa_priv, rsa_jwk = _generate_rsa_keypair("clerk-rsa-1")
    verifier = _make_verifier([rsa_jwk], [])

    from onyx.db.engine.sql_engine import get_session

    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.add_middleware(TenantRLSMiddleware)

    @app.get("/uncode/auth-probe")
    def _probe(
        principal: UncodePrincipal = Depends(get_current_uncode_user),
        rls_db: Session = Depends(get_uncode_rls_session),
    ) -> dict[str, Any]:
        assert rls_db is db
        return {
            "org_id": principal.org_id,
            "ctx_org": get_current_uncode_org_id(),
            "role": principal.role,
        }

    # Startup auth guard must recognize get_current_uncode_user
    check_router_auth(app)

    import httpx
    import uncode.auth.dependencies as auth_deps

    app.dependency_overrides[get_session] = lambda: db
    monkeypatch.setenv("CLERK_ISSUER", CLERK_ISSUER)
    monkeypatch.setenv("CLERK_JWKS_URL", f"{CLERK_ISSUER}/.well-known/jwks.json")
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_a, **_kw: httpx.Response(200, json={"keys": [rsa_jwk]}),
    )
    for attr in ("get_default_jwt_verifier", "get_jwt_verifier"):
        if hasattr(auth_deps, attr):
            monkeypatch.setattr(auth_deps, attr, lambda: verifier)

    now = int(time.time())
    valid_token = jwt.encode(
        {
            "sub": "user_clerk_1",
            "email": "alice@acme.com",
            "iss": CLERK_ISSUER,
            "iat": now,
            "exp": now + 300,
            "org_id": "org_clerk_acme",
            "org_role": "org:admin",
        },
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "clerk-rsa-1"},
    )

    with TestClient(app) as client:
        # Missing Bearer header -> 401
        missing = client.get("/uncode/auth-probe")
        assert missing.status_code == 401

        # Malformed Bearer -> 401
        bad_hdr = client.get(
            "/uncode/auth-probe",
            headers={"Authorization": "Bearer invalid.token.here"},
        )
        assert bad_hdr.status_code == 401

        # Valid Clerk token -> 200 and contextvar active during handler, reset after
        ok = client.get(
            "/uncode/auth-probe",
            headers={"Authorization": f"Bearer {valid_token}"},
        )
        assert ok.status_code == 200
        assert ok.json() == {
            "org_id": "org_acme",
            "ctx_org": "org_acme",
            "role": "admin",
        }
        assert get_current_uncode_org_id() is None


@pytest.mark.asyncio
async def test_get_uncode_rls_session_executes_set_config_on_postgres_session() -> None:
    import inspect

    executed: list[tuple[str, dict[str, object]]] = []

    class _FakePGSession:
        def get_bind(self) -> object:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(
            self, stmt: object, params: dict[str, object] | None = None
        ) -> None:
            executed.append((str(stmt), params or {}))

    pg_session = _FakePGSession()
    principal = UncodePrincipal(
        subject="u_pg",
        email="alice@acme.com",
        org_id="org_pg_rls",
        role="admin",
        provider="clerk",
        claims={},
    )
    sig = inspect.signature(get_uncode_rls_session)
    kwargs: dict[str, object] = {"db_session": cast(Session, pg_session)}
    if "principal" in sig.parameters:
        kwargs["principal"] = principal

    token = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_pg_rls")
    try:
        rls_dep_fn: Any = get_uncode_rls_session
        dep_obj = rls_dep_fn(**kwargs)
        if inspect.isasyncgen(dep_obj):
            try:
                yielded = await anext(dep_obj)
            finally:
                await dep_obj.aclose()
        elif inspect.isgenerator(dep_obj):
            try:
                yielded = next(dep_obj)
            finally:
                dep_obj.close()
        elif inspect.isawaitable(dep_obj):
            yielded = await dep_obj
        else:
            yielded = dep_obj
        assert yielded is pg_session
        assert len(executed) == 1
        assert "set_config" in executed[0][0]
        assert executed[0][1].get("org_id") == "org_pg_rls"
    finally:
        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token)


def test_single_key_jwks_missing_kid_rejected_when_key_has_kid_allowed_when_kidless() -> (
    None
):
    priv, jwk_with_kid = _generate_rsa_keypair("single-k1")
    jwk_without_kid = {k: v for k, v in jwk_with_kid.items() if k != "kid"}

    now = int(time.time())
    token_no_kid = jwt.encode(
        {
            "sub": "u1",
            "email": "alice@acme.com",
            "iss": CLERK_ISSUER,
            "org_id": "org_acme",
            "iat": now,
            "exp": now + 300,
        },
        priv,
        algorithm="RS256",
    )

    verifier_with_kid = _make_verifier([jwk_with_kid], [])
    with pytest.raises(OnyxError) as exc_info:
        verifier_with_kid.verify_token(token_no_kid)
    assert exc_info.value.status_code == 401

    verifier_without_kid = _make_verifier([jwk_without_kid], [])
    principal = verifier_without_kid.verify_token(token_no_kid)
    assert principal.org_id == "org_acme"


def test_clerk_unknown_and_inactive_orgs_rejected_with_403_on_db(
    auth_db: tuple[Session, list[tuple[str, str, bool]]],
) -> None:
    db, _ = auth_db
    db.add(
        Organization(
            id="org_inactive",
            slug="inactive",
            name="Inactive Corp",
            clerk_org_id="org_clerk_inactive",
            is_active=False,
        )
    )
    db.commit()

    priv, jwk = _generate_rsa_keypair("clerk-rsa-1")
    verifier = _make_verifier([jwk], [])
    now = int(time.time())

    for bad_clerk_org in ("org_clerk_unknown", "org_clerk_inactive"):
        tok = jwt.encode(
            {
                "sub": "u1",
                "email": "alice@acme.com",
                "iss": CLERK_ISSUER,
                "org_id": bad_clerk_org,
                "iat": now,
                "exp": now + 300,
            },
            priv,
            algorithm="RS256",
            headers={"kid": "clerk-rsa-1"},
        )
        with pytest.raises(OnyxError) as exc_info:
            verifier.verify_token(tok, db_session=db)
        assert exc_info.value.status_code == 403


def test_google_oidc_requires_client_id_enforces_active_org_and_postgres_slug_hd(
    auth_db: tuple[Session, list[tuple[str, str, bool]]],
) -> None:
    db, _ = auth_db
    db.add(
        Organization(
            id="org_dormant",
            slug="dormant.com",
            name="Dormant Corp",
            clerk_org_id="org_clerk_dormant",
            is_active=False,
        )
    )
    db.add(
        OrgMembership(
            org_id="org_dormant",
            user_email="eve@dormant.com",
            external_user_id="user_eve",
            role="member",
        )
    )
    db.commit()

    google_priv, google_jwk = _generate_rsa_keypair("google-rsa-1")
    now = int(time.time())

    # 1) Missing google_client_id rejects Google OIDC token with 401 (never disables verify_aud)
    unconfigured_verifier = JWKSJwtVerifier(
        clerk_issuer=CLERK_ISSUER,
        google_client_id="",
        jwks_by_issuer={GOOGLE_ISSUER: {"keys": [google_jwk]}},
    )
    unconfigured_verifier.google_client_id = None
    g_tok = jwt.encode(
        {
            "sub": "g_1",
            "email": "alice@acme.com",
            "email_verified": True,
            "iss": GOOGLE_ISSUER,
            "aud": GOOGLE_CLIENT_ID,
            "iat": now,
            "exp": now + 300,
        },
        google_priv,
        algorithm="RS256",
        headers={"kid": "google-rsa-1"},
    )
    with pytest.raises(OnyxError) as unconf_exc:
        unconfigured_verifier.verify_token(g_tok, db_session=db, requested_org_id="org_acme")
    assert unconf_exc.value.status_code == 401

    # 2) Inactive organization membership on SQLite rejects with 403
    verifier = _make_verifier([], [google_jwk])
    dormant_tok = jwt.encode(
        {
            "sub": "g_dormant",
            "email": "eve@dormant.com",
            "email_verified": True,
            "iss": GOOGLE_ISSUER,
            "aud": GOOGLE_CLIENT_ID,
            "iat": now,
            "exp": now + 300,
        },
        google_priv,
        algorithm="RS256",
        headers={"kid": "google-rsa-1"},
    )
    with pytest.raises(OnyxError) as dormant_exc:
        verifier.verify_token(dormant_tok, db_session=db, requested_org_id="org_dormant")
    assert dormant_exc.value.status_code == 403

    # 3) PostgreSQL hd domain resolution falls back to uncode_resolve_org_by_slug when brand lookup returns None
    pg_queries: list[str] = []

    class _FakePGSlugSession:
        def get_bind(self) -> object:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(
            self, stmt: object, _params: dict[str, Any] | None = None
        ) -> object:
            sql = str(stmt)
            pg_queries.append(sql)
            if "uncode_resolve_brand_by_domain" in sql:
                return SimpleNamespace(first=lambda: None)
            if "uncode_resolve_org_by_slug" in sql:
                return SimpleNamespace(scalar_one_or_none=lambda: "org_beta")
            if "uncode_resolve_org_membership" in sql:
                return SimpleNamespace(first=lambda: ("org_beta", "curator"))
            return SimpleNamespace(first=lambda: None, scalar_one_or_none=lambda: None)

    hd_tok = jwt.encode(
        {
            "sub": "g_2",
            "email": "bob@beta.com",
            "email_verified": True,
            "hd": "beta.com",
            "iss": GOOGLE_ISSUER,
            "aud": GOOGLE_CLIENT_ID,
            "iat": now,
            "exp": now + 300,
        },
        google_priv,
        algorithm="RS256",
        headers={"kid": "google-rsa-1"},
    )
    pg_principal = verifier.verify_token(
        hd_tok, db_session=cast(Session, _FakePGSlugSession())
    )
    assert pg_principal.org_id == "org_beta"
    assert pg_principal.role == "curator"
    assert any("uncode_resolve_org_by_slug" in q for q in pg_queries)
