"""Black-box unit and acceptance tests for white-label branding config & API (P1-W1-04)."""

import ast
import inspect
import sqlite3
from collections.abc import Generator
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import Table, create_engine, event
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.exc import InvalidRequestError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from uncode.auth import UncodePrincipal, get_current_uncode_user
from uncode.branding import (
    BrandConfig,
    BrandConfigResponse,
    BrandConfigUpsert,
    BrandingService,
)
from uncode.branding import (
    router as branding_router,
)
from uncode.tenancy import CURRENT_UNCODE_ORG_ID_CONTEXTVAR

from onyx.auth.users import current_user
from onyx.db.engine.sql_engine import get_session
from onyx.error_handling.exceptions import OnyxError, register_onyx_exception_handlers
from onyx.server.auth_check import PUBLIC_ENDPOINT_SPECS, check_router_auth


@compiles(PGUUID, "sqlite")
def _compile_pguuid_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "CHAR(36)"


@compiles(PGJSONB, "sqlite")
def _compile_jsonb_sqlite(_element: object, _compiler: object, **_kw: object) -> str:
    return "JSON"


class _StubCaller:
    def __init__(
        self,
        org_id: str,
        email: str = "admin@acme.com",
        role: Literal["admin", "curator", "member"] = "admin",
    ) -> None:
        self.id = uuid4()
        self.email = email
        self.org_id = org_id
        self.role: Literal["admin", "curator", "member"] = role
        self.is_active = True
        self.tenant_id = "public"


@pytest.fixture
def branding_db() -> Generator[Session, None, None]:
    engine: Engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _register_set_config(dbapi_connection: object, _: object) -> None:
        cast(sqlite3.Connection, dbapi_connection).create_function(
            "set_config", 3, lambda _name, val, _is_local: val
        )

    cast(Table, BrandConfig.__table__).create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _build_branding_app(
    db_session: Session,
    caller_ref: dict[str, _StubCaller] | None = None,
) -> FastAPI:
    app = FastAPI()
    register_onyx_exception_handlers(app)
    app.include_router(branding_router)
    app.dependency_overrides[get_session] = lambda: db_session
    if caller_ref is not None:
        app.dependency_overrides[current_user] = lambda: caller_ref["user"]

        def _override_uncode_user() -> UncodePrincipal:
            u = caller_ref["user"]
            return UncodePrincipal(
                subject=str(u.id),
                email=u.email,
                org_id=u.org_id,
                role=u.role,
                provider="clerk",
                claims={},
            )

        app.dependency_overrides[get_current_uncode_user] = _override_uncode_user
    return app


def _call_service(
    fn: Any,
    db_session: Session,
    **kwargs: Any,
) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    call_kwargs = dict(kwargs)
    for db_param in ("db_session", "session", "db"):
        if db_param in params:
            call_kwargs[db_param] = db_session
            return fn(**call_kwargs)
    return fn(db_session, **call_kwargs)


def test_brand_config_upsert_defaults_and_valid_payload() -> None:
    default_cfg = BrandConfigUpsert()
    assert default_cfg.app_name == "Uncode"
    assert default_cfg.primary_color == "#0F172A"
    assert default_cfg.accent_color == "#2563EB"
    assert default_cfg.hide_powered_by is True

    default_resp = BrandConfigResponse.default_for_org("org_demo")
    assert default_resp.org_id == "org_demo"
    assert default_resp.app_name == "Uncode"
    assert default_resp.primary_color == "#0F172A"

    valid = BrandConfigUpsert(
        app_name="Acme AI",
        logo_url="https://cdn.acme.com/logo.svg",
        favicon_url="/assets/favicon.ico",
        primary_color="#1e293b",
        accent_color="#10B981",
        custom_domain="AI.ACME.COM",
        support_email="support@acme.com",
        hide_powered_by=False,
    )
    assert valid.app_name == "Acme AI"
    assert valid.custom_domain == "ai.acme.com"

    data_img = BrandConfigUpsert(logo_url="data:image/png;base64,iVBORw0KGgo=")
    assert data_img.logo_url is not None


@pytest.mark.parametrize(
    "bad_color",
    [
        "red",
        "#FFF",
        "0F172A",
        "#GGGGGG",
        "#1234567",
        "",
    ],
)
def test_brand_config_upsert_rejects_invalid_hex_colors(bad_color: str) -> None:
    with pytest.raises(ValidationError):
        BrandConfigUpsert(primary_color=bad_color)
    with pytest.raises(ValidationError):
        BrandConfigUpsert(accent_color=bad_color)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "javascript:alert(1)",
        "JAVASCRIPT:alert(document.cookie)",
        "  javascript:void(0)",
        "vbscript:msgbox(1)",
        "data:text/html,<script>alert(1)</script>",
        "data:image/svg+xml,<svg onload=alert(1)>",
        "data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+PC9zdmc+",
        "data:image/svg+xml;utf8,<svg></svg>",
        "data:image/png,<script>alert(1)</script>",
        "//evil.example.com/logo.png",
    ],
)
def test_brand_config_upsert_rejects_xss_and_unsafe_urls(unsafe_url: str) -> None:
    with pytest.raises(ValidationError):
        BrandConfigUpsert(logo_url=unsafe_url)
    with pytest.raises(ValidationError):
        BrandConfigUpsert(favicon_url=unsafe_url)


def test_branding_service_crud_org_isolation_and_domain_conflict(
    branding_db: Session,
) -> None:
    db = branding_db
    service = BrandingService()

    # Initially empty for org_alpha
    initial = _call_service(service.get_brand_config, db, org_id="org_alpha")
    assert initial is None or initial.app_name == "Uncode"

    # Upsert for org_alpha
    upserted_a = _call_service(
        service.upsert_brand_config,
        db,
        org_id="org_alpha",
        payload=BrandConfigUpsert(
            app_name="Alpha Knowledge",
            logo_url="https://alpha.example.com/logo.png",
            primary_color="#112233",
            accent_color="#445566",
            custom_domain="docs.alpha.example.com",
            support_email="help@alpha.example.com",
            hide_powered_by=True,
        ),
    )
    assert upserted_a.org_id == "org_alpha"
    assert upserted_a.app_name == "Alpha Knowledge"

    # Upsert for org_beta must not overwrite org_alpha
    _call_service(
        service.upsert_brand_config,
        db,
        org_id="org_beta",
        payload=BrandConfigUpsert(
            app_name="Beta Brain",
            custom_domain="docs.beta.example.com",
        ),
    )

    # Duplicate custom_domain owned by another org must raise conflict
    with pytest.raises(OnyxError) as exc_info:
        _call_service(
            service.upsert_brand_config,
            db,
            org_id="org_beta",
            payload=BrandConfigUpsert(
                app_name="Beta Hijack",
                custom_domain="docs.alpha.example.com",
            ),
        )
    assert exc_info.value.status_code == 409

    fetched_a = _call_service(service.get_brand_config, db, org_id="org_alpha")
    fetched_b = _call_service(service.get_brand_config, db, org_id="org_beta")
    assert fetched_a is not None and fetched_a.app_name == "Alpha Knowledge"
    assert fetched_b is not None and fetched_b.app_name == "Beta Brain"

    # Public domain lookup resolves exact org branding
    domain_param = (
        "domain"
        if "domain" in inspect.signature(service.get_brand_config_by_domain).parameters
        else "custom_domain"
    )
    by_domain = _call_service(
        service.get_brand_config_by_domain,
        db,
        **{domain_param: "docs.alpha.example.com"},
    )
    assert by_domain is not None
    assert by_domain.app_name == "Alpha Knowledge"
    assert by_domain.org_id == "org_alpha"

    # Deleting org_alpha returns True and leaves org_beta intact
    deleted = _call_service(service.delete_brand_config, db, org_id="org_alpha")
    assert deleted is True
    deleted_again = _call_service(service.delete_brand_config, db, org_id="org_alpha")
    assert deleted_again is False

    after_del_a = _call_service(service.get_brand_config, db, org_id="org_alpha")
    after_del_b = _call_service(service.get_brand_config, db, org_id="org_beta")
    assert after_del_a is None or after_del_a.app_name == "Uncode"
    assert after_del_b is not None and after_del_b.app_name == "Beta Brain"


def test_branding_api_crud_scoping_and_public_domain_lookup(
    branding_db: Session,
) -> None:
    db = branding_db
    caller_ref = {"user": _StubCaller(org_id="org_acme")}
    app = _build_branding_app(db, caller_ref=caller_ref)

    with TestClient(app) as client:
        # Missing domain & org_id on /public never leaks tenant branding (returns 400 or default Uncode)
        missing_public_resp = client.get("/uncode/branding/public")
        assert missing_public_resp.status_code in (200, 400)
        if missing_public_resp.status_code == 200:
            assert missing_public_resp.json()["app_name"] == "Uncode"

        # Empty/invalid principal.org_id on private /uncode/branding must fail cleanly (400)
        caller_ref["user"] = _StubCaller(org_id="")
        invalid_org_resp = client.get("/uncode/branding")
        assert invalid_org_resp.status_code == 400
        caller_ref["user"] = _StubCaller(org_id="org_acme")

        # Create/update branding for org_acme
        put_resp = client.put(
            "/uncode/branding",
            headers={"X-Uncode-Org-Id": "org_acme"},
            json={
                "app_name": "Acme Intel",
                "logo_url": "https://cdn.acme.com/logo.png",
                "favicon_url": "https://cdn.acme.com/fav.ico",
                "primary_color": "#0F172A",
                "accent_color": "#EC4899",
                "custom_domain": "intel.acme.com",
                "support_email": "ops@acme.com",
                "hide_powered_by": True,
            },
        )
        assert put_resp.status_code == 200
        body = put_resp.json()
        BrandConfigResponse.model_validate(body)
        assert body["org_id"] == "org_acme"
        assert body["app_name"] == "Acme Intel"
        assert body["accent_color"] == "#EC4899"
        assert body["custom_domain"] == "intel.acme.com"

        get_resp = client.get(
            "/uncode/branding",
            headers={"X-Uncode-Org-Id": "org_acme"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["app_name"] == "Acme Intel"

        # Switch caller to org_other: must NOT see Acme Intel
        caller_ref["user"] = _StubCaller(org_id="org_other", email="admin@other.com")
        other_get = client.get(
            "/uncode/branding",
            headers={"X-Uncode-Org-Id": "org_other"},
        )
        assert other_get.status_code == 200
        assert other_get.json()["app_name"] == "Uncode"
        assert other_get.json()["org_id"] == "org_other"

        # Claiming org_acme's custom_domain from org_other returns 409 CONFLICT
        conflict_resp = client.put(
            "/uncode/branding",
            headers={"X-Uncode-Org-Id": "org_other"},
            json={"app_name": "Other", "custom_domain": "intel.acme.com"},
        )
        assert conflict_resp.status_code == 409

        # Reject invalid color & XSS logo URL via HTTP
        bad_color_resp = client.put(
            "/uncode/branding",
            headers={"X-Uncode-Org-Id": "org_other"},
            json={"app_name": "Other", "primary_color": "not-a-hex"},
        )
        assert bad_color_resp.status_code in (400, 422)

        xss_resp = client.put(
            "/uncode/branding",
            headers={"X-Uncode-Org-Id": "org_other"},
            json={"app_name": "Other", "logo_url": "javascript:alert(1)"},
        )
        assert xss_resp.status_code in (400, 422)

        # Public domain lookup returns Acme Intel without needing org header
        pub_resp = client.get(
            "/uncode/branding/public", params={"domain": "intel.acme.com"}
        )
        assert pub_resp.status_code == 200
        assert pub_resp.json()["app_name"] == "Acme Intel"
        assert pub_resp.json()["accent_color"] == "#EC4899"

        # Public org_id lookup also resolves Acme Intel
        pub_org_resp = client.get(
            "/uncode/branding/public", params={"org_id": "org_acme"}
        )
        assert pub_org_resp.status_code == 200
        assert pub_org_resp.json()["app_name"] == "Acme Intel"

        # Unknown domain never leaks Acme Intel
        unknown_pub = client.get(
            "/uncode/branding/public",
            params={"domain": "unknown.example.org"},
        )
        assert unknown_pub.status_code in (200, 404)
        if unknown_pub.status_code == 200:
            assert unknown_pub.json()["app_name"] == "Uncode"

        # Delete org_acme branding (via contextvar fallback when header omitted)
        caller_ref["user"] = _StubCaller(org_id="org_acme")
        token_del = CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set("org_acme")
        try:
            del_resp = client.delete("/uncode/branding")
            assert del_resp.status_code == 200
            assert del_resp.json()["org_id"] == "org_acme"
            assert del_resp.json()["deleted"] is True
        finally:
            CURRENT_UNCODE_ORG_ID_CONTEXTVAR.reset(token_del)

        after_del_pub = client.get(
            "/uncode/branding/public",
            params={"domain": "intel.acme.com"},
        )
        assert after_del_pub.status_code in (200, 404)
        if after_del_pub.status_code == 200:
            assert after_del_pub.json()["app_name"] == "Uncode"


def test_branding_private_routes_require_auth_while_public_allows_anonymous(
    branding_db: Session,
) -> None:
    db = branding_db
    # Override current_user to simulate unauthenticated request (401/403)
    app = _build_branding_app(db, caller_ref=None)

    with TestClient(app) as client:
        for method, path in (
            ("GET", "/uncode/branding"),
            ("PUT", "/uncode/branding"),
            ("DELETE", "/uncode/branding"),
        ):
            resp = client.request(
                method,
                path,
                headers={"X-Uncode-Org-Id": "org_acme"},
                json={"app_name": "Anon"} if method == "PUT" else None,
            )
            assert resp.status_code in (401, 403), (
                f"{method} {path} unexpectedly returned {resp.status_code} without auth"
            )

        pub = client.get("/uncode/branding/public", params={"domain": "missing.test"})
        assert pub.status_code in (200, 404)


def test_branding_router_passes_onyx_auth_check_and_public_endpoint_specs() -> None:
    assert ("/uncode/branding/public", {"GET"}) in PUBLIC_ENDPOINT_SPECS
    app = FastAPI()
    app.include_router(branding_router)
    check_router_auth(app)


def test_alembic_u0002_branding_migration_contract() -> None:
    backend_root = Path(__file__).resolve().parents[3]
    migration_path = backend_root / "alembic" / "versions" / "u0002_uncode_branding.py"
    assert migration_path.exists(), f"Missing migration: {migration_path}"

    source = migration_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assignments: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                assignments[target.id] = node.value.value

    assert assignments.get("revision") == "u0002_branding"
    assert assignments.get("down_revision") == "u0001_tenancy"
    assert "uncode_brand_config" in source
    assert "ENABLE ROW LEVEL SECURITY" in source or "rls_policy_sql" in source
    assert "uncode_app" in source


def test_upsert_brand_config_flushes_and_refreshes_before_commit_under_tx_local_rls(
    branding_db: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-R3-001 regression: refresh() must run inside the active tenant tx before commit()."""
    from uncode.branding import service as branding_service_mod

    db = branding_db
    service = BrandingService()
    active_tenant = {"val": ""}
    call_order: list[str] = []

    def _fake_set_tx_tenant(_session: Session, org_id: str) -> None:
        active_tenant["val"] = org_id

    monkeypatch.setattr(
        branding_service_mod, "set_transaction_tenant", _fake_set_tx_tenant
    )

    orig_flush = db.flush
    orig_refresh = db.refresh
    orig_commit = db.commit

    def _tracked_flush(*args: Any, **kwargs: Any) -> None:
        call_order.append("flush")
        orig_flush(*args, **kwargs)

    def _tracked_refresh(instance: object, *args: Any, **kwargs: Any) -> None:
        call_order.append("refresh")
        if active_tenant["val"] != "org_rls":
            raise InvalidRequestError(
                f"Could not refresh instance '{instance!r}'"
            )
        orig_refresh(instance, *args, **kwargs)

    def _tracked_commit() -> None:
        call_order.append("commit")
        orig_commit()
        # Simulate PostgreSQL set_config(..., is_local=true) clearing on COMMIT
        active_tenant["val"] = ""

    monkeypatch.setattr(db, "flush", _tracked_flush)
    monkeypatch.setattr(db, "refresh", _tracked_refresh)
    monkeypatch.setattr(db, "commit", _tracked_commit)

    # 1. Initial insert
    created = service.upsert_brand_config(
        db,
        "org_rls",
        BrandConfigUpsert(app_name="RLS Tenant One", custom_domain="rls-one.test"),
    )
    assert created.org_id == "org_rls"
    assert created.app_name == "RLS Tenant One"
    assert created.custom_domain == "rls-one.test"
    assert call_order.count("commit") == 1
    assert call_order[-1] == "commit"
    assert call_order.index("flush") < call_order.index("refresh") < call_order.index("commit")
    assert active_tenant["val"] == ""

    # 2. Subsequent update
    call_order.clear()
    updated = service.upsert_brand_config(
        db,
        "org_rls",
        BrandConfigUpsert(app_name="RLS Tenant Updated", custom_domain="rls-one.test"),
    )
    assert updated.org_id == "org_rls"
    assert updated.app_name == "RLS Tenant Updated"
    assert call_order.count("commit") == 1
    assert call_order[-1] == "commit"
    assert call_order.index("flush") < call_order.index("refresh") < call_order.index("commit")
    assert active_tenant["val"] == ""
