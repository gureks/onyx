import re
from datetime import datetime, timezone
from urllib.parse import urlparse
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import Boolean, DateTime, String, Text, Uuid, func, true
from sqlalchemy.orm import Mapped, mapped_column

from onyx.db.models import Base

DEFAULT_APP_NAME = "Uncode"
DEFAULT_PRIMARY_COLOR = "#0F172A"
DEFAULT_ACCENT_COLOR = "#2563EB"

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_DOMAIN_HOSTNAME_RE = re.compile(
    r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$"
)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_ALLOWED_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif|x-icon|vnd\.microsoft\.icon);base64,[A-Za-z0-9+/=]+$",
    re.IGNORECASE,
)


def _validate_hex_color(value: str) -> str:
    stripped = value.strip()
    if not _HEX_COLOR_RE.match(stripped):
        raise ValueError("Color must be a 6-digit hex code like #0F172A.")
    return stripped


def _validate_safe_asset_url(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None

    lowered = stripped.lower()
    if lowered.startswith("data:image/"):
        if _ALLOWED_DATA_IMAGE_RE.match(stripped):
            return stripped
        raise ValueError(
            "Only base64-encoded raster data:image/ URLs (png, jpeg, jpg, webp, gif, x-icon, vnd.microsoft.icon) are permitted."
        )

    if lowered.startswith(("https://", "http://")):
        parsed = urlparse(stripped)
        if not parsed.netloc:
            raise ValueError("Asset URL must include a valid host.")
        return stripped

    if stripped.startswith("/") and not stripped.startswith("//"):
        return stripped

    raise ValueError(
        "Asset URL must use https://, http://, data:image/, or a relative / path."
    )


def validate_custom_domain(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip().lower()
    if not stripped:
        return None
    if len(stripped) > 255 or not _DOMAIN_HOSTNAME_RE.match(stripped):
        raise ValueError("custom_domain must be a valid DNS hostname without scheme or path.")
    return stripped


def normalize_lookup_domain(domain: str | None) -> str | None:
    if domain is None:
        return None
    stripped = domain.strip().lower()
    if not stripped:
        return None
    host = stripped.split(":", 1)[0]
    if not host or "/" in host or not _DOMAIN_HOSTNAME_RE.match(host):
        return None
    return host


class BrandConfig(Base):
    __tablename__ = "uncode_brand_config"

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    org_id: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    app_name: Mapped[str] = mapped_column(
        String(120),
        nullable=False,
        default=DEFAULT_APP_NAME,
        server_default=DEFAULT_APP_NAME,
    )
    logo_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    favicon_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    primary_color: Mapped[str] = mapped_column(
        String(7),
        nullable=False,
        default=DEFAULT_PRIMARY_COLOR,
        server_default=DEFAULT_PRIMARY_COLOR,
    )
    accent_color: Mapped[str] = mapped_column(
        String(7),
        nullable=False,
        default=DEFAULT_ACCENT_COLOR,
        server_default=DEFAULT_ACCENT_COLOR,
    )
    custom_domain: Mapped[str | None] = mapped_column(
        String(255), unique=True, index=True, nullable=True
    )
    support_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    hide_powered_by: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class BrandConfigUpsert(BaseModel):
    app_name: str = Field(default=DEFAULT_APP_NAME, min_length=1, max_length=120)
    logo_url: str | None = Field(default=None, max_length=2048)
    favicon_url: str | None = Field(default=None, max_length=2048)
    primary_color: str = Field(default=DEFAULT_PRIMARY_COLOR)
    accent_color: str = Field(default=DEFAULT_ACCENT_COLOR)
    custom_domain: str | None = Field(default=None, max_length=255)
    support_email: str | None = Field(default=None, max_length=255)
    hide_powered_by: bool = True

    @field_validator("app_name")
    @classmethod
    def _validate_app_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("app_name must not be empty.")
        return stripped

    @field_validator("logo_url", "favicon_url")
    @classmethod
    def _validate_urls(cls, value: str | None) -> str | None:
        return _validate_safe_asset_url(value)

    @field_validator("primary_color", "accent_color")
    @classmethod
    def _validate_colors(cls, value: str) -> str:
        return _validate_hex_color(value)

    @field_validator("custom_domain")
    @classmethod
    def _validate_domain(cls, value: str | None) -> str | None:
        return validate_custom_domain(value)

    @field_validator("support_email")
    @classmethod
    def _validate_support_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not _EMAIL_RE.match(stripped):
            raise ValueError("support_email must be a valid email address.")
        return stripped


class BrandConfigResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID | None = None
    org_id: str
    app_name: str = DEFAULT_APP_NAME
    logo_url: str | None = None
    favicon_url: str | None = None
    primary_color: str = DEFAULT_PRIMARY_COLOR
    accent_color: str = DEFAULT_ACCENT_COLOR
    custom_domain: str | None = None
    support_email: str | None = None
    hide_powered_by: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def default_for_org(cls, org_id: str = "default") -> "BrandConfigResponse":
        return cls(org_id=org_id)


class BrandConfigDeleteResponse(BaseModel):
    org_id: str
    deleted: bool
