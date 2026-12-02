from datetime import datetime, timezone

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from onyx.error_handling.error_codes import OnyxErrorCode
from onyx.error_handling.exceptions import OnyxError
from onyx.utils.logger import setup_logger
from uncode.branding.models import (
    BrandConfig,
    BrandConfigResponse,
    BrandConfigUpsert,
    normalize_lookup_domain,
)
from uncode.tenancy.rls import set_transaction_tenant, validate_org_id

logger = setup_logger()


class BrandingService:
    """Organization-scoped CRUD and domain resolution for white-label branding."""

    @staticmethod
    def _is_postgres(db_session: Session) -> bool:
        bind = db_session.get_bind()
        return bind is not None and bind.dialect.name == "postgresql"

    def get_brand_config(
        self, db_session: Session, org_id: str
    ) -> BrandConfigResponse:
        validated_org_id = validate_org_id(org_id)
        set_transaction_tenant(db_session, validated_org_id)

        record = db_session.scalar(
            select(BrandConfig).where(BrandConfig.org_id == validated_org_id)
        )
        if record is None:
            return BrandConfigResponse.default_for_org(validated_org_id)
        return BrandConfigResponse.model_validate(record)

    def get_brand_config_by_domain(
        self, db_session: Session, domain: str
    ) -> BrandConfigResponse | None:
        normalized = normalize_lookup_domain(domain)
        if not normalized:
            return None

        if self._is_postgres(db_session):
            row = (
                db_session.execute(
                    text(
                        "SELECT org_id, app_name, logo_url, favicon_url, "
                        "primary_color, accent_color, custom_domain, "
                        "support_email, hide_powered_by "
                        "FROM uncode_resolve_brand_by_domain(:p_domain)"
                    ),
                    {"p_domain": normalized},
                )
                .mappings()
                .first()
            )
            if row is None:
                return None
            return BrandConfigResponse(
                org_id=str(row["org_id"]),
                app_name=str(row["app_name"]),
                logo_url=row["logo_url"],
                favicon_url=row["favicon_url"],
                primary_color=str(row["primary_color"]),
                accent_color=str(row["accent_color"]),
                custom_domain=row["custom_domain"],
                support_email=row["support_email"],
                hide_powered_by=bool(row["hide_powered_by"]),
            )

        record = db_session.scalar(
            select(BrandConfig).where(BrandConfig.custom_domain == normalized)
        )
        if record is None:
            return None
        return BrandConfigResponse.model_validate(record)

    def upsert_brand_config(
        self,
        db_session: Session,
        org_id: str,
        payload: BrandConfigUpsert,
    ) -> BrandConfigResponse:
        validated_org_id = validate_org_id(org_id)
        set_transaction_tenant(db_session, validated_org_id)

        record = db_session.scalar(
            select(BrandConfig).where(BrandConfig.org_id == validated_org_id)
        )
        if record is None:
            record = BrandConfig(
                org_id=validated_org_id,
                app_name=payload.app_name,
                logo_url=payload.logo_url,
                favicon_url=payload.favicon_url,
                primary_color=payload.primary_color,
                accent_color=payload.accent_color,
                custom_domain=payload.custom_domain,
                support_email=payload.support_email,
                hide_powered_by=payload.hide_powered_by,
            )
            db_session.add(record)
        else:
            record.app_name = payload.app_name
            record.logo_url = payload.logo_url
            record.favicon_url = payload.favicon_url
            record.primary_color = payload.primary_color
            record.accent_color = payload.accent_color
            record.custom_domain = payload.custom_domain
            record.support_email = payload.support_email
            record.hide_powered_by = payload.hide_powered_by
            record.updated_at = datetime.now(timezone.utc)

        try:
            db_session.flush()
            db_session.refresh(record)
            response = BrandConfigResponse.model_validate(record)
            db_session.commit()
        except IntegrityError as exc:
            db_session.rollback()
            logger.warning(
                "Brand config upsert conflict for org_id=%s", validated_org_id
            )
            raise OnyxError(
                OnyxErrorCode.CONFLICT,
                "Custom domain is already assigned to another organization.",
            ) from exc

        return response

    def delete_brand_config(self, db_session: Session, org_id: str) -> bool:
        validated_org_id = validate_org_id(org_id)
        set_transaction_tenant(db_session, validated_org_id)

        record = db_session.scalar(
            select(BrandConfig).where(BrandConfig.org_id == validated_org_id)
        )
        if record is None:
            return False

        db_session.delete(record)
        db_session.commit()
        return True
