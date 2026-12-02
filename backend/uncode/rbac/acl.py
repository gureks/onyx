"""Document-level Access Control List (ACL) storage and fail-closed filtering."""

import datetime
from collections.abc import Iterable, Mapping, Sequence
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    String,
    Text,
    UniqueConstraint,
    func,
    select,
    text,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, Session, mapped_column

from onyx.access.models import DocumentAccess
from onyx.access.utils import (
    prefix_external_group,
    prefix_user_email,
    prefix_user_group,
)
from onyx.configs.constants import PUBLIC_DOC_PAT
from onyx.context.search.models import IndexFilters, InferenceChunk
from onyx.db.models import Base
from shared_configs.configs import POSTGRES_DEFAULT_SCHEMA
from uncode.auth.jwt_verifier import UncodePrincipal
from uncode.tenancy.rls import set_transaction_tenant, validate_org_id


class UncodeDocumentAccess(Base):
    """Tenant-isolated document ACL entries stored with PostgreSQL RLS."""

    __tablename__ = "uncode_document_access"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )
    org_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    document_id: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    acl_entries: Mapped[list[str]] = mapped_column(
        postgresql.ARRAY(Text()).with_variant(JSON(), "sqlite"),
        nullable=False,
        default=list,
    )
    is_public: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "document_id",
            name="uq_uncode_document_access_org_doc",
        ),
    )


def _normalize_acl_entry(entry: str) -> str:
    if entry.startswith("user_email:"):
        return "user_email:" + entry.removeprefix("user_email:").strip().lower()
    return entry


def build_user_acl_principals(
    principal: UncodePrincipal,
    groups: Sequence[str] = (),
) -> set[str]:
    """Build the set of ACL principal tokens matching ``principal`` within their org.

    Note: ``Admin`` role never bypasses ``org_id`` isolation or ``DocumentAccess``
    ACL boundaries; admins receive only ``role:admin`` plus their own identity/groups.
    """
    principals: set[str] = {PUBLIC_DOC_PAT}
    if principal.email and principal.email.strip():
        principals.add(prefix_user_email(principal.email.strip().lower()))
    if principal.subject and principal.subject.strip():
        principals.add(f"user_id:{principal.subject.strip()}")
    if principal.role and principal.role.strip():
        principals.add(f"role:{principal.role.strip()}")

    for group in groups:
        cleaned = group.strip()
        if not cleaned:
            continue
        if cleaned.startswith(("group:", "external_group:")):
            principals.add(cleaned)
        else:
            principals.add(prefix_user_group(cleaned))
            principals.add(prefix_external_group(cleaned))
    return principals


def filter_chunks_by_acl(
    chunks: list[InferenceChunk],
    filters: IndexFilters,
    doc_acls: Mapping[str, Iterable[str]],
) -> list[InferenceChunk]:
    """Filter retrieved chunks against ``doc_acls`` (strictly fail-closed).

    Returns ``[]`` if ``filters.access_control_list`` is missing or empty, and
    excludes any chunk whose ``document_id`` is absent from ``doc_acls`` or shares
    no ACL entry with ``filters.access_control_list``.
    """
    if not filters.access_control_list:
        return []

    allowed_principals = {
        _normalize_acl_entry(entry) for entry in filters.access_control_list if entry
    }
    if not allowed_principals:
        return []

    enforce_tenant = bool(
        filters.tenant_id and filters.tenant_id != POSTGRES_DEFAULT_SCHEMA
    )
    filtered: list[InferenceChunk] = []
    for chunk in chunks:
        if enforce_tenant:
            chunk_meta = chunk.metadata or {}
            chunk_org = chunk_meta.get("org_id") or chunk_meta.get("tenant_id")
            if isinstance(chunk_org, str) and chunk_org != filters.tenant_id:
                continue
        raw_acl = doc_acls.get(chunk.document_id)
        if not raw_acl:
            continue
        normalized_doc_acl = {
            _normalize_acl_entry(str(entry)) for entry in raw_acl if str(entry)
        }
        if normalized_doc_acl & allowed_principals:
            filtered.append(chunk)
    return filtered


def upsert_document_access(
    db_session: Session,
    org_id: str,
    document_id: str,
    access: DocumentAccess | Sequence[str],
    *,
    is_public: bool | None = None,
) -> UncodeDocumentAccess:
    """Create or update an ``UncodeDocumentAccess`` row scoped by RLS ``org_id``."""
    validated_org_id = validate_org_id(org_id)
    set_transaction_tenant(db_session, validated_org_id)

    if isinstance(access, DocumentAccess):
        acl_set = access.to_acl()
        resolved_public = access.is_public if is_public is None else is_public
    else:
        acl_set = {str(entry) for entry in access if str(entry)}
        resolved_public = (
            (PUBLIC_DOC_PAT in acl_set) if is_public is None else is_public
        )

    if resolved_public:
        acl_set.add(PUBLIC_DOC_PAT)

    sorted_entries = sorted(acl_set)
    existing = db_session.execute(
        select(UncodeDocumentAccess).where(
            UncodeDocumentAccess.org_id == validated_org_id,
            UncodeDocumentAccess.document_id == document_id,
        )
    ).scalar_one_or_none()

    if existing is not None:
        existing.acl_entries = sorted_entries
        existing.is_public = resolved_public
        existing.updated_at = datetime.datetime.now(datetime.timezone.utc)
        db_session.flush()
        return existing

    row = UncodeDocumentAccess(
        org_id=validated_org_id,
        document_id=document_id,
        acl_entries=sorted_entries,
        is_public=resolved_public,
    )
    db_session.add(row)
    db_session.flush()
    return row


def get_document_acls_for_org(
    db_session: Session,
    org_id: str,
    document_ids: Iterable[str],
) -> dict[str, set[str]]:
    """Fetch document ACL sets for ``document_ids`` within ``org_id`` under RLS."""
    validated_org_id = validate_org_id(org_id)
    set_transaction_tenant(db_session, validated_org_id)

    unique_doc_ids = list(dict.fromkeys(doc_id for doc_id in document_ids if doc_id))
    if not unique_doc_ids:
        return {}

    rows = (
        db_session.execute(
            select(UncodeDocumentAccess).where(
                UncodeDocumentAccess.org_id == validated_org_id,
                UncodeDocumentAccess.document_id.in_(unique_doc_ids),
            )
        )
        .scalars()
        .all()
    )
    acls: dict[str, set[str]] = {}
    for row in rows:
        entries = {str(entry) for entry in (row.acl_entries or []) if str(entry)}
        if row.is_public:
            entries.add(PUBLIC_DOC_PAT)
        acls[row.document_id] = entries
    return acls
