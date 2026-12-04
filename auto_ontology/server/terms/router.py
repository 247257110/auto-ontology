# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handlers for semantic Terms."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from auto_ontology.dal import sql_attributes as sql_attr_dal
from auto_ontology.dal import terms as terms_dal
from auto_ontology.dal.owners import CATALOG_EDIT, edit_subject
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.owners import enforce_edit, owner_from_body
from auto_ontology.server.pagination import LIMIT_QUERY, SKIP_QUERY
from auto_ontology.server.terms import service as term_service
from auto_ontology.semantic.chinese import normalize_aliases
from auto_ontology.server.responses import (
    ColumnAttributePageResponse,
    ColumnAttributePatchResponse,
    SqlAttributePageResponse,
    TermDetailResponse,
    TermResponse,
    TermsPageResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)


class TermUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1)
    description: str | None = None
    name_certified: bool | None = None
    description_certified: bool | None = None
    owner_id: str | None = None
    synonyms: list[str] | None = None


class TermCreate(BaseModel):
    """A Term created by hand rather than by compilation.

    ``table_ids`` is what makes a *concept* Term possible: "客户地域" owns no
    single table, it spans customers → cities → stateprovinces. Every read
    filters on a Term having at least one represented table, so a Term created
    with no links would be invisible to the glossary and to retrieval.
    """

    name: str = Field(min_length=1)
    description: str | None = None
    synonyms: list[str] | None = None
    table_ids: list[str] = Field(default_factory=list)
    name_certified: bool = False
    description_certified: bool = False
    owner_id: str | None = None


class ColumnAttributeUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1)
    description: str | None = None
    sample_values: list[str] | None = None
    certified: bool | None = None


_CERTIFICATIONS = {"pending", "partial", "certified"}


def _csv(value: str | None) -> list[str]:
    """The non-blank items of a comma-separated query value."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


@router.get("/terms", response_model=TermsPageResponse)
def list_terms(
    query: str | None = Query(
        default=None,
        description="Case-insensitive substring filter on the term name.",
    ),
    sort_by: Literal[
        "name",
        "certification",
        "attributes",
        "column_attributes",
        "sql_attributes",
        "related_terms",
    ] = Query(
        default="name",
        description="What to order the terms by.",
    ),
    descending: bool = Query(default=False, description="Reverse the order."),
    filter_zone_ids: str | None = Query(
        default=None, description="Comma-separated zone ids: only terms in any of them."
    ),
    filter_owner_ids: str | None = Query(
        default=None,
        description="Comma-separated user or group ids: only terms owned by any of them.",
    ),
    filter_certifications: str | None = Query(
        default=None,
        description="Comma-separated statuses (pending, partial, certified): only terms with any of them.",
    ),
    filter_tag_ids: str | None = Query(
        default=None,
        description="Comma-separated tag ids: only terms carrying any of them.",
    ),
    skip: int = SKIP_QUERY,
    limit: int | None = LIMIT_QUERY,
) -> dict:
    """Return Term nodes.

    *query*, when given, filters to terms whose name contains it
    (case-insensitive).

    Terms come back ordered by *sort_by* (name by default, reversed with
    *descending*; ties fall back to name), and *skip*/*limit* select one page
    of that order. The ``filter_*`` parameters narrow the list: a term must
    match one value of every group given. ``total`` reports how many match in full, so a caller knows
    when to stop asking. Omitting *limit* returns every matching term.

    Each returned term carries its resolved ``zones``, so the Terms list
    and the Exploration graph can render Zone chips from this single
    response without a separate per-page zones request.

    ``column_attribute_counts``, ``sql_attribute_counts`` and
    ``related_counts`` are per-term breakdowns (``[{term_id, count}, ...]``)
    that let the Terms list render per-card badges without an N+1 fetch, and
    cover the terms on this page (see ``service.list_terms_page``). The
    underlying ColumnAttribute/SqlAttribute nodes are fetched separately, only
    for the focused Term, via ``/terms/{term_id}/column-attributes`` and
    ``/terms/{term_id}/sql-attributes`` below — this endpoint stays
    counts-only so the Terms list never pulls attribute nodes it won't show.
    """
    filters: terms_dal.TermFilters = {}
    if zone_ids := _csv(filter_zone_ids):
        filters["zone_ids"] = zone_ids
    if owner_ids := _csv(filter_owner_ids):
        filters["owner_ids"] = owner_ids
    if certifications := _csv(filter_certifications):
        unknown = sorted(set(certifications) - _CERTIFICATIONS)
        if unknown:
            raise HTTPException(
                status_code=422, detail=f"Unknown certification status: {unknown}"
            )
        filters["certifications"] = certifications
    if tag_ids := _csv(filter_tag_ids):
        filters["tag_ids"] = tag_ids
    return term_service.list_terms_page(
        zone_ids=None,
        search=query,
        skip=skip,
        limit=limit,
        filters=filters or None,
        sort_by=sort_by,
        descending=descending,
    )


@router.get(
    "/terms/{term_id}/column-attributes", response_model=ColumnAttributePageResponse
)
def list_term_column_attributes_by_id(
    term_id: str,
    skip: int = SKIP_QUERY,
    limit: int | None = LIMIT_QUERY,
) -> dict:
    """Return ColumnAttribute nodes for a single Term.

    Attributes come back ordered by name, and *skip*/*limit* select one page
    of that order. ``count`` is the length of ``data`` (this page), ``total``
    the number of attributes the term has in full.

    Each attribute includes ``primary_column`` and ``referenced_columns``
    (catalog path ids + names) for navigation from the detail page.
    """
    attrs = terms_dal.fetch_column_attributes_by_term_id(
        term_id, zone_ids=None, skip=skip, limit=limit
    )
    # `len(attrs)` only equals the term's full count when neither paging
    # argument was given — a `skip` alone (no `limit`) still returns a
    # partial read, so it needs the same separate count query.
    total = (
        terms_dal.count_column_attributes_by_term_id(term_id, zone_ids=None)
        if skip or limit is not None
        else len(attrs)
    )
    return {"data": attrs, "count": len(attrs), "total": total}


@router.patch(
    "/terms/{term_id}/column-attributes/{attr_id}",
    response_model=ColumnAttributePatchResponse,
)
def update_column_attribute(
    request: Request,
    term_id: str,
    body: ColumnAttributeUpdate,
    attr_id: str = Path(description="ColumnAttribute id, not a SqlAttribute id."),
) -> dict:
    """Update ColumnAttribute name/description/sample_values and refresh embeddings.

    ``sample_values`` are persisted on the owning Column and also refresh that
    Column's data-VDB embedding (same behaviour as catalog column edit).
    """
    patch = body.model_dump(exclude_unset=True)
    subject = edit_subject(attr_id)
    if subject is not None:
        enforce_edit(request, subject)
    if not patch:
        raise HTTPException(
            status_code=422, detail="No ColumnAttribute fields to update"
        )

    if "synonyms" in patch:
        patch["synonyms"] = normalize_aliases(patch["synonyms"])

    name = patch.get("name")
    if isinstance(name, str):
        name = name.strip()
    if "name" in patch and not name:
        raise HTTPException(
            status_code=422, detail="Column attribute name cannot be blank"
        )

    try:
        row = term_service.update_column_attribute(
            term_id,
            attr_id,
            name=name if isinstance(name, str) else None,
            description=patch.get("description"),
            sample_values=patch.get("sample_values"),
            certified=patch.get("certified"),
            modified_by=resolve_internal_user(request, required=False),
            touch=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if row is None:
        raise HTTPException(status_code=404, detail="ColumnAttribute not found")

    return {
        "data": {
            "id": row["id"],
            "name": row["name"],
            "description": row.get("description"),
            "sample_values": row.get("sample_values"),
            "certified": row.get("certified", False),
        },
        # The owning Term's aggregate badge depends on this attribute's flag,
        # so hand back the recomputed value rather than making the client
        # re-derive it (see terms_dal.get_term_certification).
        "term_certification": terms_dal.get_term_certification(term_id),
    }


@router.get("/terms/{term_id}/sql-attributes", response_model=SqlAttributePageResponse)
def list_term_sql_attributes_by_id(
    term_id: str,
    skip: int = SKIP_QUERY,
    limit: int | None = LIMIT_QUERY,
) -> dict:
    """Return SqlAttribute nodes for a single Term.

    Attributes come back ordered by name, and *skip*/*limit* select one page
    of that order. ``count`` is the length of ``data`` (this page), ``total``
    the number of attributes the term has in full.
    """
    attrs = sql_attr_dal.fetch_sql_attributes_by_term_id(
        term_id, zone_ids=None, skip=skip, limit=limit
    )
    # `len(attrs)` only equals the term's full count when neither paging
    # argument was given — a `skip` alone (no `limit`) still returns a
    # partial read, so it needs the same separate count query.
    total = (
        sql_attr_dal.count_sql_attributes_by_term_id(term_id, zone_ids=None)
        if skip or limit is not None
        else len(attrs)
    )
    return {"data": attrs, "count": len(attrs), "total": total}


@router.patch("/terms/{term_id}", response_model=TermResponse)
def update_term(request: Request, term_id: str, body: TermUpdate) -> dict:
    """Update a Term and invalidate dependent SqlAttribute suggestions."""
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise HTTPException(status_code=422, detail="No Term fields to update")

    subject = edit_subject(term_id)
    if subject is not None:
        enforce_edit(request, subject)
    set_owner = "owner_id" in patch
    owner_id = (
        owner_from_body(patch.get("owner_id"), CATALOG_EDIT) if set_owner else None
    )

    name = patch.get("name")
    if isinstance(name, str):
        name = name.strip()
    if "name" in patch and not name:
        raise HTTPException(status_code=422, detail="Term name cannot be blank")

    row = terms_dal.update_term(
        term_id,
        name=name if isinstance(name, str) else None,
        description=patch.get("description"),
        name_certified=patch.get("name_certified"),
        description_certified=patch.get("description_certified"),
        owner_id=owner_id,
        synonyms=patch.get("synonyms"),
        set_owner=set_owner,
        modified_by=resolve_internal_user(request, required=False),
        touch=True,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Term not found")

    # Name/description/synonyms feed the embedding text; the certification
    # flags ride in the VDB metadata (ranking). Either kind needs a refresh.
    content_changed = any(
        field in patch for field in ("name", "description", "synonyms")
    )
    certification_changed = any(
        field in patch for field in ("name_certified", "description_certified")
    )
    name_changed = (
        content_changed and (row.get("old_name") or "").strip() != row["name"].strip()
    )
    if name_changed:
        sql_attr_dal.clear_sql_attribute_description_suggestions_for_term(term_id)

    if content_changed or certification_changed:
        try:
            term_service.refresh_term_embeddings(
                term_id,
                refresh_dependent_attrs=content_changed
                and (name_changed or "synonyms" in patch),
            )
        except Exception:
            logger.warning(
                "Failed to refresh Term embeddings for %r", term_id, exc_info=True
            )

    return {
        "data": {
            "id": row["id"],
            "name": row["name"],
            "description": row.get("description"),
            "name_certified": row.get("name_certified", False),
            "description_certified": row.get("description_certified", False),
            "owner_id": row.get("owner_id"),
            "certification": terms_dal.get_term_certification(term_id),
        }
    }


@router.post("/terms", status_code=201, response_model=TermResponse)
def create_term(request: Request, body: TermCreate) -> dict:
    """Create a Term, optionally representing several tables at once.

    Compilation only allocates one Term per table, which cannot express a
    concept spread across a join path. This is the write path for those.

    Returns 409 when a Term with this name already exists, and 422 when the
    name is blank or a ``table_ids`` entry is not in the catalog. The Term is
    embedded before the response so it is immediately retrievable.
    """
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Term name cannot be blank")

    owner_id = body.owner_id
    if owner_id is not None:
        owner_id = owner_from_body(owner_id, CATALOG_EDIT)

    try:
        row = term_service.create_term(
            name=name,
            description=body.description,
            synonyms=normalize_aliases(body.synonyms) if body.synonyms else None,
            table_ids=list(dict.fromkeys(body.table_ids)),
            name_certified=body.name_certified,
            description_certified=body.description_certified,
            owner_id=owner_id,
            created_by=resolve_internal_user(request, required=False),
        )
    except terms_dal.TermNameConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "data": {
            **row,
            "certification": terms_dal.get_term_certification(row["id"]),
        }
    }


@router.get("/terms/{term_id}", response_model=TermDetailResponse)
def get_term(term_id: str) -> dict:
    """Return a single Term node by id, including zones and related terms."""
    term = terms_dal.get_full_term_by_id(term_id, zone_ids=None)
    if term is None:
        raise HTTPException(status_code=404, detail="Term not found")
    term["related_terms"] = terms_dal.fetch_related_terms(term_id, zone_ids=None)
    return {"data": term}
