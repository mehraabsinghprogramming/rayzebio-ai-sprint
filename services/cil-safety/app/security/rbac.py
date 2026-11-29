"""Role-based permission matrix (DRAFT — pending platform-lead approval).

Official roles: SAFETY_PHYSICIAN (everything, confirms codes); CLINICAL_SCIENTIST
(subject-level read); DATA_MANAGER (flags and review queue); CLINOPS (counts by site
only). Entries marked PROPOSED are Team B's reading of the brief, not yet approved.

Enforcement happens in the API dependency layer *and* in queries (e.g. CLINOPS
summaries are computed as site aggregates in SQL, so term-level rows never leave the
database for that role).
"""

from __future__ import annotations

from enum import Enum


class Role(str, Enum):
    SAFETY_PHYSICIAN = "SAFETY_PHYSICIAN"
    CLINICAL_SCIENTIST = "CLINICAL_SCIENTIST"
    DATA_MANAGER = "DATA_MANAGER"
    CLINOPS = "CLINOPS"


class Permission(str, Enum):
    AE_CODE = "ae:code"
    LAB_GRADE = "lab:grade"
    TIMELINE_READ = "timeline:read"
    SUMMARY_FULL = "summary:full"
    SUMMARY_SITE_COUNTS = "summary:site_counts"
    FLAGS_READ = "flags:read"
    REVIEW_READ = "review:read"
    REVIEW_DECIDE = "review:decide"
    AUDIT_READ = "audit:read"


P, R = Permission, Role

PERMISSION_MATRIX: dict[Role, frozenset[Permission]] = {
    R.SAFETY_PHYSICIAN: frozenset(Permission),
    R.CLINICAL_SCIENTIST: frozenset({P.TIMELINE_READ, P.SUMMARY_FULL}),  # summary read: PROPOSED
    R.DATA_MANAGER: frozenset({P.FLAGS_READ, P.REVIEW_READ, P.AUDIT_READ}),  # audit read: PROPOSED
    R.CLINOPS: frozenset({P.SUMMARY_SITE_COUNTS}),
}

# Human-readable matrix, published in contracts/cil-safety/permission-matrix.md
ENDPOINT_PERMISSIONS: dict[str, tuple[Permission, ...]] = {
    "GET /health": (),
    "POST /ae/code": (P.AE_CODE,),
    "POST /labs/grade": (P.LAB_GRADE,),
    "GET /subjects/{usubjid}/timeline": (P.TIMELINE_READ,),
    "GET /summary/ae-by-grade": (P.SUMMARY_FULL, P.SUMMARY_SITE_COUNTS),
    "GET /data-quality/flags": (P.FLAGS_READ,),
    "GET /review-queue": (P.REVIEW_READ,),
    "GET /review-queue/{item_id}": (P.REVIEW_READ,),
    "POST /review-queue/{item_id}/confirm": (P.REVIEW_DECIDE,),
    "POST /review-queue/{item_id}/override": (P.REVIEW_DECIDE,),
    "GET /audit-log": (P.AUDIT_READ,),
}


def has_permission(role: Role, permission: Permission) -> bool:
    return permission in PERMISSION_MATRIX.get(role, frozenset())
