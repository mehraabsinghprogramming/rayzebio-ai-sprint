"""
ML-to-service integration adapters and local WSGI preview shim for ``cil-safety``.

Author: Mehraab Singh (ML Owner)

NOTE: Tanmay (Service Owner) independently owns production FastAPI routers,
database persistence, JWT/RBAC auth, audit logging, full reconciliation engine,
and Docker deployment. This package supplies the typed Python integration facade
and optional stdlib WSGI test harness without duplicating or invading service ownership.
"""

from .service_adapter import CILSafetyMLService
from .wsgi_preview import create_ml_preview_wsgi_app, serve_preview

__all__ = [
    "CILSafetyMLService",
    "create_ml_preview_wsgi_app",
    "serve_preview",
]
