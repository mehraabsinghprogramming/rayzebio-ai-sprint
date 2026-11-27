"""
Typed Python service integration adapter wrapping ML AE coding, laboratory
normalisation/CTCAE grading, and lab-to-reconciliation preparation contracts.

Author: Mehraab Singh (ML Owner)

Usage by Tanmay's FastAPI service (in-process Python import, zero HTTP hop):
    from ml.integration import CILSafetyMLService

    ml_service = CILSafetyMLService()
    status_code, envelope = ml_service.handle_ae_code(payload, request_id=req_id)
"""

from __future__ import annotations

import time
from typing import Any, Optional, Sequence
import uuid

from ml.ae_coding import (
    AECoder,
    AECodingResult,
    ServiceEnvelope,
    ServiceMeta,
    validate_request,
)
from ml.evaluation.plan import check_locked_test_readiness
from ml.lab import (
    LAB_RULE_VERSION,
    grade_lab,
    normalise_lab,
    prepare_lab_reconciliation_outputs,
    validate_lab_request,
)


def _envelope_error(
    *,
    request_id: str,
    model_version: str,
    latency_ms: float,
    code: str,
    message: str,
    details: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Construct a schema-validated error ``ServiceEnvelope`` payload."""
    env = ServiceEnvelope(
        success=False,
        data=None,
        error={
            "code": code,
            "message": message,
            "details": details or [],
        },
        meta=ServiceMeta(
            request_id=request_id,
            model_version=model_version,
            latency_ms=round(max(latency_ms, 0.0), 4),
        ),
    )
    return env.model_dump(mode="json")


def _envelope_ok(
    *,
    data: dict[str, Any],
    request_id: str,
    model_version: str,
    latency_ms: float,
) -> dict[str, Any]:
    """Construct a schema-validated success ``ServiceEnvelope`` payload."""
    env = ServiceEnvelope(
        success=True,
        data=data,
        error=None,
        meta=ServiceMeta(
            request_id=request_id,
            model_version=model_version,
            latency_ms=round(max(latency_ms, 0.0), 4),
        ),
    )
    return env.model_dump(mode="json")


class CILSafetyMLService:
    """
    Process-singleton-safe ML adapter providing schema-validated handlers returning
    ``(http_status, ServiceEnvelope_dict)`` for Tanmay's FastAPI service layer.
    """

    def __init__(
        self,
        *,
        ae_coder: Optional[AECoder] = None,
        auto_code_threshold: Optional[float] = None,
        min_reconciliation_grade: int = 3,
    ) -> None:
        self.ae_coder = ae_coder or AECoder(auto_code_threshold=auto_code_threshold)
        self.min_reconciliation_grade = int(min_reconciliation_grade)

    def health_check(
        self,
        *,
        request_id: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Return ML subsystem readiness, model provenance, and dictionary metadata."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        meta = self.ae_coder.get_model_metadata()
        locked = check_locked_test_readiness([])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "status": "ok",
            "service_component": "cil-safety-ml-adapter",
            "service_backend_notice": (
                "ML component ready; production FastAPI auth/RBAC, persistence, audit log, "
                "reconciliation matching, and Docker remain Service Owner scope."
            ),
            "ae_model": meta,
            "lab_rule_version": LAB_RULE_VERSION,
            "dictionary_version": "CIL-ML-v0.1-DEMO",
            "locked_test_ready": locked.passed,
            "locked_test_count": locked.split_counts.get("TEST_LOCKED", 0),
        }
        return 200, _envelope_ok(
            data=payload,
            request_id=req_id,
            model_version=self.ae_coder.model_version,
            latency_ms=latency_ms,
        )

    def handle_ae_code(
        self,
        payload: dict[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Validate one AE coding payload and execute ``AECoder.code`` inside a ServiceEnvelope."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        if not isinstance(payload, dict):
            return 422, _envelope_error(
                request_id=req_id,
                model_version=self.ae_coder.model_version,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code="INVALID_PAYLOAD_TYPE",
                message="Request payload must be a JSON object.",
            )

        errors = validate_request(payload)
        if errors:
            return 422, _envelope_error(
                request_id=req_id,
                model_version=self.ae_coder.model_version,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code=errors[0].code,
                message=errors[0].message,
                details=[e.model_dump(mode="json") for e in errors],
            )

        result = self.ae_coder.code(payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return 200, AECodingResult.wrap_in_envelope(
            result=result,
            request_id=req_id,
            latency_ms=latency_ms,
        )

    def handle_ae_batch(
        self,
        payloads: Sequence[dict[str, Any]],
        *,
        request_id: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Validate and batch-code multiple AE requests cleanly via vectorized inference."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        if not isinstance(payloads, (list, tuple)) or len(payloads) == 0:
            return 422, _envelope_error(
                request_id=req_id,
                model_version=self.ae_coder.model_version,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code="BATCH_EMPTY_OR_INVALID",
                message="requests must be a non-empty list of AE coding request objects.",
            )

        for idx, item in enumerate(payloads):
            if not isinstance(item, dict):
                return 422, _envelope_error(
                    request_id=req_id,
                    model_version=self.ae_coder.model_version,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    code="INVALID_ITEM_TYPE",
                    message=f"Item at index {idx} must be a JSON object.",
                )
            errors = validate_request(item)
            if errors:
                return 422, _envelope_error(
                    request_id=req_id,
                    model_version=self.ae_coder.model_version,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    code=errors[0].code,
                    message=f"Validation failed at batch index {idx}: {errors[0].message}",
                    details=[
                        {"index": idx, **e.model_dump(mode="json")} for e in errors
                    ],
                )

        results = self.ae_coder.code_batch(payloads)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return 200, _envelope_ok(
            data={
                "count": len(results),
                "results": [r.to_dict() for r in results],
            },
            request_id=req_id,
            model_version=self.ae_coder.model_version,
            latency_ms=latency_ms,
        )

    def handle_lab_normalise(
        self,
        payload: dict[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Validate and normalise one clinical lab observation to canonical units."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        if not isinstance(payload, dict):
            return 422, _envelope_error(
                request_id=req_id,
                model_version=LAB_RULE_VERSION,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code="INVALID_PAYLOAD_TYPE",
                message="Request payload must be a JSON object.",
            )

        errors = validate_lab_request(payload)
        if errors:
            return 422, _envelope_error(
                request_id=req_id,
                model_version=LAB_RULE_VERSION,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code=errors[0].code,
                message=errors[0].message,
                details=[e.model_dump(mode="json") for e in errors],
            )

        res = normalise_lab(payload)
        return 200, _envelope_ok(
            data=res.to_dict(),
            request_id=req_id,
            model_version=LAB_RULE_VERSION,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def handle_lab_grade(
        self,
        payload: dict[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Validate and deterministically CTCAE-grade one laboratory record."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        if not isinstance(payload, dict):
            return 422, _envelope_error(
                request_id=req_id,
                model_version=LAB_RULE_VERSION,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code="INVALID_PAYLOAD_TYPE",
                message="Request payload must be a JSON object.",
            )

        # Pop optional ULN helpers cleanly before strict request validation
        uln = payload.get("uln")
        uln_unit = payload.get("uln_unit")
        core_payload = {k: v for k, v in payload.items() if k not in ("uln", "uln_unit")}

        errors = validate_lab_request(core_payload)
        if errors:
            return 422, _envelope_error(
                request_id=req_id,
                model_version=LAB_RULE_VERSION,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code=errors[0].code,
                message=errors[0].message,
                details=[e.model_dump(mode="json") for e in errors],
            )

        try:
            uln_float = float(uln) if uln is not None else None
        except (TypeError, ValueError):
            return 422, _envelope_error(
                request_id=req_id,
                model_version=LAB_RULE_VERSION,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code="INVALID_ULN_NUMERIC",
                message=f"uln must be numeric when provided, got {uln!r}.",
            )

        res = grade_lab(core_payload, uln=uln_float, uln_unit=uln_unit)
        return 200, _envelope_ok(
            data=res.to_dict(),
            request_id=req_id,
            model_version=res.rule_version,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def handle_lab_reconciliation_prepare(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        min_grade: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Produce reconciliation-ready ML lab records for Tanmay's downstream matching engine."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        if not isinstance(rows, (list, tuple)) or len(rows) == 0:
            return 422, _envelope_error(
                request_id=req_id,
                model_version=LAB_RULE_VERSION,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                code="LAB_ROWS_EMPTY_OR_INVALID",
                message="records must be a non-empty list of laboratory observation rows.",
            )

        target_grade = self.min_reconciliation_grade if min_grade is None else int(min_grade)
        recs = prepare_lab_reconciliation_outputs(rows, min_grade=target_grade)
        return 200, _envelope_ok(
            data={
                "count": len(recs),
                "min_grade": target_grade,
                "eligible_count": sum(1 for r in recs if r.eligible_for_reconciliation),
                "unresolved_count": sum(1 for r in recs if r.is_unresolved),
                "records": [r.to_dict() for r in recs],
            },
            request_id=req_id,
            model_version=LAB_RULE_VERSION,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = ["CILSafetyMLService"]
