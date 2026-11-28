"""Single entry point from the service into Mehraab's ML package.

The service never re-implements coding or grading. It calls
`ml.integration.CILSafetyMLService` in-process (no HTTP hop) and the dictionary in
`ml.terminology`. Keeping this behind one class means tests can swap in a clearly
marked test double without touching routers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ml.ae_coding import AECodingResult
from ml.integration import CILSafetyMLService
from ml.lab import LAB_RULE_VERSION, LabReconciliationRecord, prepare_lab_reconciliation_outputs
from ml.terminology import TERM_DICTIONARY


@dataclass(frozen=True)
class TermInfo:
    term_id: str
    preferred_term: str
    soc: str


class MLGateway:
    def __init__(self, ml_service: Optional[CILSafetyMLService] = None) -> None:
        self._svc = ml_service or CILSafetyMLService()

    # --- provenance -------------------------------------------------------
    @property
    def model_version(self) -> str:
        return self._svc.ae_coder.model_version

    @property
    def lab_rule_version(self) -> str:
        return LAB_RULE_VERSION

    @property
    def auto_code_threshold(self) -> float:
        return float(self._svc.ae_coder.auto_code_threshold)

    # --- AE coding --------------------------------------------------------
    def code_ae_batch(
        self, items: Sequence[dict[str, Any]], request_id: str
    ) -> tuple[int, dict[str, Any]]:
        """Returns (status, envelope) exactly as the ML adapter produced it."""
        return self._svc.handle_ae_batch(list(items), request_id=request_id)

    def code_ae_records(self, items: Sequence[dict[str, Any]]) -> list[AECodingResult]:
        return self._svc.ae_coder.code_batch(list(items))

    # --- labs -------------------------------------------------------------
    def grade_lab(self, item: dict[str, Any], request_id: str) -> tuple[int, dict[str, Any]]:
        return self._svc.handle_lab_grade(dict(item), request_id=request_id)

    def prepare_lab_records(self, rows: Sequence[dict[str, Any]]) -> list[LabReconciliationRecord]:
        return prepare_lab_reconciliation_outputs(list(rows), min_grade=3)

    # --- dictionary -------------------------------------------------------
    def term(self, term_id: Optional[str]) -> Optional[TermInfo]:
        if not term_id:
            return None
        t = TERM_DICTIONARY.get_by_id(term_id)
        if t is None:
            return None
        return TermInfo(term_id=t.term_id, preferred_term=t.preferred_term, soc=t.soc)

    def find_terms(self, query: str) -> list[TermInfo]:
        """Exact term_id or case-insensitive preferred-term match."""
        q = query.strip().lower()
        out = []
        for t in TERM_DICTIONARY.terms:
            if t.term_id.lower() == q or t.preferred_term.lower() == q:
                out.append(TermInfo(t.term_id, t.preferred_term, t.soc))
        return out

    def health(self, request_id: str) -> dict[str, Any]:
        status, env = self._svc.health_check(request_id=request_id)
        data = env.get("data") or {}
        ae_model = data.get("ae_model") or {}
        return {
            "ok": status == 200,
            "model_version": self.model_version,
            "backend": ae_model.get("backend"),
            "auto_code_threshold": ae_model.get("auto_code_threshold"),
            "lab_rule_version": data.get("lab_rule_version"),
            "dictionary_version": data.get("dictionary_version"),
        }
