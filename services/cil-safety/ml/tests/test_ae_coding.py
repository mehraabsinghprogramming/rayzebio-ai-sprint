"""
Tests for RapidFuzz baseline, TF-IDF + Logistic Regression classifier,
pickle-free persistence, top-3 distinct ranking, confidence gate, and service
integration via AECoder.

Author: Mehraab Singh (ML Owner)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ml.ae_coding import (
    BASELINE_MODEL_VERSION,
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_HYBRID_ARTIFACT_DIR,
    HYBRID_MODEL_VERSION,
    MODEL_VERSION,
    AECoder,
    AECodingRequest,
    AECodingResult,
    HybridRerankerAECoder,
    RapidFuzzAECoder,
    ReviewStatus,
    ServiceEnvelope,
    TfidfLogRegAECoder,
    predict_ae,
    predict_ae_batch,
    validate_request,
)
from ml.evaluation.ae_dataset import SAFETY_VALIDATION_CASES
from ml.terminology import TERM_DICTIONARY


def test_rapidfuzz_baseline_distinct_top3_and_determinism() -> None:
    """RapidFuzz returns up to 3 distinct preferred-term candidates deterministically."""
    baseline = RapidFuzzAECoder(scorer="hybrid")
    assert baseline.model_version == BASELINE_MODEL_VERSION

    req = {
        "verbatim": "Thrombocytopenia",
        "ae_seq": "AE001",
        "usubjid": "RZ-SIM-001-SITE01-0001",
    }
    res1 = baseline.code(req)
    res2 = baseline.code(req)

    assert res1.top_1_term_id == "CIL-AE-001"
    assert res1.review_status == ReviewStatus.AUTO_CODED
    assert "not a calibrated" in (res1.review_reason or "").lower()
    assert 1 <= len(res1.top_candidates) <= 3
    term_ids = [c.term_id for c in res1.top_candidates]
    assert len(term_ids) == len(set(term_ids))  # no duplicate term_ids across synonyms
    assert term_ids == [c.term_id for c in res2.top_candidates]
    for cand in res1.top_candidates:
        dict_term = TERM_DICTIONARY.get_by_id(cand.term_id)
        assert dict_term is not None
        assert cand.preferred_term == dict_term.preferred_term
        assert cand.soc == dict_term.soc


def test_rapidfuzz_abbreviations_unknown_and_ambiguous() -> None:
    """RapidFuzz handles abbreviations, unknown terms, negation, and ambiguity safely."""
    baseline = RapidFuzzAECoder(scorer="token_set_ratio")

    plts = baseline.code({"verbatim": "low plts", "ae_seq": "AE1", "usubjid": "S1"})
    assert plts.top_1_term_id == "CIL-AE-001"

    nv = baseline.code({"verbatim": "N/V", "ae_seq": "AE2", "usubjid": "S1"})
    assert nv.review_status == ReviewStatus.AMBIGUOUS
    assert nv.is_ambiguous is True
    assert nv.top_1_term_id is None
    assert "CIL-GI-003" in [c.term_id for c in nv.top_candidates]

    unk = baseline.code({"verbatim": "some weird symptom XYZ", "ae_seq": "AE3", "usubjid": "S1"})
    assert unk.review_status == ReviewStatus.REVIEW_REQUIRED
    assert unk.top_1_term_id is None
    assert unk.top_candidates == []


def test_persisted_aecoder_loads_safely_and_predicts_single_and_batch() -> None:
    """Default AECoder loads SHA-256-verified JSON+NPZ artifact without retraining."""
    coder = AECoder(backend="tfidf_logreg", artifact_dir=DEFAULT_ARTIFACT_DIR)
    assert coder.model_version == MODEL_VERSION
    meta = coder.get_model_metadata()
    assert meta["n_classes"] == 100
    assert 0.70 <= meta["auto_code_threshold"] <= 1.0

    # Single + Pydantic model request + ServiceEnvelope wrap compatibility
    req_model = AECodingRequest(
        verbatim="thrombocytopaenia",
        ae_seq="AE-101",
        usubjid="RZ-SIM-001-SITE01-0001",
    )
    assert validate_request(req_model) == []
    res = coder.code(req_model)
    assert res.top_1_term_id == "CIL-AE-001"
    assert res.review_status == ReviewStatus.AUTO_CODED
    assert res.top_1_confidence >= coder.auto_code_threshold
    assert len(res.top_candidates) == 3
    assert len({c.term_id for c in res.top_candidates}) == 3

    env = AECodingResult.wrap_in_envelope(res, request_id="req-day3-01", latency_ms=1.25)
    validated_env = ServiceEnvelope.model_validate(env)
    assert validated_env.success is True

    # Batch inference & convenience wrappers
    batch_reqs = [
        {"verbatim": "low plts", "ae_seq": "B1", "usubjid": "U1"},
        {"verbatim": "low hb", "ae_seq": "B2", "usubjid": "U1"},
        {"verbatim": "low neutrophils", "ae_seq": "B3", "usubjid": "U1"},
    ]
    batch_res = coder.code_batch(batch_reqs)
    assert [r.top_1_term_id for r in batch_res] == ["CIL-AE-001", "CIL-AE-004", "CIL-AE-002"]
    assert all(r.review_status == ReviewStatus.AUTO_CODED for r in batch_res)

    assert predict_ae(batch_reqs[0]).top_1_term_id == batch_res[0].top_1_term_id
    assert [r.top_1_term_id for r in predict_ae_batch(batch_reqs)] == [
        r.top_1_term_id for r in batch_res
    ]

    # RapidFuzz backend via AECoder + invalid backend guard
    rf_coder = AECoder(backend="rapidfuzz", auto_code_threshold=0.85)
    assert rf_coder.get_model_metadata()["backend"] == "rapidfuzz"
    assert rf_coder.code(batch_reqs[0]).top_1_term_id == "CIL-AE-001"
    with pytest.raises(ValueError, match="Unsupported AE coder backend"):
        AECoder(backend="unknown_backend")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("verbatim", "expected_status", "expected_ambig"),
    [
        ("N/V", ReviewStatus.AMBIGUOUS, True),
        ("N&V", ReviewStatus.AMBIGUOUS, True),
        ("PE", ReviewStatus.AMBIGUOUS, True),
        ("DVT", ReviewStatus.AMBIGUOUS, True),
        ("fatigue/weakness", ReviewStatus.AMBIGUOUS, True),
        ("fever and cough", ReviewStatus.AMBIGUOUS, True),
        ("No nausea", ReviewStatus.REVIEW_REQUIRED, False),
        ("Patient denies vomiting", ReviewStatus.REVIEW_REQUIRED, False),
        ("Without fever", ReviewStatus.REVIEW_REQUIRED, False),
        ("Possible pneumonia", ReviewStatus.REVIEW_REQUIRED, False),
        ("Suspected sepsis", ReviewStatus.REVIEW_REQUIRED, False),
        ("some weird symptom XYZ", ReviewStatus.REVIEW_REQUIRED, False),
        ("   ", None, None),
    ],
)
def test_safety_gate_never_auto_codes_unsafe_or_blank_inputs(
    verbatim: str,
    expected_status: ReviewStatus | None,
    expected_ambig: bool | None,
) -> None:
    """Negated, uncertain, ambiguous, unknown, and blank verbatims never receive AUTO_CODED."""
    coder = AECoder()
    payload = {"verbatim": verbatim, "ae_seq": "SAFE-1", "usubjid": "U-SAFE"}
    if expected_status is None:
        with pytest.raises(ValueError):
            coder.code(payload)
        return

    res = coder.code(payload)
    assert res.review_status == expected_status
    assert res.review_status != ReviewStatus.AUTO_CODED
    assert res.is_ambiguous is expected_ambig
    assert res.top_1_term_id is None
    assert res.review_reason is not None and res.review_reason.strip() != ""


def test_strict_threshold_enforcement_zero_below_threshold_auto_coded() -> None:
    """No input scoring below the configured threshold ever receives AUTO_CODED."""
    strict_coder = AECoder(auto_code_threshold=0.9999)
    # Valid but mildly ambiguous-confidence wording should NOT auto-code at 0.9999
    res = strict_coder.code(
        {"verbatim": "falling thrombocyte count on cbc", "ae_seq": "T-1", "usubjid": "U-1"}
    )
    if res.top_1_confidence < 0.9999:
        assert res.review_status != ReviewStatus.AUTO_CODED
        assert res.review_status in (ReviewStatus.REVIEW_REQUIRED, ReviewStatus.CONFLICT)


def test_model_save_load_roundtrip_tamper_detection_and_pickle_refusal(tmp_path: Path) -> None:
    """Persisting and reloading produces identical predictions and rejects tampered/pickle paths."""
    sample_terms = [
        ("thrombocytopenia", "CIL-AE-001"),
        ("low platelets", "CIL-AE-001"),
        ("mild thrombocytopenia", "CIL-AE-001"),
        ("neutropenia", "CIL-AE-002"),
        ("low neutrophils", "CIL-AE-002"),
        ("mild neutropenia", "CIL-AE-002"),
        ("nausea", "CIL-GI-001"),
        ("feeling sick", "CIL-GI-001"),
        ("mild nausea", "CIL-GI-001"),
    ]
    model = TfidfLogRegAECoder(
        feature_mode="union",
        char_ngram_range=(2, 4),
        C=5.0,
        calibrate_temperature=False,
    )
    model.fit([x for x, _ in sample_terms], [y for _, y in sample_terms])

    save_dir = tmp_path / "safe_ae_model"
    model.save(save_dir)
    assert not any(save_dir.glob("*.pkl"))
    assert not any(save_dir.glob("*.joblib"))

    loaded = TfidfLogRegAECoder.load(save_dir)
    test_reqs = [
        {"verbatim": "low plts", "ae_seq": "1", "usubjid": "U1"},
        {"verbatim": "feeling sick", "ae_seq": "2", "usubjid": "U1"},
    ]
    for before, after in zip(model.code_batch(test_reqs), loaded.code_batch(test_reqs)):
        assert before.top_1_term_id == after.top_1_term_id
        assert before.review_status == after.review_status
        assert before.top_1_confidence == pytest.approx(after.top_1_confidence, abs=1e-4)

    # Refuse pickle extensions explicitly
    with pytest.raises(ValueError, match="pickle"):
        TfidfLogRegAECoder.load(tmp_path / "untrusted.pkl")

    # Tampered metadata triggers SHA-256 verification failure
    meta_path = save_dir / "metadata.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["auto_code_threshold"] = 0.01
    meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 integrity verification failed"):
        TfidfLogRegAECoder.load(save_dir)


def test_real_predictions_fixture_and_sample_ae_csv(repo_root: Path) -> None:
    """Real predictions fixture exists separately from illustrative examples and passes schema validation."""
    pred_path = repo_root / "ml-proposed-contracts" / "fixtures" / "ae_coding_real_predictions.json"
    assert pred_path.is_file()
    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    assert "REAL TRAINED MODEL PREDICTIONS" in payload["disclaimer"]

    for item in payload["contract_input_predictions"]:
        res = AECodingResult.model_validate(item["actual_model_output"])
        assert res.verbatim == item["input"]["verbatim"]

    sample_ae = pd.read_csv(repo_root / "data" / "fixtures" / "sample_ae.csv", keep_default_na=False)
    coder = AECoder()
    sample_reqs = [
        {
            "verbatim": str(row["AEVERBATIM"]),
            "ae_seq": str(row["AESEQ"]),
            "usubjid": str(row["USUBJID"]),
        }
        for _, row in sample_ae.iterrows()
    ]
    results = coder.code_batch(sample_reqs)
    assert len(results) == len(sample_ae)
    assert all(isinstance(r, AECodingResult) for r in results)


def test_day4_default_hybrid_aecoder_safety_slice_and_pickle_free_reload(tmp_path: Path) -> None:
    """Default AECoder loads Day 4 HybridRerankerAECoder, passes all 36 safety cases, and detects tamper."""
    coder = AECoder()
    assert coder.backend == "hybrid"
    assert coder.model_version == HYBRID_MODEL_VERSION
    assert Path(coder.artifact_dir) == DEFAULT_HYBRID_ARTIFACT_DIR
    meta = coder.get_model_metadata()
    assert meta["model_type"] == "HybridRerankerAECoder"
    assert meta["n_classes"] == 100

    # Zero false auto-codes across all 36 Day 4 adversarial/safety validation cases
    for verbatim, expected_status, category in SAFETY_VALIDATION_CASES:
        res = coder.code({"verbatim": verbatim, "ae_seq": "SAFE36", "usubjid": "U-SAFE"})
        assert res.review_status.value == expected_status, (category, verbatim, res.review_reason)
        assert res.review_status != ReviewStatus.AUTO_CODED, (category, verbatim)

    # Pickle refusal & tamper verification on HybridRerankerAECoder
    with pytest.raises(ValueError, match="pickle"):
        HybridRerankerAECoder.load(tmp_path / "hybrid.joblib")

    tiny_texts = [
        "thrombocytopenia", "low platelets", "reduced platelets", "platelet decrease",
        "neutropenia", "low neutrophils", "reduced neutrophils", "neutrophil count drop",
        "nausea", "feeling sick", "queasy", "nauseous feeling",
        "rash", "skin rash", "cutaneous rash", "skin eruption",
    ]
    tiny_labels = ["CIL-AE-001"] * 4 + ["CIL-AE-002"] * 4 + ["CIL-GI-001"] * 4 + ["CIL-SK-002"] * 4
    tiny_groups = [f"g{i}" for i in range(16)]
    hyb = HybridRerankerAECoder(svd_components=8, shortlist_k=4).fit(
        tiny_texts, tiny_labels, groups=tiny_groups
    )
    hdir = tmp_path / "hybrid_safe"
    hyb.save(hdir)
    assert not any(hdir.glob("*.pkl")) and not any(hdir.glob("*.joblib"))
    reloaded = HybridRerankerAECoder.load(hdir)
    for v in ("low plts", "feeling sick", "some weird symptom XYZ"):
        r1 = hyb.code({"verbatim": v, "ae_seq": "1", "usubjid": "U1"})
        r2 = reloaded.code({"verbatim": v, "ae_seq": "1", "usubjid": "U1"})
        assert r1.top_1_term_id == r2.top_1_term_id
        assert r1.review_status == r2.review_status
        assert r1.top_1_confidence == pytest.approx(r2.top_1_confidence, abs=1e-4)

    # Tampering metadata invalidates SHA-256 manifest
    mpath = hdir / "metadata.json"
    mobj = json.loads(mpath.read_text(encoding="utf-8"))
    mobj["auto_code_threshold"] = 0.05
    mpath.write_text(json.dumps(mobj), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 integrity verification failed"):
        HybridRerankerAECoder.load(hdir)
