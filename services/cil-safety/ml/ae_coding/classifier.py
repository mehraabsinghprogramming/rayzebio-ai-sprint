"""
Supervised TF-IDF + Multiclass Logistic Regression AE coding classifier
with out-of-fold temperature scaling, OOD guard, and pickle-free persistence.

Author: Mehraab Singh (ML Owner)

Security note:
Model persistence strictly avoids ``pickle`` / ``joblib`` deserialisation of
arbitrary Python objects. Artefacts are saved as JSON metadata + compressed
NumPy numeric arrays loaded strictly via ``np.load(..., allow_pickle=False)``
after SHA-256 manifest verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
import pydantic
import rapidfuzz
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, diags, hstack
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import normalize as l2_normalize

from ml.config import AUTO_CODE_THRESHOLD, DEFAULT_SEED
from ml.preprocessing import PreprocessedVerbatim, preprocess_verbatim
from ml.terminology import TERM_DICTIONARY, TermDictionary

from .gate import apply_confidence_gate
from .interface import (
    AECodingRequest,
    AECodingResult,
    TermCandidate,
    validate_request,
)

MODEL_VERSION = "CIL-AE-TFIDF-LR-v0.3-DEMO"
DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parent.parent / "models" / "artifacts" / "ae_tfidf_logreg"
)
DICTIONARY_JSON_PATH = (
    Path(__file__).resolve().parent.parent / "terminology" / "dictionary_data.json"
)

FeatureMode = Literal["union", "char", "word"]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for *path*."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled row-wise softmax."""
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _negative_log_likelihood(temperature: float, logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Cross-entropy objective for out-of-fold temperature calibration."""
    probs = _softmax(logits, temperature=temperature)
    chosen = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


class _FrozenTfidfBlock:
    """
    Pickle-free, sklearn-version-safe frozen TF-IDF transformer reconstructed
    exclusively from a JSON vocabulary dict and numeric IDF NumPy vector.
    """

    def __init__(
        self,
        *,
        vocab: dict[str, int],
        idf: np.ndarray,
        analyzer: str,
        ngram_range: tuple[int, int],
        sublinear_tf: bool = True,
        token_pattern: Optional[str] = None,
    ) -> None:
        kwargs: dict[str, Any] = {
            "analyzer": analyzer,
            "ngram_range": tuple(ngram_range),
            "lowercase": False,
            "vocabulary": vocab,
            "dtype": np.float64,
        }
        if token_pattern is not None:
            kwargs["token_pattern"] = token_pattern
        self._cv = CountVectorizer(**kwargs)
        self.vocabulary_ = vocab
        self.idf_ = np.asarray(idf, dtype=np.float64)
        self._idf_diag = diags(self.idf_, offsets=0, format="csr")
        self.sublinear_tf = sublinear_tf

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        x_counts = csr_matrix(self._cv.transform(texts), dtype=np.float64, copy=True)
        if self.sublinear_tf and x_counts.nnz > 0:
            np.log(x_counts.data, out=x_counts.data)
            x_counts.data += 1.0
        x_tfidf = x_counts @ self._idf_diag
        return l2_normalize(x_tfidf, norm="l2", copy=False)


def _rebuild_tfidf_vectorizer(
    *,
    vocab: dict[str, int],
    idf: np.ndarray,
    analyzer: str,
    ngram_range: tuple[int, int],
    sublinear_tf: bool,
    token_pattern: Optional[str] = None,
) -> _FrozenTfidfBlock:
    """Reconstruct a deterministic TF-IDF block safely from JSON vocab + numeric IDF."""
    return _FrozenTfidfBlock(
        vocab=vocab,
        idf=idf,
        analyzer=analyzer,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        token_pattern=token_pattern,
    )


class TfidfLogRegAECoder:
    """
    Reproducible scikit-learn TF-IDF + Multiclass Logistic Regression AE coder.

    Identical :func:`ml.preprocessing.preprocess_verbatim` transforms are used at
    training and inference. Persistence uses SHA-256-verified JSON + ``.npz``
    with ``allow_pickle=False``.
    """

    def __init__(
        self,
        *,
        feature_mode: FeatureMode = "union",
        char_ngram_range: tuple[int, int] = (2, 5),
        word_ngram_range: tuple[int, int] = (1, 2),
        char_min_df: int = 1,
        max_char_features: Optional[int] = 15000,
        max_word_features: Optional[int] = 5000,
        char_weight: float = 1.0,
        word_weight: float = 1.0,
        svd_components: int = 0,
        C: float = 5.0,
        class_weight: Optional[Literal["balanced"]] = None,
        random_state: int = DEFAULT_SEED,
        calibrate_temperature: bool = True,
        temperature_bounds: tuple[float, float] = (1.0, 5.0),
        auto_code_threshold: float = AUTO_CODE_THRESHOLD,
        conflict_margin: float = 0.12,
        min_cosine_ood: float = 0.08,
        min_candidate_confidence: Optional[float] = None,
        dictionary: Optional[TermDictionary] = None,
        model_version: str = MODEL_VERSION,
    ) -> None:
        self.feature_mode = feature_mode
        self.char_ngram_range = tuple(char_ngram_range)
        self.word_ngram_range = tuple(word_ngram_range)
        self.char_min_df = char_min_df
        self.max_char_features = max_char_features
        self.max_word_features = max_word_features
        self.char_weight = float(char_weight)
        self.word_weight = float(word_weight)
        self.svd_components = int(svd_components)
        self.C = float(C)
        self.class_weight = class_weight
        self.random_state = int(random_state)
        self.calibrate_temperature = calibrate_temperature
        self.temperature_bounds = (float(temperature_bounds[0]), float(temperature_bounds[1]))
        self.auto_code_threshold = float(auto_code_threshold)
        self.conflict_margin = float(conflict_margin)
        self.min_cosine_ood = float(min_cosine_ood)
        self.min_candidate_confidence = (
            float(min_candidate_confidence) if min_candidate_confidence is not None else None
        )
        self.dictionary = dictionary or TERM_DICTIONARY
        self.model_version = model_version

        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.word_vectorizer: Optional[TfidfVectorizer] = None
        self.pipeline: Optional[Pipeline] = None
        self.classes_: np.ndarray = np.array([], dtype=str)
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.class_centroids_: Optional[np.ndarray] = None
        self.svd_components_matrix_: Optional[np.ndarray] = None
        self.svd_class_centroids_: Optional[np.ndarray] = None
        self.temperature_: float = 1.0
        self.is_fitted: bool = False
        self.training_metadata: dict[str, Any] = {}

    def _build_vectorizer_components(
        self,
    ) -> tuple[Optional[TfidfVectorizer], Optional[TfidfVectorizer]]:
        char_vec: Optional[TfidfVectorizer] = None
        word_vec: Optional[TfidfVectorizer] = None
        if self.feature_mode in ("union", "char"):
            char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=self.char_ngram_range,
                lowercase=False,
                sublinear_tf=True,
                min_df=self.char_min_df,
                max_features=self.max_char_features,
                dtype=np.float64,
            )
        if self.feature_mode in ("union", "word"):
            word_vec = TfidfVectorizer(
                analyzer="word",
                ngram_range=self.word_ngram_range,
                token_pattern=r"(?u)\b[a-z0-9+]+\b",
                lowercase=False,
                sublinear_tf=True,
                min_df=1,
                max_features=self.max_word_features,
                dtype=np.float64,
            )
        return char_vec, word_vec

    def _make_sklearn_pipeline(self) -> tuple[Pipeline, Optional[TfidfVectorizer], Optional[TfidfVectorizer]]:
        char_vec, word_vec = self._build_vectorizer_components()
        transformers = []
        if char_vec is not None:
            transformers.append(("char", char_vec))
        if word_vec is not None:
            transformers.append(("word", word_vec))
        if not transformers:
            raise ValueError(f"Unsupported feature_mode: {self.feature_mode!r}")

        weights = {
            name: (self.char_weight if name == "char" else self.word_weight)
            for name, _ in transformers
        }
        feat_union = FeatureUnion(transformers, transformer_weights=weights)
        steps: list[tuple[str, Any]] = [("features", feat_union)]
        if self.svd_components > 0:
            steps.append(
                (
                    "svd",
                    TruncatedSVD(
                        n_components=self.svd_components,
                        random_state=self.random_state,
                    ),
                )
            )
        clf = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            solver="lbfgs",
            max_iter=2000,
            random_state=self.random_state,
        )
        steps.append(("clf", clf))
        pipe = Pipeline(steps)
        return pipe, char_vec, word_vec

    def fit(
        self,
        raw_verbatims: Sequence[str],
        term_ids: Sequence[str],
        *,
        groups: Optional[Sequence[str]] = None,
        training_metadata: Optional[dict[str, Any]] = None,
    ) -> "TfidfLogRegAECoder":
        """
        Fit vectorisers, classifier, class centroids, and optional TRAIN-only
        out-of-fold temperature calibration on training data exclusively.
        """
        if len(raw_verbatims) != len(term_ids) or len(raw_verbatims) == 0:
            raise ValueError("raw_verbatims and term_ids must be non-empty sequences of equal length.")

        canon_texts = [
            preprocess_verbatim(v, dictionary=self.dictionary).matching_text for v in raw_verbatims
        ]
        y = np.asarray(list(term_ids), dtype=str)

        # Optional 5-fold CV temperature scaling strictly inside TRAIN (grouped when provided)
        temperature = 1.0
        if self.calibrate_temperature:
            class_counts = pd.Series(y).value_counts()
            n_splits = min(5, int(class_counts.min()))
            if n_splits >= 2:
                if groups is not None and len(groups) == len(raw_verbatims):
                    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                    split_iter = splitter.split(canon_texts, y, np.asarray(list(groups), dtype=str))
                else:
                    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                    split_iter = splitter.split(canon_texts, y)
                oof_logits: Optional[np.ndarray] = None
                oof_y_idx = np.zeros(len(y), dtype=int)
                all_classes = np.sort(np.unique(y))
                class_to_idx = {c: idx for idx, c in enumerate(all_classes)}

                for tr_idx, va_idx in split_iter:
                    fold_pipe, _, _ = self._make_sklearn_pipeline()
                    x_tr = [canon_texts[i] for i in tr_idx]
                    y_tr = y[tr_idx]
                    x_va = [canon_texts[i] for i in va_idx]
                    fold_pipe.fit(x_tr, y_tr)
                    logits_va = fold_pipe.decision_function(x_va)
                    fold_classes = fold_pipe.named_steps["clf"].classes_
                    if oof_logits is None:
                        oof_logits = np.zeros((len(y), len(all_classes)), dtype=np.float64)
                    if list(fold_classes) == list(all_classes):
                        oof_logits[va_idx] = logits_va
                    else:
                        col_map = [class_to_idx[c] for c in fold_classes]
                        oof_logits[np.ix_(va_idx, col_map)] = logits_va
                    oof_y_idx[va_idx] = [class_to_idx[c] for c in y[va_idx]]

                if oof_logits is not None:
                    opt = minimize_scalar(
                        _negative_log_likelihood,
                        bounds=self.temperature_bounds,
                        method="bounded",
                        args=(oof_logits, oof_y_idx),
                    )
                    if opt.success and np.isfinite(opt.x):
                        temperature = float(round(float(opt.x), 6))

        pipe, char_vec, word_vec = self._make_sklearn_pipeline()
        pipe.fit(canon_texts, y)

        clf: LogisticRegression = pipe.named_steps["clf"]
        x_mat = pipe.named_steps["features"].transform(canon_texts)
        x_l2 = l2_normalize(x_mat, norm="l2", copy=True)

        centroids = np.zeros((len(clf.classes_), x_l2.shape[1]), dtype=np.float64)
        for idx, cid in enumerate(clf.classes_):
            mask = y == cid
            mean_vec = np.asarray(x_l2[mask].mean(axis=0)).ravel()
            norm_val = float(np.linalg.norm(mean_vec))
            centroids[idx] = mean_vec / norm_val if norm_val > 0.0 else mean_vec

        self.svd_components_matrix_ = None
        self.svd_class_centroids_ = None
        if "svd" in pipe.named_steps:
            svd_step: TruncatedSVD = pipe.named_steps["svd"]
            self.svd_components_matrix_ = np.asarray(svd_step.components_, dtype=np.float64)
            z_mat = x_mat @ self.svd_components_matrix_.T
            z_l2 = l2_normalize(z_mat, norm="l2", copy=True)
            svd_cents = np.zeros((len(clf.classes_), z_l2.shape[1]), dtype=np.float64)
            for idx, cid in enumerate(clf.classes_):
                mask = y == cid
                mv = np.asarray(z_l2[mask].mean(axis=0)).ravel()
                nv = float(np.linalg.norm(mv))
                svd_cents[idx] = mv / nv if nv > 0.0 else mv
            self.svd_class_centroids_ = svd_cents

        self.pipeline = pipe
        self.char_vectorizer = char_vec
        self.word_vectorizer = word_vec
        self.classes_ = np.asarray(clf.classes_, dtype=str)
        self.coef_ = np.asarray(clf.coef_, dtype=np.float64)
        self.intercept_ = np.asarray(clf.intercept_, dtype=np.float64)
        self.class_centroids_ = centroids
        self.temperature_ = temperature
        self.is_fitted = True

        n_char_feats = len(char_vec.vocabulary_) if char_vec is not None else 0
        n_word_feats = len(word_vec.vocabulary_) if word_vec is not None else 0
        self.training_metadata = {
            "n_train_examples": len(raw_verbatims),
            "n_classes": len(self.classes_),
            "n_char_features": n_char_feats,
            "n_word_features": n_word_feats,
            "feature_mode": self.feature_mode,
            "char_ngram_range": list(self.char_ngram_range),
            "word_ngram_range": list(self.word_ngram_range),
            "char_weight": self.char_weight,
            "word_weight": self.word_weight,
            "svd_components": self.svd_components,
            "C": self.C,
            "class_weight": self.class_weight,
            "temperature": self.temperature_,
            "temperature_bounds": list(self.temperature_bounds),
            "random_state": self.random_state,
            "n_iter": [int(v) for v in np.atleast_1d(clf.n_iter_)],
            **(training_metadata or {}),
        }
        return self

    def _transform_texts(self, canon_texts: Sequence[str]) -> csr_matrix:
        if not self.is_fitted:
            raise RuntimeError("TfidfLogRegAECoder is not fitted or loaded.")
        blocks = []
        if self.char_vectorizer is not None:
            blk = self.char_vectorizer.transform(canon_texts)
            if self.char_weight != 1.0:
                blk = blk * self.char_weight
            blocks.append(blk)
        if self.word_vectorizer is not None:
            blk = self.word_vectorizer.transform(canon_texts)
            if self.word_weight != 1.0:
                blk = blk * self.word_weight
            blocks.append(blk)
        if len(blocks) == 1:
            return blocks[0]
        return csr_matrix(hstack(blocks))

    def _score_matrix(
        self,
        canon_texts: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute probabilities, centroid cosines, TF-IDF nnz counts, and word-vocab hits."""
        assert self.coef_ is not None and self.intercept_ is not None and self.class_centroids_ is not None
        x_mat = self._transform_texts(canon_texts)
        if self.svd_components_matrix_ is not None:
            x_dense = x_mat @ self.svd_components_matrix_.T
            logits = x_dense @ self.coef_.T + self.intercept_
            x_l2 = l2_normalize(x_dense, norm="l2", copy=True)
            assert self.svd_class_centroids_ is not None
            cosines = np.clip(np.asarray(x_l2 @ self.svd_class_centroids_.T), 0.0, 1.0)
        else:
            logits = x_mat @ self.coef_.T + self.intercept_
            x_l2 = l2_normalize(x_mat, norm="l2", copy=True)
            cosines = np.clip(np.asarray(x_l2 @ self.class_centroids_.T), 0.0, 1.0)
        probs = _softmax(logits, temperature=self.temperature_)
        nnz = np.asarray(x_mat.getnnz(axis=1)).ravel()
        if self.word_vectorizer is not None:
            word_hits = np.asarray(self.word_vectorizer.transform(canon_texts).getnnz(axis=1)).ravel()
        else:
            word_hits = nnz
        return probs, cosines, nnz, word_hits

    def predict_proba_verbatims(self, verbatims: Sequence[str]) -> np.ndarray:
        """Return calibrated full-class probability matrix ``(N, n_classes)`` for evaluation."""
        canon_texts = [
            preprocess_verbatim(v, dictionary=self.dictionary).matching_text for v in verbatims
        ]
        probs, _, _, _ = self._score_matrix(canon_texts)
        return probs

    def rank_candidates_batch(
        self,
        verbatims: Sequence[str],
        *,
        top_k: int = 3,
    ) -> list[tuple[PreprocessedVerbatim, list[TermCandidate], bool]]:
        """Rank up to *top_k* distinct candidates per verbatim cleanly in batch."""
        preps = [preprocess_verbatim(v, dictionary=self.dictionary) for v in verbatims]
        if not preps:
            return []

        canon_texts = [p.matching_text for p in preps]
        probs_mat, cosines_mat, nnz_arr, word_hits_arr = self._score_matrix(canon_texts)

        # Precompute compound segment discovery probabilities if needed
        outputs: list[tuple[PreprocessedVerbatim, list[TermCandidate], bool]] = []
        for idx, prep in enumerate(preps):
            if prep.is_empty:
                outputs.append((prep, [], True))
                continue

            probs = probs_mat[idx]
            cosines = cosines_mat[idx]
            max_cos = float(np.max(cosines))
            is_ood = (
                nnz_arr[idx] == 0
                or (max_cos < self.min_cosine_ood and word_hits_arr[idx] == 0)
            )

            # Combine segment scores cleanly when compound ambiguity (e.g. N/V) is present
            if prep.is_ambiguous and prep.compound_segments:
                seg_texts = [
                    preprocess_verbatim(seg, dictionary=self.dictionary).matching_text
                    for seg in prep.compound_segments
                ]
                seg_texts = [s for s in seg_texts if s]
                order_scores: dict[int, tuple[float, float]] = {}
                # Primary class probabilities for full expression
                for c_idx in np.argsort(-probs)[:top_k]:
                    order_scores[int(c_idx)] = (float(probs[c_idx]), float(cosines[c_idx]))
                if seg_texts:
                    seg_probs, seg_cos, _, _ = self._score_matrix(seg_texts)
                    for s_i in range(len(seg_texts)):
                        best_c = int(np.argmax(seg_probs[s_i]))
                        weighted_p = float(seg_probs[s_i, best_c]) * 0.85
                        prev = order_scores.get(best_c)
                        if prev is None or weighted_p > prev[0]:
                            order_scores[best_c] = (weighted_p, float(seg_cos[s_i, best_c]))
                ranked_indices = sorted(
                    order_scores.keys(),
                    key=lambda c_i: (-order_scores[c_i][0], -order_scores[c_i][1], str(self.classes_[c_i])),
                )[:top_k]
                cands = []
                for c_i in ranked_indices:
                    tid = str(self.classes_[c_i])
                    term = self.dictionary.get_by_id(tid)
                    if term is None:
                        continue
                    p_val, c_val = order_scores[c_i]
                    cands.append(
                        TermCandidate(
                            term_id=tid,
                            preferred_term=term.preferred_term,
                            soc=term.soc,
                            score=round(min(1.0, max(0.0, c_val)), 4),
                            confidence=round(min(1.0, max(0.0, p_val)), 4),
                            match_method="tfidf_logreg",
                        )
                    )
                outputs.append((prep, cands, False))
                continue

            if is_ood:
                outputs.append((prep, [], True))
                continue

            # Deterministic sort by (-prob, -cosine, term_id)
            ranked = sorted(
                range(len(self.classes_)),
                key=lambda c_i: (-float(probs[c_i]), -float(cosines[c_i]), str(self.classes_[c_i])),
            )[:top_k]

            cands = []
            for c_i in ranked:
                tid = str(self.classes_[c_i])
                term = self.dictionary.get_by_id(tid)
                if term is None:
                    continue
                cands.append(
                    TermCandidate(
                        term_id=tid,
                        preferred_term=term.preferred_term,
                        soc=term.soc,
                        score=round(min(1.0, max(0.0, float(cosines[c_i]))), 4),
                        confidence=round(min(1.0, max(0.0, float(probs[c_i]))), 4),
                        match_method="tfidf_logreg",
                    )
                )
            outputs.append((prep, cands, is_ood))

        return outputs

    def _build_result(
        self,
        req: AECodingRequest,
        prep: PreprocessedVerbatim,
        candidates: list[TermCandidate],
        is_ood: bool,
    ) -> AECodingResult:
        decision = apply_confidence_gate(
            preprocessed=prep,
            candidates=candidates,
            auto_code_threshold=self.auto_code_threshold,
            conflict_margin=self.conflict_margin,
            min_candidate_score=self.min_cosine_ood,
            min_candidate_confidence=self.min_candidate_confidence,
            is_ood_or_unknown=is_ood,
        )
        return AECodingResult(
            ae_seq=req.ae_seq,
            usubjid=req.usubjid,
            verbatim=req.verbatim,
            verbatim_normalized=prep.normalized_text,
            top_candidates=decision.top_candidates,
            top_1_term_id=decision.top_1_term_id,
            top_1_confidence=decision.top_1_confidence,
            review_status=decision.review_status,
            review_reason=decision.review_reason,
            is_ambiguous=decision.is_ambiguous,
            model_version=self.model_version,
            disclaimer=(
                "TRAINED ML CLASSIFIER (TF-IDF + LOGISTIC REGRESSION) — "
                "For RZ-SIM-001 demonstration study on non-official CIL dictionary only."
            ),
        )

    def code(self, request: Union[AECodingRequest, dict[str, Any]]) -> AECodingResult:
        """Code one adverse event request with top-3 probabilities and safety gating."""
        return self.code_batch([request])[0]

    def code_batch(
        self,
        requests: Sequence[Union[AECodingRequest, dict[str, Any]]],
    ) -> list[AECodingResult]:
        """Code a batch of AE coding requests deterministically using vectorised scoring."""
        if not self.is_fitted:
            raise RuntimeError("TfidfLogRegAECoder must be fitted or loaded before inference.")

        parsed_reqs: list[AECodingRequest] = []
        for req in requests:
            if isinstance(req, dict):
                errors = validate_request(req)
                if errors:
                    raise ValueError("; ".join(f"{e.field}: {e.message}" for e in errors))
                parsed_reqs.append(AECodingRequest.model_validate(req))
            elif isinstance(req, AECodingRequest):
                errors = validate_request(req)
                if errors:
                    raise ValueError("; ".join(f"{e.field}: {e.message}" for e in errors))
                parsed_reqs.append(req)
            else:
                raise TypeError(
                    f"TfidfLogRegAECoder expects AECodingRequest or dict, got {type(req).__name__!r}"
                )

        if not parsed_reqs:
            return []

        ranked_batch = self.rank_candidates_batch([r.verbatim for r in parsed_reqs], top_k=3)
        return [
            self._build_result(req, prep, cands, is_ood)
            for req, (prep, cands, is_ood) in zip(parsed_reqs, ranked_batch)
        ]

    # ------------------------------------------------------------------
    # Safe Pickle-Free Persistence & SHA-256 Verified Loading
    # ------------------------------------------------------------------

    def save(
        self,
        artifact_dir: Union[str, Path] = DEFAULT_ARTIFACT_DIR,
        *,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> Path:
        """
        Persist fitted model weights and metadata without pickle/joblib.

        Writes ``weights.npz`` (pure numeric arrays), ``metadata.json``, and
        ``manifest.sha256.json``.
        """
        if not self.is_fitted or self.coef_ is None or self.intercept_ is None or self.class_centroids_ is None:
            raise RuntimeError("Cannot save an unfitted TfidfLogRegAECoder.")

        target_dir = Path(artifact_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        weights_path = target_dir / "weights.npz"
        metadata_path = target_dir / "metadata.json"
        manifest_path = target_dir / "manifest.sha256.json"

        arrays: dict[str, np.ndarray] = {
            "coef": self.coef_.astype(np.float32),
            "intercept": self.intercept_.astype(np.float64),
            "class_centroids": self.class_centroids_.astype(np.float32),
        }
        if self.char_vectorizer is not None:
            arrays["char_idf"] = np.asarray(self.char_vectorizer.idf_, dtype=np.float64)
        if self.word_vectorizer is not None:
            arrays["word_idf"] = np.asarray(self.word_vectorizer.idf_, dtype=np.float64)
        if self.svd_components_matrix_ is not None:
            arrays["svd_components_matrix"] = self.svd_components_matrix_.astype(np.float32)
        if self.svd_class_centroids_ is not None:
            arrays["svd_class_centroids"] = self.svd_class_centroids_.astype(np.float32)
        np.savez_compressed(weights_path, **arrays)

        label_mapping = {}
        for tid in self.classes_:
            term = self.dictionary.get_by_id(str(tid))
            label_mapping[str(tid)] = {
                "preferred_term": term.preferred_term if term else "",
                "soc": term.soc if term else "",
            }

        dict_sha = _sha256_file(DICTIONARY_JSON_PATH) if DICTIONARY_JSON_PATH.is_file() else ""
        meta = {
            "schema_version": "cil-ae-safe-artifact-v1",
            "model_version": self.model_version,
            "model_type": "TfidfLogRegAECoder",
            "serialization": "json+npz_no_pickle",
            "random_seed": self.random_state,
            "auto_code_threshold": self.auto_code_threshold,
            "conflict_margin": self.conflict_margin,
            "min_cosine_ood": self.min_cosine_ood,
            "min_candidate_confidence": self.min_candidate_confidence,
            "temperature": self.temperature_,
            "temperature_bounds": list(self.temperature_bounds),
            "feature_mode": self.feature_mode,
            "char_ngram_range": list(self.char_ngram_range),
            "word_ngram_range": list(self.word_ngram_range),
            "char_weight": self.char_weight,
            "word_weight": self.word_weight,
            "svd_components": self.svd_components,
            "char_min_df": self.char_min_df,
            "max_char_features": self.max_char_features,
            "max_word_features": self.max_word_features,
            "C": self.C,
            "class_weight": self.class_weight,
            "classes": [str(c) for c in self.classes_],
            "label_mapping": label_mapping,
            "char_vocabulary": (
                {k: int(v) for k, v in self.char_vectorizer.vocabulary_.items()}
                if self.char_vectorizer is not None
                else None
            ),
            "word_vocabulary": (
                {k: int(v) for k, v in self.word_vectorizer.vocabulary_.items()}
                if self.word_vectorizer is not None
                else None
            ),
            "dictionary_version": "CIL-ML-v0.1-DEMO",
            "dictionary_sha256": dict_sha,
            "dependency_versions": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pydantic": pydantic.__version__,
                "rapidfuzz": rapidfuzz.__version__,
            },
            "training_metadata": self.training_metadata,
            **(extra_metadata or {}),
        }
        with open(metadata_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)

        manifest = {
            "weights.npz": _sha256_file(weights_path),
            "metadata.json": _sha256_file(metadata_path),
            "dictionary_sha256": dict_sha,
        }
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)

        return target_dir

    @classmethod
    def load(
        cls,
        artifact_dir: Union[str, Path] = DEFAULT_ARTIFACT_DIR,
        *,
        dictionary: Optional[TermDictionary] = None,
        verify_dictionary_hash: bool = True,
    ) -> "TfidfLogRegAECoder":
        """
        Safely reconstruct a persisted :class:`TfidfLogRegAECoder` after SHA-256
        manifest verification and strict ``allow_pickle=False`` array loading.
        """
        target_dir = Path(artifact_dir)
        if target_dir.suffix in (".pkl", ".pickle", ".joblib"):
            raise ValueError(
                f"Refusing unsafe pickle/joblib model path {str(target_dir)!r}; use safe JSON+NPZ directory."
            )
        if not target_dir.is_dir():
            raise FileNotFoundError(f"Model artifact directory not found: {target_dir}")

        manifest_path = target_dir / "manifest.sha256.json"
        weights_path = target_dir / "weights.npz"
        metadata_path = target_dir / "metadata.json"

        for req_path in (manifest_path, weights_path, metadata_path):
            if not req_path.is_file():
                raise FileNotFoundError(f"Missing required model artifact file: {req_path}")

        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        if manifest.get("weights.npz") != _sha256_file(weights_path):
            raise ValueError("SHA-256 integrity verification failed for weights.npz")
        if manifest.get("metadata.json") != _sha256_file(metadata_path):
            raise ValueError("SHA-256 integrity verification failed for metadata.json")

        with open(metadata_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)

        if meta.get("serialization") != "json+npz_no_pickle":
            raise ValueError("Invalid serialization format in metadata.json")

        if verify_dictionary_hash and DICTIONARY_JSON_PATH.is_file():
            current_dict_sha = _sha256_file(DICTIONARY_JSON_PATH)
            expected_dict_sha = meta.get("dictionary_sha256", "")
            if expected_dict_sha and current_dict_sha != expected_dict_sha:
                raise ValueError(
                    "Dictionary hash mismatch between persisted model artifact and dictionary_data.json; "
                    "retrain the model cleanly."
                )

        # Preserve v0.3 explicit 0.15 floor when loading legacy v0.3 artifacts cleanly
        legacy_min_conf = 0.15 if "min_candidate_confidence" in meta and meta["min_candidate_confidence"] == 0.15 else meta.get("min_candidate_confidence")
        coder = cls(
            feature_mode=meta["feature_mode"],
            char_ngram_range=tuple(meta["char_ngram_range"]),
            word_ngram_range=tuple(meta["word_ngram_range"]),
            char_min_df=meta["char_min_df"],
            max_char_features=meta["max_char_features"],
            max_word_features=meta["max_word_features"],
            char_weight=float(meta.get("char_weight", 1.0)),
            word_weight=float(meta.get("word_weight", 1.0)),
            svd_components=int(meta.get("svd_components", 0)),
            C=meta["C"],
            class_weight=meta["class_weight"],
            random_state=meta["random_seed"],
            temperature_bounds=tuple(meta.get("temperature_bounds", [1.0, 5.0])),
            auto_code_threshold=meta["auto_code_threshold"],
            conflict_margin=meta["conflict_margin"],
            min_cosine_ood=meta["min_cosine_ood"],
            min_candidate_confidence=legacy_min_conf,
            dictionary=dictionary or TERM_DICTIONARY,
            model_version=meta["model_version"],
        )

        with np.load(weights_path, allow_pickle=False) as npz:
            coder.coef_ = np.asarray(npz["coef"], dtype=np.float64)
            coder.intercept_ = np.asarray(npz["intercept"], dtype=np.float64)
            coder.class_centroids_ = np.asarray(npz["class_centroids"], dtype=np.float64)
            char_idf = np.asarray(npz["char_idf"], dtype=np.float64) if "char_idf" in npz else None
            word_idf = np.asarray(npz["word_idf"], dtype=np.float64) if "word_idf" in npz else None
            coder.svd_components_matrix_ = (
                np.asarray(npz["svd_components_matrix"], dtype=np.float64)
                if "svd_components_matrix" in npz
                else None
            )
            coder.svd_class_centroids_ = (
                np.asarray(npz["svd_class_centroids"], dtype=np.float64)
                if "svd_class_centroids" in npz
                else None
            )

        if meta.get("char_vocabulary") is not None and char_idf is not None:
            coder.char_vectorizer = _rebuild_tfidf_vectorizer(
                vocab={k: int(v) for k, v in meta["char_vocabulary"].items()},
                idf=char_idf,
                analyzer="char_wb",
                ngram_range=tuple(meta["char_ngram_range"]),
                sublinear_tf=True,
            )
        if meta.get("word_vocabulary") is not None and word_idf is not None:
            coder.word_vectorizer = _rebuild_tfidf_vectorizer(
                vocab={k: int(v) for k, v in meta["word_vocabulary"].items()},
                idf=word_idf,
                analyzer="word",
                ngram_range=tuple(meta["word_ngram_range"]),
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-z0-9+]+\b",
            )

        coder.classes_ = np.asarray(meta["classes"], dtype=str)
        coder.temperature_ = float(meta["temperature"])
        coder.training_metadata = dict(meta.get("training_metadata", {}))
        coder.is_fitted = True
        return coder


__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DICTIONARY_JSON_PATH",
    "FeatureMode",
    "MODEL_VERSION",
    "TfidfLogRegAECoder",
]
