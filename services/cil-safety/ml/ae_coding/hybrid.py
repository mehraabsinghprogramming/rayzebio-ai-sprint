"""
Calibrated Multi-Expert Hybrid Ensemble (Candidate C) and Two-Stage Shortlist Reranker
(Candidate E) with MultinomialNB + Char/Word LogReg + Dense SVD (Candidate D) + RapidFuzz.

Author: Mehraab Singh (ML Owner)

Security & Reproducibility:
- Pure numeric JSON + compressed ``.npz`` persistence (``allow_pickle=False``) with
  SHA-256 manifest verification; zero ``pickle`` or ``joblib``.
- Identical :func:`ml.preprocessing.preprocess_verbatim` pipeline at train and inference.
- OOF Simplex optimization strictly inside ``TRAIN`` (grouped by ``group_id``).
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import pydantic
import rapidfuzz
from rapidfuzz import fuzz, process
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize as l2_normalize

from ml.config import AUTO_CODE_THRESHOLD, DEFAULT_SEED
from ml.preprocessing import PreprocessedVerbatim, preprocess_verbatim
from ml.terminology import TERM_DICTIONARY, TermDictionary

from .classifier import (
    DICTIONARY_JSON_PATH,
    _rebuild_tfidf_vectorizer,
    _sha256_file,
    _softmax,
)
from .gate import apply_confidence_gate
from .interface import (
    AECodingRequest,
    AECodingResult,
    TermCandidate,
    validate_request,
)

HYBRID_MODEL_VERSION = "CIL-AE-HYBRID-v0.4-DEMO"
DEFAULT_HYBRID_ARTIFACT_DIR = (
    Path(__file__).resolve().parent.parent / "models" / "artifacts" / "ae_hybrid_v04"
)

EXPERT_NAMES: tuple[str, ...] = (
    "lr_char_wb",
    "lr_char_raw",
    "lr_union",
    "nb_union",
    "centroid_cos",
    "svd_dense_lr",
    "rapidfuzz_tset",
)


class HybridRerankerAECoder:
    """
    Calibrated Multi-Expert Hybrid Ensemble (Candidate C) & Two-Stage Reranker (Candidate E).

    Integrates six heterogeneous statistical/semantic representations with lexical
    dictionary matching in calibrated simplex probability space:
    1. Subword character-boundary TF-IDF + Balanced LogReg (``char_wb (2,5)``)
    2. Cross-boundary character TF-IDF + Balanced LogReg (``char (3,5)``)
    3. Combined Word + Char TF-IDF + Regularized LogReg (``word (1,2) + char_wb (2,5)``)
    4. Generative Multinomial Naive Bayes over Word+Char TF-IDF (``alpha=0.12``)
    5. TF-IDF L2 Class Centroid Cosine Softmax (``tau=0.06``)
    6. Dense ``TruncatedSVD`` Latent Semantic Cosine + LogReg (``n_components=180``)
    7. Length-calibrated RapidFuzz ``token_set_ratio`` dictionary similarity

    Learned simplex weights and post-pool temperature ``T`` are fitted on
    out-of-fold ``TRAIN`` predictions (excluding direct dictionary seeds from RapidFuzz
    weight leakage), with optional Stage-2 shortlist consensus reranking.
    """

    def __init__(
        self,
        *,
        svd_components: int = 180,
        char_ngram_range: tuple[int, int] = (2, 5),
        char_raw_ngram_range: tuple[int, int] = (3, 5),
        word_ngram_range: tuple[int, int] = (1, 2),
        max_char_features: Optional[int] = 25000,
        max_word_features: Optional[int] = 12000,
        word_weight: float = 0.85,
        nb_alpha: float = 0.12,
        C_char: float = 8.0,
        C_char_raw: float = 6.0,
        C_union: float = 5.0,
        C_svd: float = 8.0,
        rf_weight: float = 0.04,
        two_stage_shortlist: bool = False,
        shortlist_k: int = 15,
        rerank_lex_bonus: float = 0.08,
        temperature_bounds: tuple[float, float] = (0.85, 3.0),
        auto_code_threshold: float = AUTO_CODE_THRESHOLD,
        conflict_margin: float = 0.12,
        min_cosine_ood: float = 0.155,
        min_rf_ood: float = 0.435,
        min_candidate_confidence: Optional[float] = None,
        random_state: int = DEFAULT_SEED,
        dictionary: Optional[TermDictionary] = None,
        model_version: str = HYBRID_MODEL_VERSION,
    ) -> None:
        self.svd_components = int(svd_components)
        self.char_ngram_range = tuple(char_ngram_range)
        self.char_raw_ngram_range = tuple(char_raw_ngram_range)
        self.word_ngram_range = tuple(word_ngram_range)
        self.max_char_features = max_char_features
        self.max_word_features = max_word_features
        self.word_weight = float(word_weight)
        self.nb_alpha = float(nb_alpha)
        self.C_char = float(C_char)
        self.C_char_raw = float(C_char_raw)
        self.C_union = float(C_union)
        self.C_svd = float(C_svd)
        self.rf_weight = float(rf_weight)
        self.two_stage_shortlist = bool(two_stage_shortlist)
        self.shortlist_k = int(shortlist_k)
        self.rerank_lex_bonus = float(rerank_lex_bonus)
        self.temperature_bounds = (float(temperature_bounds[0]), float(temperature_bounds[1]))
        self.auto_code_threshold = float(auto_code_threshold)
        self.conflict_margin = float(conflict_margin)
        self.min_cosine_ood = float(min_cosine_ood)
        self.min_rf_ood = float(min_rf_ood)
        self.min_candidate_confidence = (
            float(min_candidate_confidence) if min_candidate_confidence is not None else None
        )
        self.random_state = int(random_state)
        self.dictionary = dictionary or TERM_DICTIONARY
        self.model_version = model_version

        self.classes_: np.ndarray = np.array([], dtype=str)
        # Vectorisers
        self.char_wb_vec: Any = None
        self.char_raw_vec: Any = None
        self.word_vec: Any = None
        # Linear classifier matrices (pure numeric arrays)
        self.char_wb_coef_: Optional[np.ndarray] = None
        self.char_wb_intercept_: Optional[np.ndarray] = None
        self.char_raw_coef_: Optional[np.ndarray] = None
        self.char_raw_intercept_: Optional[np.ndarray] = None
        self.union_coef_: Optional[np.ndarray] = None
        self.union_intercept_: Optional[np.ndarray] = None
        self.union_centroids_: Optional[np.ndarray] = None
        # Generative MultinomialNB matrices
        self.nb_feature_log_prob_: Optional[np.ndarray] = None
        self.nb_class_log_prior_: Optional[np.ndarray] = None
        # Dense SVD classifier & centroids (Candidate D)
        self.svd_components_matrix_: Optional[np.ndarray] = None
        self.svd_coef_: Optional[np.ndarray] = None
        self.svd_intercept_: Optional[np.ndarray] = None
        self.svd_centroids_: Optional[np.ndarray] = None
        # Calibrated expert pooling weights & temperature
        self.expert_weights_: np.ndarray = np.array(
            [0.24, 0.12, 0.24, 0.22, 0.08, 0.06, 0.04], dtype=np.float64
        )
        self.base_temperatures_: np.ndarray = np.array([0.70, 0.70, 0.75, 0.65, 0.06, 0.75, 0.07], dtype=np.float64)
        self.temperature_: float = 1.0
        self.is_fitted: bool = False
        self.training_metadata: dict[str, Any] = {}

        self._init_dictionary_index()

    def _init_dictionary_index(self) -> None:
        self._dict_strings: list[str] = []
        self._dict_string_lens: np.ndarray = np.array([], dtype=np.float64)
        self._dict_string_class_idx: np.ndarray = np.array([], dtype=int)

        if len(self.classes_) == 0:
            ordered_terms = list(self.dictionary.terms)
        else:
            ordered_terms = [self.dictionary.get_by_id(str(c)) for c in self.classes_]  # type: ignore[misc]

        strings: list[str] = []
        cls_indices: list[int] = []
        for c_idx, term in enumerate(ordered_terms):
            if term is None:
                continue
            seen_s: set[str] = set()
            for raw_s in term.all_lookup_strings():
                prep = preprocess_verbatim(raw_s, dictionary=self.dictionary)
                if prep.is_empty or prep.is_ambiguous:
                    continue
                s_c = prep.matching_text
                if not s_c or s_c in seen_s:
                    continue
                seen_s.add(s_c)
                strings.append(s_c)
                cls_indices.append(c_idx)

        self._dict_strings = strings
        self._dict_string_lens = np.array([max(len(s), 1) for s in strings], dtype=np.float64)
        self._dict_string_class_idx = np.array(cls_indices, dtype=int)

    def _compute_rapidfuzz_cls(self, canon_texts: Sequence[str], n_classes: int) -> np.ndarray:
        """Compute length-aware RapidFuzz token_set_ratio max similarity per class ``(N, C)``."""
        n = len(canon_texts)
        rf_cls = np.zeros((n, n_classes), dtype=np.float64)
        if n == 0 or not self._dict_strings:
            return rf_cls

        q_arr = list(canon_texts)
        raw_tset = process.cdist(q_arr, self._dict_strings, scorer=fuzz.token_set_ratio, workers=1) / 100.0
        q_lens = np.array([max(len(s), 1) for s in q_arr], dtype=np.float64)[:, None]
        d_lens = self._dict_string_lens[None, :]
        len_ratio = np.minimum(q_lens, d_lens) / np.maximum(q_lens, d_lens)
        scored = raw_tset * (0.78 + 0.22 * len_ratio)
        for c_idx in range(n_classes):
            cols = np.where(self._dict_string_class_idx == c_idx)[0]
            if len(cols) > 0:
                rf_cls[:, c_idx] = np.max(scored[:, cols], axis=1)
        return rf_cls

    def _fit_all_experts_on_split(
        self,
        canon_texts: Sequence[str],
        y: np.ndarray,
        classes: np.ndarray,
    ) -> dict[str, Any]:
        """Fit all vectorisers and six statistical experts on one split cleanly."""
        cwb_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.char_ngram_range,
            lowercase=False,
            sublinear_tf=True,
            max_features=self.max_char_features,
            dtype=np.float64,
        )
        x_cwb = cwb_vec.fit_transform(canon_texts)
        cwb_clf = LogisticRegression(
            C=self.C_char,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2000,
            random_state=self.random_state,
        ).fit(x_cwb, y)

        craw_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=self.char_raw_ngram_range,
            lowercase=False,
            sublinear_tf=True,
            max_features=self.max_char_features,
            dtype=np.float64,
        )
        x_craw = craw_vec.fit_transform(canon_texts)
        craw_clf = LogisticRegression(
            C=self.C_char_raw,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2000,
            random_state=self.random_state,
        ).fit(x_craw, y)

        w_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=self.word_ngram_range,
            token_pattern=r"(?u)\b[a-z0-9+]+\b",
            lowercase=False,
            sublinear_tf=True,
            max_features=self.max_word_features,
            dtype=np.float64,
        )
        x_word = w_vec.fit_transform(canon_texts)
        x_union = l2_normalize(hstack([x_cwb, x_word * self.word_weight]), norm="l2", copy=True)

        u_clf = LogisticRegression(
            C=self.C_union,
            class_weight=None,
            solver="lbfgs",
            max_iter=2000,
            random_state=self.random_state,
        ).fit(x_union, y)

        nb_clf = MultinomialNB(alpha=self.nb_alpha).fit(x_union, y)

        centroids = np.zeros((len(classes), x_union.shape[1]), dtype=np.float64)
        for idx, cid in enumerate(classes):
            m = y == cid
            if np.any(m):
                mv = np.asarray(x_union[m].mean(axis=0)).ravel()
                nv = float(np.linalg.norm(mv))
                centroids[idx] = mv / nv if nv > 0.0 else mv

        k_svd = min(self.svd_components, x_union.shape[0] - 1, x_union.shape[1] - 1)
        svd = TruncatedSVD(n_components=max(k_svd, 8), random_state=self.random_state)
        z_svd = l2_normalize(svd.fit_transform(x_union), norm="l2", copy=True)
        svd_clf = LogisticRegression(
            C=self.C_svd,
            class_weight=None,
            solver="lbfgs",
            max_iter=2000,
            random_state=self.random_state,
        ).fit(z_svd, y)

        svd_cents = np.zeros((len(classes), z_svd.shape[1]), dtype=np.float64)
        for idx, cid in enumerate(classes):
            m = y == cid
            if np.any(m):
                mv = np.asarray(z_svd[m].mean(axis=0)).ravel()
                nv = float(np.linalg.norm(mv))
                svd_cents[idx] = mv / nv if nv > 0.0 else mv

        return {
            "cwb_vec": cwb_vec,
            "cwb_clf": cwb_clf,
            "craw_vec": craw_vec,
            "craw_clf": craw_clf,
            "w_vec": w_vec,
            "u_clf": u_clf,
            "nb_clf": nb_clf,
            "centroids": centroids,
            "svd": svd,
            "svd_clf": svd_clf,
            "svd_cents": svd_cents,
        }

    def _predict_expert_probs_from_bundle(
        self,
        canon_texts: Sequence[str],
        classes: np.ndarray,
        bundle: dict[str, Any],
    ) -> list[np.ndarray]:
        """Compute calibrated simplex probability matrices ``[(N, C), ...]`` for 6 learned experts."""
        cls_to_idx = {str(c): i for i, c in enumerate(classes)}
        n = len(canon_texts)
        n_c = len(classes)

        def _align_clf(clf: LogisticRegression, logits: np.ndarray, temp: float) -> np.ndarray:
            probs = _softmax(logits, temperature=temp)
            if list(clf.classes_) == list(classes):
                return probs
            out = np.full((n, n_c), 1e-10, dtype=np.float64)
            col_map = [cls_to_idx[str(c)] for c in clf.classes_]
            out[:, col_map] = probs
            out /= np.sum(out, axis=1, keepdims=True)
            return out

        x_cwb = bundle["cwb_vec"].transform(canon_texts)
        x_craw = bundle["craw_vec"].transform(canon_texts)
        x_word = bundle["w_vec"].transform(canon_texts)
        x_union = l2_normalize(hstack([x_cwb, x_word * self.word_weight]), norm="l2", copy=True)

        p_cwb = _align_clf(bundle["cwb_clf"], bundle["cwb_clf"].decision_function(x_cwb), self.base_temperatures_[0])
        p_craw = _align_clf(bundle["craw_clf"], bundle["craw_clf"].decision_function(x_craw), self.base_temperatures_[1])
        p_union = _align_clf(bundle["u_clf"], bundle["u_clf"].decision_function(x_union), self.base_temperatures_[2])

        # Naive Bayes via log-prob linear equation
        nb_clf: MultinomialNB = bundle["nb_clf"]
        nb_logits = np.asarray(x_union @ nb_clf.feature_log_prob_.T + nb_clf.class_log_prior_)
        if list(nb_clf.classes_) == list(classes):
            p_nb = _softmax(nb_logits, temperature=self.base_temperatures_[3])
        else:
            p_nb = np.full((n, n_c), 1e-10, dtype=np.float64)
            col_nb = [cls_to_idx[str(c)] for c in nb_clf.classes_]
            p_nb[:, col_nb] = _softmax(nb_logits, temperature=self.base_temperatures_[3])
            p_nb /= np.sum(p_nb, axis=1, keepdims=True)

        cos_u = np.clip(np.asarray(x_union @ bundle["centroids"].T), 0.0, 1.0)
        p_cos = _softmax(cos_u, temperature=self.base_temperatures_[4])

        z_svd = l2_normalize(x_union @ bundle["svd"].components_.T, norm="l2", copy=True)
        p_svd = _align_clf(bundle["svd_clf"], bundle["svd_clf"].decision_function(z_svd), self.base_temperatures_[5])
        return [p_cwb, p_craw, p_union, p_nb, p_cos, p_svd]

    def fit(
        self,
        raw_verbatims: Sequence[str],
        term_ids: Sequence[str],
        *,
        groups: Optional[Sequence[str]] = None,
        sources: Optional[Sequence[str]] = None,
        training_metadata: Optional[dict[str, Any]] = None,
    ) -> "HybridRerankerAECoder":
        """Fit six diverse statistical experts and learn OOF simplex weights + temperature."""
        if len(raw_verbatims) != len(term_ids) or len(raw_verbatims) == 0:
            raise ValueError("raw_verbatims and term_ids must be non-empty sequences of equal length.")

        canon_texts = [
            preprocess_verbatim(v, dictionary=self.dictionary).matching_text for v in raw_verbatims
        ]
        y = np.asarray(list(term_ids), dtype=str)
        classes = np.sort(np.unique(y))
        cls_to_idx = {c: idx for idx, c in enumerate(classes)}
        y_idx = np.array([cls_to_idx[c] for c in y], dtype=int)
        n = len(canon_texts)
        n_c = len(classes)

        self.classes_ = classes
        self._init_dictionary_index()

        # 4-fold OOF simplex optimization over statistical experts strictly inside TRAIN
        n_splits = 4
        if groups is not None and len(groups) == n:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            split_iter = list(splitter.split(canon_texts, y, np.asarray(list(groups), dtype=str)))
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            split_iter = list(splitter.split(canon_texts, y))

        oof_experts = [np.zeros((n, n_c), dtype=np.float64) for _ in range(6)]
        for tr_idx, va_idx in split_iter:
            x_tr = [canon_texts[i] for i in tr_idx]
            y_tr = y[tr_idx]
            x_va = [canon_texts[i] for i in va_idx]
            fold_bundle = self._fit_all_experts_on_split(x_tr, y_tr, classes)
            fold_probs = self._predict_expert_probs_from_bundle(x_va, classes, fold_bundle)
            for m_i in range(6):
                oof_experts[m_i][va_idx] = fold_probs[m_i]

        oof_stack = np.stack(oof_experts, axis=0)  # (6, N, C)

        # Optimize simplex weights across the 6 statistical experts cleanly on OOF NLL
        # with diversity L2 regularization so no single char-ngram model dominates.
        def _simplex_loss(w_raw: np.ndarray) -> float:
            w = w_raw / max(float(np.sum(w_raw)), 1e-8)
            p_mix = np.tensordot(w, oof_stack, axes=([0], [0]))  # (N, C)
            chosen = np.clip(p_mix[np.arange(n), y_idx], 1e-12, 1.0)
            ce = float(-np.mean(np.log(chosen)))
            reg = 0.80 * float(np.sum(w ** 2))
            return ce + reg

        w0 = np.array([0.24, 0.14, 0.24, 0.22, 0.08, 0.08], dtype=np.float64)
        opt_w = minimize(
            _simplex_loss,
            w0,
            method="SLSQP",
            bounds=[(0.06, 0.32)] * 6,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},
        )
        learned_stat_w = np.asarray(opt_w.x if opt_w.success else w0, dtype=np.float64)
        learned_stat_w = np.clip(learned_stat_w, 0.0, None)
        learned_stat_w /= np.sum(learned_stat_w)

        # Combine with conservative lexical RapidFuzz prior
        w_rf = min(max(self.rf_weight, 0.0), 0.20)
        full_weights = np.concatenate([learned_stat_w * (1.0 - w_rf), np.array([w_rf], dtype=np.float64)])
        self.expert_weights_ = full_weights

        # Calibrate post-pool temperature cleanly respecting temperature_bounds
        p_oof_mix = np.tensordot(learned_stat_w, oof_stack, axes=([0], [0]))
        log_oof = np.log(np.clip(p_oof_mix, 1e-9, 1.0))

        def _temp_loss(t_arr: np.ndarray) -> float:
            probs = _softmax(log_oof, temperature=float(t_arr[0]))
            chosen = np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0)
            return float(-np.mean(np.log(chosen)))

        opt_t = minimize(
            _temp_loss,
            x0=np.array([1.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[self.temperature_bounds],
        )
        self.temperature_ = float(round(float(opt_t.x[0]), 6)) if opt_t.success else 1.0

        # Fit final full-TRAIN experts
        full_bundle = self._fit_all_experts_on_split(canon_texts, y, classes)
        self.char_wb_vec = full_bundle["cwb_vec"]
        self.char_wb_coef_ = np.asarray(full_bundle["cwb_clf"].coef_, dtype=np.float64)
        self.char_wb_intercept_ = np.asarray(full_bundle["cwb_clf"].intercept_, dtype=np.float64)
        self.char_raw_vec = full_bundle["craw_vec"]
        self.char_raw_coef_ = np.asarray(full_bundle["craw_clf"].coef_, dtype=np.float64)
        self.char_raw_intercept_ = np.asarray(full_bundle["craw_clf"].intercept_, dtype=np.float64)
        self.word_vec = full_bundle["w_vec"]
        self.union_coef_ = np.asarray(full_bundle["u_clf"].coef_, dtype=np.float64)
        self.union_intercept_ = np.asarray(full_bundle["u_clf"].intercept_, dtype=np.float64)
        self.union_centroids_ = np.asarray(full_bundle["centroids"], dtype=np.float64)
        self.nb_feature_log_prob_ = np.asarray(full_bundle["nb_clf"].feature_log_prob_, dtype=np.float64)
        self.nb_class_log_prior_ = np.asarray(full_bundle["nb_clf"].class_log_prior_, dtype=np.float64)
        self.svd_components_matrix_ = np.asarray(full_bundle["svd"].components_, dtype=np.float64)
        self.svd_coef_ = np.asarray(full_bundle["svd_clf"].coef_, dtype=np.float64)
        self.svd_intercept_ = np.asarray(full_bundle["svd_clf"].intercept_, dtype=np.float64)
        self.svd_centroids_ = np.asarray(full_bundle["svd_cents"], dtype=np.float64)
        self.is_fitted = True

        self.training_metadata = {
            "n_train_examples": n,
            "n_classes": n_c,
            "n_char_wb_features": len(self.char_wb_vec.vocabulary_),
            "n_char_raw_features": len(self.char_raw_vec.vocabulary_),
            "n_word_features": len(self.word_vec.vocabulary_),
            "svd_components": int(self.svd_components_matrix_.shape[0]),
            "two_stage_shortlist": self.two_stage_shortlist,
            "shortlist_k": self.shortlist_k,
            "temperature": self.temperature_,
            "temperature_bounds": list(self.temperature_bounds),
            "expert_weights": {
                name: round(float(val), 4)
                for name, val in zip(EXPERT_NAMES, self.expert_weights_)
            },
            "random_state": self.random_state,
            **(training_metadata or {}),
        }
        return self

    def _score_verbatims(
        self,
        canon_texts: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(probs (N, C), cos_tfidf (N, C), rf_tset (N, C), nnz (N,), word_hits (N,))``."""
        assert self.char_wb_vec is not None and self.char_wb_coef_ is not None and self.char_wb_intercept_ is not None
        assert self.char_raw_vec is not None and self.char_raw_coef_ is not None and self.char_raw_intercept_ is not None
        assert self.word_vec is not None and self.union_coef_ is not None and self.union_intercept_ is not None
        assert self.union_centroids_ is not None and self.nb_feature_log_prob_ is not None and self.nb_class_log_prior_ is not None
        assert self.svd_components_matrix_ is not None and self.svd_coef_ is not None and self.svd_intercept_ is not None

        x_cwb = self.char_wb_vec.transform(canon_texts)
        x_craw = self.char_raw_vec.transform(canon_texts)
        x_word = self.word_vec.transform(canon_texts)
        x_union = l2_normalize(hstack([x_cwb, x_word * self.word_weight]), norm="l2", copy=True)

        nnz = np.asarray(x_union.getnnz(axis=1)).ravel()
        word_hits = np.asarray(x_word.getnnz(axis=1)).ravel()

        p_cwb = _softmax(x_cwb @ self.char_wb_coef_.T + self.char_wb_intercept_, self.base_temperatures_[0])
        p_craw = _softmax(x_craw @ self.char_raw_coef_.T + self.char_raw_intercept_, self.base_temperatures_[1])
        p_union = _softmax(x_union @ self.union_coef_.T + self.union_intercept_, self.base_temperatures_[2])
        p_nb = _softmax(np.asarray(x_union @ self.nb_feature_log_prob_.T + self.nb_class_log_prior_), self.base_temperatures_[3])

        cos_u = np.clip(np.asarray(x_union @ self.union_centroids_.T), 0.0, 1.0)
        p_cos = _softmax(cos_u, self.base_temperatures_[4])

        z_svd = l2_normalize(x_union @ self.svd_components_matrix_.T, norm="l2", copy=True)
        p_svd = _softmax(z_svd @ self.svd_coef_.T + self.svd_intercept_, self.base_temperatures_[5])

        rf_cls = self._compute_rapidfuzz_cls(canon_texts, len(self.classes_))
        p_rf = _softmax(rf_cls, self.base_temperatures_[6])

        expert_stack = np.stack([p_cwb, p_craw, p_union, p_nb, p_cos, p_svd, p_rf], axis=0)
        p_mix = np.tensordot(self.expert_weights_, expert_stack, axes=([0], [0]))

        if self.two_stage_shortlist and self.shortlist_k < len(self.classes_):
            # Stage-1 shortlist union across diverse experts + Stage-2 RapidFuzz/centroid consensus refinement
            k = self.shortlist_k
            top_u = np.argsort(-p_union, axis=1)[:, :k]
            top_c = np.argsort(-p_cwb, axis=1)[:, :k]
            top_n = np.argsort(-p_nb, axis=1)[:, :k]
            top_r = np.argsort(-rf_cls, axis=1)[:, :max(k // 2, 5)]
            refined_probs = np.copy(p_mix)
            for i in range(len(canon_texts)):
                keep = np.unique(np.concatenate([top_u[i], top_c[i], top_n[i], top_r[i]]))
                log_sub = np.log(np.clip(p_mix[i, keep], 1e-9, 1.0)) + self.rerank_lex_bonus * (
                    cos_u[i, keep] + rf_cls[i, keep]
                )
                sub_p = _softmax(log_sub[None, :], temperature=self.temperature_)[0]
                non_keep = np.setdiff1d(np.arange(len(self.classes_)), keep, assume_unique=True)
                residual = p_mix[i, non_keep]
                rem_mass = float(np.sum(residual))
                scale_keep = max(1.0 - rem_mass, 0.90)
                refined_probs[i, keep] = sub_p * scale_keep
                if rem_mass > 0.0:
                    refined_probs[i, non_keep] = residual * ((1.0 - scale_keep) / rem_mass)
            probs = refined_probs
        elif abs(self.temperature_ - 1.0) > 1e-4:
            probs = _softmax(np.log(np.clip(p_mix, 1e-9, 1.0)), temperature=self.temperature_)
        else:
            probs = p_mix

        return probs, cos_u, rf_cls, nnz, word_hits

    def predict_proba_verbatims(self, verbatims: Sequence[str]) -> np.ndarray:
        """Return calibrated full-class probability matrix ``(N, n_classes)``."""
        canon_texts = [
            preprocess_verbatim(v, dictionary=self.dictionary).matching_text for v in verbatims
        ]
        probs, _, _, _, _ = self._score_verbatims(canon_texts)
        return probs

    def rank_candidates_batch(
        self,
        verbatims: Sequence[str],
        *,
        top_k: int = 3,
    ) -> list[tuple[PreprocessedVerbatim, list[TermCandidate], bool]]:
        preps = [preprocess_verbatim(v, dictionary=self.dictionary) for v in verbatims]
        if not preps:
            return []

        canon_texts = [p.matching_text for p in preps]
        probs_mat, cos_mat, rf_mat, nnz_arr, word_hits_arr = self._score_verbatims(canon_texts)

        outputs: list[tuple[PreprocessedVerbatim, list[TermCandidate], bool]] = []
        for idx, prep in enumerate(preps):
            if prep.is_empty or prep.is_unsafe_or_injected:
                outputs.append((prep, [], True))
                continue

            probs = probs_mat[idx]
            cosines = cos_mat[idx]
            rfs = rf_mat[idx]
            max_cos = float(np.max(cosines))
            max_rf = float(np.max(rfs))
            is_ood = (
                nnz_arr[idx] == 0
                or (word_hits_arr[idx] == 0 and max_cos < self.min_cosine_ood and max_rf < self.min_rf_ood)
                or (max_cos < 0.08 and max_rf < 0.42)
            )

            if prep.is_ambiguous and prep.compound_segments:
                seg_texts = [
                    preprocess_verbatim(seg, dictionary=self.dictionary).matching_text
                    for seg in prep.compound_segments
                ]
                seg_texts = [s for s in seg_texts if s]
                order_scores: dict[int, tuple[float, float]] = {}
                for c_idx in np.argsort(-probs)[:top_k]:
                    order_scores[int(c_idx)] = (float(probs[c_idx]), float(max(cosines[c_idx], rfs[c_idx])))
                if seg_texts:
                    seg_probs, seg_cos, seg_rf, _, _ = self._score_verbatims(seg_texts)
                    for s_i in range(len(seg_texts)):
                        best_c = int(np.argmax(seg_probs[s_i]))
                        weighted_p = float(seg_probs[s_i, best_c]) * 0.85
                        prev = order_scores.get(best_c)
                        if prev is None or weighted_p > prev[0]:
                            order_scores[best_c] = (weighted_p, float(max(seg_cos[s_i, best_c], seg_rf[s_i, best_c])))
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
                            match_method="hybrid_reranker",
                        )
                    )
                outputs.append((prep, cands, False))
                continue

            if is_ood:
                outputs.append((prep, [], True))
                continue

            ranked = sorted(
                range(len(self.classes_)),
                key=lambda c_i: (
                    -float(probs[c_i]),
                    -float(max(cosines[c_i], rfs[c_i])),
                    str(self.classes_[c_i]),
                ),
            )[:top_k]

            cands = []
            for c_i in ranked:
                tid = str(self.classes_[c_i])
                term = self.dictionary.get_by_id(tid)
                if term is None:
                    continue
                sim_score = float(0.5 * cosines[c_i] + 0.5 * rfs[c_i])
                cands.append(
                    TermCandidate(
                        term_id=tid,
                        preferred_term=term.preferred_term,
                        soc=term.soc,
                        score=round(min(1.0, max(0.0, sim_score)), 4),
                        confidence=round(min(1.0, max(0.0, float(probs[c_i]))), 4),
                        match_method="hybrid_reranker",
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
                "TRAINED HYBRID ENSEMBLE & RERANKER (CHAR+WORD TF-IDF + NB + SVD + RAPIDFUZZ) — "
                "For RZ-SIM-001 demonstration study on non-official CIL dictionary only."
            ),
        )

    def code(self, request: Union[AECodingRequest, dict[str, Any]]) -> AECodingResult:
        return self.code_batch([request])[0]

    def code_batch(
        self,
        requests: Sequence[Union[AECodingRequest, dict[str, Any]]],
    ) -> list[AECodingResult]:
        if not self.is_fitted:
            raise RuntimeError("HybridRerankerAECoder must be fitted or loaded before inference.")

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
                    f"HybridRerankerAECoder expects AECodingRequest or dict, got {type(req).__name__!r}"
                )

        if not parsed_reqs:
            return []

        ranked_batch = self.rank_candidates_batch([r.verbatim for r in parsed_reqs], top_k=3)
        return [
            self._build_result(req, prep, cands, is_ood)
            for req, (prep, cands, is_ood) in zip(parsed_reqs, ranked_batch)
        ]

    # ------------------------------------------------------------------
    # Safe Pickle-Free Persistence with SHA-256 Verification
    # ------------------------------------------------------------------

    def save(
        self,
        artifact_dir: Union[str, Path] = DEFAULT_HYBRID_ARTIFACT_DIR,
        *,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted HybridRerankerAECoder.")

        assert self.char_wb_coef_ is not None and self.char_wb_intercept_ is not None
        assert self.char_raw_coef_ is not None and self.char_raw_intercept_ is not None
        assert self.union_coef_ is not None and self.union_intercept_ is not None
        assert self.union_centroids_ is not None
        assert self.nb_feature_log_prob_ is not None and self.nb_class_log_prior_ is not None
        assert self.svd_components_matrix_ is not None and self.svd_coef_ is not None
        assert self.svd_intercept_ is not None and self.svd_centroids_ is not None

        target_dir = Path(artifact_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        weights_path = target_dir / "weights.npz"
        metadata_path = target_dir / "metadata.json"
        manifest_path = target_dir / "manifest.sha256.json"

        arrays: dict[str, np.ndarray] = {
            "char_wb_coef": self.char_wb_coef_.astype(np.float32),
            "char_wb_intercept": self.char_wb_intercept_.astype(np.float64),
            "char_wb_idf": np.asarray(self.char_wb_vec.idf_, dtype=np.float64),
            "char_raw_coef": self.char_raw_coef_.astype(np.float32),
            "char_raw_intercept": self.char_raw_intercept_.astype(np.float64),
            "char_raw_idf": np.asarray(self.char_raw_vec.idf_, dtype=np.float64),
            "word_idf": np.asarray(self.word_vec.idf_, dtype=np.float64),
            "union_coef": self.union_coef_.astype(np.float32),
            "union_intercept": self.union_intercept_.astype(np.float64),
            "union_centroids": self.union_centroids_.astype(np.float32),
            "nb_feature_log_prob": self.nb_feature_log_prob_.astype(np.float32),
            "nb_class_log_prior": self.nb_class_log_prior_.astype(np.float64),
            "svd_components_matrix": self.svd_components_matrix_.astype(np.float32),
            "svd_coef": self.svd_coef_.astype(np.float32),
            "svd_intercept": self.svd_intercept_.astype(np.float64),
            "svd_centroids": self.svd_centroids_.astype(np.float32),
            "expert_weights": self.expert_weights_.astype(np.float64),
            "base_temperatures": self.base_temperatures_.astype(np.float64),
        }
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
            "schema_version": "cil-ae-safe-artifact-v2",
            "model_version": self.model_version,
            "model_type": "HybridRerankerAECoder",
            "serialization": "json+npz_no_pickle",
            "random_seed": self.random_state,
            "svd_components": self.svd_components,
            "char_ngram_range": list(self.char_ngram_range),
            "char_raw_ngram_range": list(self.char_raw_ngram_range),
            "word_ngram_range": list(self.word_ngram_range),
            "max_char_features": self.max_char_features,
            "max_word_features": self.max_word_features,
            "word_weight": self.word_weight,
            "nb_alpha": self.nb_alpha,
            "C_char": self.C_char,
            "C_char_raw": self.C_char_raw,
            "C_union": self.C_union,
            "C_svd": self.C_svd,
            "rf_weight": self.rf_weight,
            "two_stage_shortlist": self.two_stage_shortlist,
            "shortlist_k": self.shortlist_k,
            "rerank_lex_bonus": self.rerank_lex_bonus,
            "temperature": self.temperature_,
            "temperature_bounds": list(self.temperature_bounds),
            "auto_code_threshold": self.auto_code_threshold,
            "conflict_margin": self.conflict_margin,
            "min_cosine_ood": self.min_cosine_ood,
            "min_rf_ood": self.min_rf_ood,
            "min_candidate_confidence": self.min_candidate_confidence,
            "classes": [str(c) for c in self.classes_],
            "label_mapping": label_mapping,
            "char_wb_vocabulary": {k: int(v) for k, v in self.char_wb_vec.vocabulary_.items()},
            "char_raw_vocabulary": {k: int(v) for k, v in self.char_raw_vec.vocabulary_.items()},
            "word_vocabulary": {k: int(v) for k, v in self.word_vec.vocabulary_.items()},
            "dictionary_version": "CIL-ML-v0.1-DEMO",
            "dictionary_sha256": dict_sha,
            "dependency_versions": {
                "python": platform.python_version(),
                "scikit_learn": __import__("sklearn").__version__,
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
        artifact_dir: Union[str, Path] = DEFAULT_HYBRID_ARTIFACT_DIR,
        *,
        dictionary: Optional[TermDictionary] = None,
        verify_dictionary_hash: bool = True,
    ) -> "HybridRerankerAECoder":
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
                    "Dictionary hash mismatch between persisted model artifact and dictionary_data.json."
                )

        coder = cls(
            svd_components=int(meta["svd_components"]),
            char_ngram_range=tuple(meta["char_ngram_range"]),
            char_raw_ngram_range=tuple(meta["char_raw_ngram_range"]),
            word_ngram_range=tuple(meta["word_ngram_range"]),
            max_char_features=meta["max_char_features"],
            max_word_features=meta["max_word_features"],
            word_weight=float(meta["word_weight"]),
            nb_alpha=float(meta["nb_alpha"]),
            C_char=float(meta["C_char"]),
            C_char_raw=float(meta["C_char_raw"]),
            C_union=float(meta["C_union"]),
            C_svd=float(meta["C_svd"]),
            rf_weight=float(meta["rf_weight"]),
            two_stage_shortlist=bool(meta["two_stage_shortlist"]),
            shortlist_k=int(meta["shortlist_k"]),
            rerank_lex_bonus=float(meta["rerank_lex_bonus"]),
            temperature_bounds=tuple(meta.get("temperature_bounds", [0.85, 3.0])),
            auto_code_threshold=float(meta["auto_code_threshold"]),
            conflict_margin=float(meta["conflict_margin"]),
            min_cosine_ood=float(meta["min_cosine_ood"]),
            min_rf_ood=float(meta.get("min_rf_ood", 0.42)),
            min_candidate_confidence=meta.get("min_candidate_confidence"),
            random_state=int(meta["random_seed"]),
            dictionary=dictionary or TERM_DICTIONARY,
            model_version=meta["model_version"],
        )

        with np.load(weights_path, allow_pickle=False) as npz:
            coder.char_wb_coef_ = np.asarray(npz["char_wb_coef"], dtype=np.float64)
            coder.char_wb_intercept_ = np.asarray(npz["char_wb_intercept"], dtype=np.float64)
            char_wb_idf = np.asarray(npz["char_wb_idf"], dtype=np.float64)

            coder.char_raw_coef_ = np.asarray(npz["char_raw_coef"], dtype=np.float64)
            coder.char_raw_intercept_ = np.asarray(npz["char_raw_intercept"], dtype=np.float64)
            char_raw_idf = np.asarray(npz["char_raw_idf"], dtype=np.float64)

            word_idf = np.asarray(npz["word_idf"], dtype=np.float64)

            coder.union_coef_ = np.asarray(npz["union_coef"], dtype=np.float64)
            coder.union_intercept_ = np.asarray(npz["union_intercept"], dtype=np.float64)
            coder.union_centroids_ = np.asarray(npz["union_centroids"], dtype=np.float64)

            coder.nb_feature_log_prob_ = np.asarray(npz["nb_feature_log_prob"], dtype=np.float64)
            coder.nb_class_log_prior_ = np.asarray(npz["nb_class_log_prior"], dtype=np.float64)

            coder.svd_components_matrix_ = np.asarray(npz["svd_components_matrix"], dtype=np.float64)
            coder.svd_coef_ = np.asarray(npz["svd_coef"], dtype=np.float64)
            coder.svd_intercept_ = np.asarray(npz["svd_intercept"], dtype=np.float64)
            coder.svd_centroids_ = np.asarray(npz["svd_centroids"], dtype=np.float64)

            coder.expert_weights_ = np.asarray(npz["expert_weights"], dtype=np.float64)
            coder.base_temperatures_ = np.asarray(npz["base_temperatures"], dtype=np.float64)

        coder.char_wb_vec = _rebuild_tfidf_vectorizer(
            vocab={k: int(v) for k, v in meta["char_wb_vocabulary"].items()},
            idf=char_wb_idf,
            analyzer="char_wb",
            ngram_range=tuple(meta["char_ngram_range"]),
            sublinear_tf=True,
        )
        coder.char_raw_vec = _rebuild_tfidf_vectorizer(
            vocab={k: int(v) for k, v in meta["char_raw_vocabulary"].items()},
            idf=char_raw_idf,
            analyzer="char",
            ngram_range=tuple(meta["char_raw_ngram_range"]),
            sublinear_tf=True,
        )
        coder.word_vec = _rebuild_tfidf_vectorizer(
            vocab={k: int(v) for k, v in meta["word_vocabulary"].items()},
            idf=word_idf,
            analyzer="word",
            ngram_range=tuple(meta["word_ngram_range"]),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-z0-9+]+\b",
        )

        coder.classes_ = np.asarray(meta["classes"], dtype=str)
        coder._init_dictionary_index()
        coder.temperature_ = float(meta["temperature"])
        coder.training_metadata = dict(meta.get("training_metadata", {}))
        coder.is_fitted = True
        return coder


__all__ = [
    "DEFAULT_HYBRID_ARTIFACT_DIR",
    "EXPERT_NAMES",
    "HYBRID_MODEL_VERSION",
    "HybridRerankerAECoder",
]
