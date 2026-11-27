# Model Card — RayzeBio CIL AE Coding Engine (`CIL-AE-HYBRID-v0.4-DEMO`)

## 1. Model Details
- **Model Identifier:** `CIL-AE-HYBRID-v0.4-DEMO` (`HybridRerankerAECoder`, two-stage shortlist reranker)
- **Owner / Developer:** Mehraab Singh (ML Owner, Team B) — RayzeBio AI/ML Sprint (`RZ-SIM-001`)
- **Architecture:** Calibrated simplex mixture of six statistical/semantic NLP models (`char_wb (2,5)` balanced LogReg `0.2891`, `char (3,5)` balanced LogReg `0.1959`, generative `MultinomialNB` over word+char TF-IDF `0.1562`, weighted `word (1,2)+char_wb (2,5)` LogReg `0.1351`, dense `TruncatedSVD(180)` latent semantic LogReg `0.1261`, L2 class centroid cosine `0.0576`) plus RapidFuzz `token_set_ratio` (`0.0400`), followed by Stage-2 top-15 shortlist consensus refinement (`T = 0.85`).
- **Auto-Code Confidence Threshold:** `0.90` (selected strictly on `DEV_BENCHMARK_V1` for `>= 97%` auto-coding precision; conflict margin `< 0.12` routes to `CONFLICT`).
- **Serialisation & Integrity:** Pickle-free `json + compressed .npz` (`allow_pickle=False`) with SHA-256 verification ([manifest.sha256.json](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/models/artifacts/ae_hybrid_v04/manifest.sha256.json)).

## 2. Intended Use & Scope Constraints
- **Primary Intended Use:** Assist clinical data coders in the fictional `RZ-SIM-001` demonstration safety workbench by ranking top-3 candidate terms from the 100-term demonstration dictionary (`CIL-ML-v0.1-DEMO`), while routing low-confidence, negated, uncertain, conflicting, historical/resolved, multi-event, or out-of-distribution inputs strictly to human review (`REVIEW_REQUIRED`, `AMBIGUOUS`, `CONFLICT`).
- **Out-of-Scope / Prohibited Uses:** Real patient diagnosis, unsupervised regulatory MedDRA/WHODrug submission without qualified human coder review, or direct clinical decision-making without validated proprietary terminology licensing.

## 3. Training & Evaluation Data
- **Label Space:** `100` demonstration clinical Preferred Terms across `13` SOC categories (non-MedDRA).
- **Training Split (`TRAIN`):** `3,218` algorithmically composed dictionary variants (`seed=42`, zero custom validation paraphrases; strictly `< 0.85` RapidFuzz separation from held-out validation splits).
- **Development Evaluation (`DEV_BENCHMARK_V1`):** `299` held-out paraphrases (`val_vs_train=0`, `val_vs_dict=0`).
- **Secondary Development Holdout (`DEV_HOLDOUT_V2`):** `200` synthetic paraphrases (`val_vs_train=0`, `val_vs_dict=0`, `v1_vs_v2=0`) used in `TRAIN` deduplication filtering (not causally independent of the training pipeline).
- **Adversarial Safety Slice:** `36` cases testing negation, double negation, mixed grade+negation, historical/resolved text, uncertainty, ambiguity, injection, and OOD.
- **Independent Locked Test (`TEST_LOCKED`):** **Currently `0` human annotations (`PENDING_HUMAN_ANNOTATIONS`)**. Final production clinical metrics remain unverified against human-authored real EHR text until `>= 300` human annotations are curated via [run_locked_test_eval.py](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/evaluation/run_locked_test_eval.py).

## 4. Benchmark Performance Summary

| Dataset Split | Top-1 Acc | Top-3 Acc | Macro F1 | Auto Cov (`t=0.90`) | Auto Precision | Top-1 ECE | Safety Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `DEV_BENCHMARK_V1` (`n=299`) | 71.24% | 85.95% | 70.69% | 33.44% (`100/299`) | 98.00% (`2` err) | 0.0498 | 36/36 (100%) |
| `DEV_HOLDOUT_V2` (`n=200`, filtered-disjoint dev split) | 70.00% | 83.00% | 67.67% | 23.00% (`46/200`) | 97.83% (`1` err) | 0.0682 | 36/36 (100%) |

- **Inference Latency (CPU):** `0.43 ms/item` batch, `2.94 ms/item` single request.

## 5. Safety Guardrails & Known Limitations
- **Mandatory Safety Gate:** Deterministic preprocessor ([normalizer.py](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/preprocessing/normalizer.py)) + confidence gate ([gate.py](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/ae_coding/gate.py)) blocks `AUTO_CODED` for empty/malformed/prompt-injection text, negation/double-negation/resolved cues, uncertainty cues, polysemous/delimited multi-events, runner-up conflicts, `< 0.90` confidence, and `word_hits == 0` OOD inputs.
- **Known Semantic Limitations:** Closed-world 100-class formulation; visually similar oral mucosal conditions (`Stomatitis` vs `Mucositis`), sensory neuropathies (`Peripheral Sensory Neuropathy` vs `Paraesthesia`), and rare completely novel anatomical vocabulary absent from dictionary roots tend to trigger human review rather than high-confidence auto-coding. Lacks pretrained biomedical transformer embeddings (`torch` / `sentence-transformers` excluded for offline lightweight CPU reproducibility).

## 6. Governance & Monitoring Recommendations
- Audit `AUTO_CODED` vs coder-overridden verdicts weekly; monitor human-review rate spikes, OOD frequency, and Creatinine `PENDING` volumes.
- Reject unverified model reloads automatically if SHA-256 digests in [manifest.sha256.json](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/models/artifacts/ae_hybrid_v04/manifest.sha256.json) or `dictionary_data.json` fail verification.
