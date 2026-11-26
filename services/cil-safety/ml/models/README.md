# CIL Safety ML Model Artifacts (`services/cil-safety/ml/models/`)

**Model Version:** `CIL-AE-TFIDF-LR-v0.3-DEMO`  
**Artifact Directory:** `services/cil-safety/ml/models/artifacts/ae_tfidf_logreg/`

## Safe Serialization Format (No Pickle / Joblib)

To eliminate arbitrary code execution risks during model loading, persisted ML models **never** use `.pkl`, `.pickle`, or `.joblib` files:

- `weights.npz`: Pure numeric arrays (`coef`, `intercept`, `class_centroids`, `char_idf`) loaded strictly via `numpy.load(..., allow_pickle=False)`.
- `metadata.json`: Pure JSON configuration, `char_vocabulary`, label mapping (`CIL-*` → `preferred_term`, `soc`), random seed, temperature scalar (`0.650006`), validated confidence threshold (`0.95`), dictionary SHA-256 digest, and dependency versions.
- `manifest.sha256.json`: Cryptographic SHA-256 integrity checksums verified prior to loading weights in `TfidfLogRegAECoder.load()`.

## Exact Command to Recreate the Selected Model

From the repository root with `.venv` active (runs 100% locally without network access):

```bash
PYTHONPATH=services/cil-safety .venv/bin/python services/cil-safety/ml/ae_coding/train.py \
  --seed 42 \
  --report-json docs/day3_ae_validation_report.json
```
