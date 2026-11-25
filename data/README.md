# Data Directory Guide

This directory stores synthetic clinical trial data, small reference fixtures, and local evaluation ground truth for study `RZ-SIM-001`.

> **Disclaimer:** All data here is 100% synthetic and fictional. No real patient data is stored or committed anywhere in this repository.

---

## Directory Structure & Git Tracking Policy

| Path | Git Status | Purpose |
|------|------------|---------|
| `data/fixtures/` | **Version-controlled** | Small, deterministic reference fixtures (currently `.gitkeep` placeholder; add lightweight sample fixtures here as needed). |
| `ml-proposed-contracts/fixtures/` | **Version-controlled** | Proposed ML request/response JSON examples (`ae_coding_examples.json`, `lab_grading_examples.json`) for integration testing with the service team. |
| `data/synthetic/` | **Gitignored (`*.csv`, `*.parquet`, `*.feather`, `*.xlsx`)** | Locally generated SDTM-style synthetic datasets (`dm.csv`, `ex.csv`, `ae.csv`, `lb.csv`). Tracked directory via `.gitkeep` only. |
| `data/ground_truth/` | **Gitignored** | Locally generated protected ground-truth metadata (`ground_truth_metadata.json`) containing planted gaps and reference labels. Never commit or pass as model input. |

---

## Why `data/synthetic/` and `data/ground_truth/` Are Gitignored

1. **Deterministic local regeneration:** Running the generator with `--seed 42` reproduces the exact same CSVs (`dm.csv`, `ex.csv`, `ae.csv`, `lb.csv`) and `ground_truth_metadata.json` on any developer machine without bloating git history with generated tables.
2. **Leakage prevention:** Keeping `data/ground_truth/` out of version control and separated from ML inputs prevents accidental label leakage into model features, dictionary expansion, or prompts.
3. **Clean separation from fixtures:** Small, hand-curated reference artifacts belong in `data/fixtures/` and `ml-proposed-contracts/fixtures/`, which are explicitly tracked in `.gitignore`.

---

## Regenerating Synthetic Data Locally

Run from the repository root with the `.venv` activated:

```bash
source .venv/bin/activate
python services/cil-safety/ml/data_gen/run_generator.py --seed 42 --output-dir data/synthetic
```
