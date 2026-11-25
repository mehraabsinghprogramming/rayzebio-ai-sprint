# ml-proposed-contracts

**PROPOSED** ML interface fixtures for the CIL safety platform.

> These are proposed by Mehraab Singh (ML Owner) and are **NOT finalized API contracts**.
> They must be reviewed and approved by the lead developer before being moved to `contracts/`.

## Purpose

This directory holds example input/output fixtures that the ML layer proposes as integration test artifacts. They document what the ML service *expects* to produce — not what has been agreed upon. All fixtures are validated against the Pydantic v2 models in `services/cil-safety/ml/ae_coding/interface.py` and `services/cil-safety/ml/lab/interface.py`.

## Status

| File | Examples | Status |
|------|----------|--------|
| `fixtures/ae_coding_examples.json` | 5 (clean, spelling variant, abbreviation, `N/V` ambiguous, unknown; uses `CIL-*` IDs) | PROPOSED |
| `fixtures/lab_grading_examples.json` | 10 (Platelets Normal & G1–G4, mixed units `/µL` & `g/L`, Creatinine `PENDING`, unsupported unit & contradictory LLN `UNKNOWN`) | PROPOSED |

## Process

1. ML team proposes fixtures here
2. Lead developer reviews
3. Agreed fixtures move to `contracts/fixtures/`
