"""Reproduce the reconciliation precision/recall reported in docs/evaluation-report.md §8.

    cd services/cil-safety
    ../../.venv/bin/python scripts/evaluate_reconciliation.py --seed 42

Regenerates the seeded study into a temp dir (ground truth included), loads it into a
temp DB through the real service code path, scores every severe lab with Mehraab's
independent scorer, runs the 9 shared scenarios, and writes
docs/reconciliation-evaluation.json. Exits 1 if recall < 1.0 or any scenario fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import REPO_ROOT, load_settings  # noqa: E402
from app.database.bootstrap import bootstrap  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.ml_gateway import MLGateway  # noqa: E402
from app.reconciliation.evaluation import scenario_report, score_database  # noqa: E402
from ml.data_gen.generator import ClinicalDataGenerator  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(REPO_ROOT / "docs" / "reconciliation-evaluation.json"))
    a = p.parse_args()
    configure_logging("WARNING")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ClinicalDataGenerator(seed=a.seed).generate_all(
            output_dir=str(tmp_path / "synthetic"), ground_truth_dir=str(tmp_path / "ground_truth"))
        settings = replace(load_settings(), database_path=str(tmp_path / "eval.db"),
                           data_dir=str(tmp_path / "synthetic"))
        ml = MLGateway()
        bootstrap(settings, ml, actor="evaluation-script")
        result = score_database(settings.database_path, tmp_path / "synthetic" / "lb.csv",
                                tmp_path / "ground_truth" / "ground_truth_metadata.json")

    scenarios = scenario_report()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": a.seed,
        "ae_model_version": ml.model_version,
        "lab_rule_version": ml.lab_rule_version,
        "window_days": settings.reconciliation_window_days,
        **result,
        "scenarios": {"passed": sum(s["passed"] for s in scenarios), "total": len(scenarios), "results": scenarios},
    }
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for mode, s in report["scores"].items():
        sys.stdout.write(f"{mode:>20}: TP={s['true_positives']} FP={s['false_positives']} "
                         f"FN={s['false_negatives']} TN={s['true_negatives']} "
                         f"precision={s['precision']} recall={s['recall']} f1={s['f1_score']}\n")
    sys.stdout.write(f"{'scenarios':>20}: {report['scenarios']['passed']}/{report['scenarios']['total']}\n"
                     f"wrote {a.out}\n")
    ok = report["scores"]["strict"]["recall"] == 1.0 and report["scenarios"]["passed"] == report["scenarios"]["total"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
