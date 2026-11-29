"""One-command seeding: regenerate the fictional study and (re)build the service DB.

    cd services/cil-safety
    ../../.venv/bin/python scripts/seed.py                 # generate (seed 42) + load if DB empty
    ../../.venv/bin/python scripts/seed.py --reset         # wipe DB and reload (demo rehearsal)
    ../../.venv/bin/python scripts/seed.py --skip-generate --reset

Generates data/synthetic/{dm,ex,ae,lb}.csv and data/ground_truth/ (both gitignored)
with Mehraab's seeded generator, then loads them: AE coding, lab grading,
reconciliation, data-quality flags, review queue, and a DATA_LOADED audit entry.
Respects DATABASE_PATH / DATA_DIR from the environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_settings  # noqa: E402
from app.database.bootstrap import bootstrap, reset_database_file  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.ml_gateway import MLGateway  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reset", action="store_true", help="delete the SQLite DB before loading")
    p.add_argument("--skip-generate", action="store_true", help="reuse existing CSVs")
    p.add_argument("--data-dir", default=None, help="override DATA_DIR")
    a = p.parse_args()

    settings = load_settings()
    if a.data_dir:
        settings = replace(settings, data_dir=a.data_dir)
    configure_logging("WARNING")

    if not a.skip_generate:
        from ml.data_gen.generator import ClinicalDataGenerator

        data_dir = Path(settings.data_dir)
        ds = ClinicalDataGenerator(seed=a.seed).generate_all(
            output_dir=str(data_dir), ground_truth_dir=str(data_dir.parent / "ground_truth"))
        sys.stdout.write(f"generated seed={a.seed} -> {data_dir}: "
                         + ", ".join(f"{k.upper()}={len(v)}" for k, v in ds.items() if k in ("dm", "ex", "ae", "lb"))
                         + "\n")

    if a.reset:
        reset_database_file(settings.database_path)
        sys.stdout.write(f"reset {settings.database_path}\n")

    summary = bootstrap(settings, MLGateway(), actor="seed-script")
    if summary is None:
        sys.stdout.write("database already loaded; use --reset to reload\n")
    else:
        summary.pop("changes", None)
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
