"""Mint a short-lived DEVELOPMENT JWT for Swagger / curl testing.

    cd services/cil-safety
    python scripts/make_dev_token.py SAFETY_PHYSICIAN --user dr-demo --minutes 120

Uses JWT_SECRET from the environment (defaults to the dev secret in .env.example).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_settings  # noqa: E402
from app.security.jwt_auth import issue_token  # noqa: E402
from app.security.rbac import Role  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=[r.value for r in Role])
    p.add_argument("--user", default="dev-user")
    p.add_argument("--minutes", type=int, default=60)
    a = p.parse_args()
    sys.stdout.write(issue_token(load_settings(), a.user, Role(a.role), a.minutes) + "\n")


if __name__ == "__main__":
    main()
