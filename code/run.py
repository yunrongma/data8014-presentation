"""Run the program execution experiments from the code directory."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = (
    "data",
    "train",
    "evaluate",
    "diagnostics",
    "suite",
    "report",
    "smoke",
    "mechanism_suite",
    "masking",
    "mechanism_report",
    "transfer",
    "transfer_suite",
    "transfer_report",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(*MODULES, "test", "validate", "assets"))
    parser.add_argument(
        "args", nargs=argparse.REMAINDER, help="Arguments for the command"
    )
    args = parser.parse_args()

    if args.command == "test":
        command = ["-m", "unittest", "discover", "-s", "tests", "-v"]
    elif args.command == "validate":
        command = ["validate_results.py"]
    elif args.command == "assets":
        command = ["build_assets.py"]
    else:
        command = ["-m", f"state_supervision.{args.command}"]

    result = subprocess.run([sys.executable, *command, *args.args], cwd=ROOT)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
