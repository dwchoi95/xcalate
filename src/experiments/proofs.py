"""Run the machine checks of Lemmas 1-2 and Propositions 1-2.

    uv run --no-project --with z3-solver==5.4.1.0 python run.py proofs

Z3 checks the real-arithmetic statements (src/proofs/check_z3.py, 63
checks) and Lean 4 checks the induction of Proposition 2
(src/proofs/SequenceConsistency.lean). Both outputs are written to
results/proofs/; the exit status is non-zero if either check fails.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "src" / "proofs"
OUT = ROOT / "results" / "proofs"


def run(command: list[str], output: Path) -> int:
    done = subprocess.run(command, cwd=PROOFS, capture_output=True,
                          text=True)
    text = done.stdout + done.stderr
    output.write_text(text, encoding="utf-8")
    print(text.rstrip())
    print(f"-> {output.relative_to(ROOT)} (exit {done.returncode})\n")
    return done.returncode


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(
        argv)
    OUT.mkdir(parents=True, exist_ok=True)
    z3 = run([sys.executable, "check_z3.py"], OUT / "check_z3.out")
    lean = run(["lean", "SequenceConsistency.lean"],
               OUT / "sequence_consistency.out")
    return 1 if z3 or lean else 0
