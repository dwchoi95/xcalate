#!/usr/bin/env python3
"""Xcalate entry point.

Dispatch only: each command runs main() of a module in src/experiments/,
which holds the code; run any command with --help for its options.

    python run.py generate --model-id ID --model-slug SLUG --gpu-label GPU \
        --method METHOD --output results/runs/NAME.jsonl
    python run.py compare RUN.jsonl...
    python run.py verify [--with-pass1]
    python run.py proofs
    python run.py llm-42 {prompts,serve,client} ...
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# command -> (module under src/experiments, what it does)
COMMANDS = {
    "generate": ("generate", "run one method on one benchmark and GPU and "
                             "write a record"),
    "compare": ("compare", "tasks on which the given runs produced one "
                           "string (XEMk)"),
    "verify": ("verify", "recompute every number of the paper and the "
                         "appendix from results/"),
    "proofs": ("proofs", "run the Z3 and Lean 4 checks of the theory"),
    "llm-42": ("llm42", "run LLM-42 on the same prompt token IDs"),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Xcalate: run a method, check agreement, recompute the "
                    "paper's numbers, check the proofs.",
        epilog="commands:\n" + "\n".join(
            f"  {name:<9} {help_}" for name, (_, help_) in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS, metavar="command")
    parser.add_argument("args", nargs=argparse.REMAINDER,
                        help="options of the command (see COMMAND --help)")
    args = parser.parse_args()
    module = importlib.import_module(f"experiments.{COMMANDS[args.command][0]}")
    sys.argv[0] = f"run.py {args.command}"   # usage lines name the command
    return module.main(args.args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
