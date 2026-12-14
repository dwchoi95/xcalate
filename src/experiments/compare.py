"""Compare runs of one model and report the tasks with one output string.

    python run.py compare results/humaneval/*-tinyllama-1.1b-xcalate.jsonl

Prints XEMk over the given runs (every generation of every run pooled) and,
for each task with more than one string, the first character at which two
of its strings differ. Exits non-zero if any task has more than one string.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_run(path: Path) -> dict[str, tuple[list[str], str]]:
    """Task id -> (hash of every generation, the first string)."""

    outputs: dict[str, tuple[list[str], str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("record") == "task":
                hashes = record.get("attempt_sha256") or [record["sha256"]]
                outputs[record["task_id"]] = (hashes, record["text"])
    return outputs


def first_difference(texts: list[str]) -> int | None:
    """First differing character between two first strings, if any."""

    distinct = sorted(set(texts))
    if len(distinct) < 2:
        return None
    left, right = distinct[:2]
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    runs = [read_run(path) for path in args.runs]
    tasks = sorted(set.intersection(*(set(run) for run in runs)))
    forked = []
    for task in tasks:
        hashes = {h for run in runs for h in run[task][0]}
        if len(hashes) > 1:
            forked.append((task, first_difference([run[task][1] for run in runs])))
    print(f"{len(tasks) - len(forked)}/{len(tasks)} tasks with one string "
          f"over {len(runs)} runs")
    for task, position in forked:
        where = ("within a run" if position is None
                 else f"from character {position}")
        print(f"  {task}: strings differ {where}")
    return 1 if forked else 0


if __name__ == "__main__":
    raise SystemExit(main())
