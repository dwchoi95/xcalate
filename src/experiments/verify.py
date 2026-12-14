"""Recompute the numbers of the paper and its appendix.

    python run.py verify                # pass@1 from the lists in results/pass1.json
    python run.py verify --with-pass1   # rerun the official HumanEval tests

Python 3.11 standard library only: no GPU, no network, no model download.
Each section follows a place in the paper and prints every number as
``paper/recomputed``; a value that differs is marked ``!``. Cells the paper
still shows as ``?`` (runs in progress) are listed as pending until their
records appear in results/; then they are printed with the recomputed value.
The exit status is 1 if any number shown in the paper fails to reproduce.

--with-pass1 executes model-generated programs, each in its own process with
a 10 s CPU limit, a 1 GiB address-space limit (where the platform allows one)
and a 15 s timeout, so it is off by default. It recomputes the pass lists
behind every pass@1 value and checks them against results/pass1.json, which
the default run uses instead.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DATA = ROOT / "data"

SMALL = ("tinyllama-1.1b", "gemma-2-2b", "qwen2.5-coder-3b", "phi4-mini")
NAME = {"tinyllama-1.1b": "TinyLlama-1.1B", "gemma-2-2b": "Gemma-2-2B",
        "qwen2.5-coder-3b": "Qwen2.5-Coder-3B", "phi4-mini": "Phi-4 Mini",
        "qwen2.5-coder-7b": "Qwen2.5-Coder-7B",
        "qwen2.5-coder-14b": "Qwen2.5-Coder-14B",
        "stablelm-2-1.6b": "StableLM-2-1.6B", "falcon3-1b": "Falcon3-1B",
        "olmo-2-1b": "OLMo-2-1B", "smollm2-1.7b": "SmolLM2-1.7B"}
GPU_NAME = {"h100": "H100", "rtx3080ti": "RTX 3080 Ti",
            "rtx3090": "RTX 3090", "rtx5090": "RTX 5090"}


# === reporting ================================================================

CHECKED: list[str] = []
MISMATCH: list[str] = []
PENDING: list[str] = []


def cell(label: str, paper: str, value: str | None) -> str:
    """One number: the paper's string against the recomputed string.

    ``value`` is None when the records behind it are not in results/ yet;
    ``paper`` is "?" where the paper still waits for those records.
    """
    if value is None:
        PENDING.append(f"{label}: no records yet")
        return f"{paper}/pending"
    if paper == "?":
        PENDING.append(f"{label}: paper ?, recomputed {value}")
        return f"?/{value}"
    CHECKED.append(label)
    if paper == value:
        return f"{paper}/{value}"
    MISMATCH.append(f"{label}: paper {paper}, recomputed {value}")
    return f"{paper}/{value} !"


def claim(label: str, paper: str, value: str | None) -> None:
    """A number from the running text, on its own line."""
    print(f"  {label:<66} {cell(label, paper, value)}")


def table(title: str, columns: list[str], rows: list[list[str]]) -> None:
    print(f"\n  {title}")
    widths = [max(len(str(r[i])) for r in rows + [columns])
              for i in range(len(columns))]
    for row in [columns] + rows:
        print("    " + "  ".join(str(v).ljust(w)
                                for v, w in zip(row, widths)).rstrip())


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def f(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def pct(num: float, den: float, digits: int = 1) -> str:
    return f"{100 * num / den:.{digits}f}"


def of164(value: str | None) -> str | None:
    """Counts out of the 164 tasks, or a 'low-high' range of them, as the
    paper prints them: percent with one decimal."""
    if value is None or value == "--":
        return value
    return "-".join(pct(int(v), 164) for v in value.split("-"))


def span(values, digits: int | None = None, sep: str = "-") -> str:
    """'low-high' as the paper writes a range, or one value if equal."""
    show = (lambda v: str(v)) if digits is None else (lambda v: f(v, digits))
    low, high = show(min(values)), show(max(values))
    return low if low == high else f"{low}{sep}{high}"


def n(value: int) -> str:
    return f"{value:,}"


def within(value: float, bound: float) -> str:
    """A bound stated in the paper: the bound if the value meets it at the
    paper's precision, else the value."""
    return f(bound, 2) if round(value, 2) <= bound else f(value, 4)


# === records ==================================================================

def exists(*rels: str) -> bool:
    return all((RES / rel).exists() for rel in rels)


def stream(rel: str):
    path = RES / rel
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@lru_cache(maxsize=None)
def records(rel: str) -> tuple[dict, dict[str, dict], dict]:
    """(header, {task_id: task record}, footer) of one run record."""
    header, tasks, footer = {}, {}, {}
    for row in stream(rel):
        kind = row.get("record")
        if kind == "header":
            header = row
        elif kind == "task":
            tasks[row["task_id"]] = row
        elif kind == "footer":
            footer = row
    return header, tasks, footer


def tasks(rel: str) -> dict[str, dict]:
    return records(rel)[1]


def controller(rel: str) -> dict:
    return records(rel)[2]["controller"]


def seconds(rel: str) -> float:
    """Time of a run: per-task generation seconds summed (no model load)."""
    return sum(t["seconds"] for t in tasks(rel).values())


def one_string(rels: list[str], attempts: bool = False) -> int:
    """XEM: tasks whose outputs, pooled over the runs, are a single string.

    With ``attempts`` every generation of a k-generation run counts, by the
    hashes of all its attempts; otherwise the first generation of each run.
    """
    runs = [tasks(rel) for rel in rels]
    ids = set(runs[0])
    assert all(set(run) == ids for run in runs), rels
    count = 0
    for task_id in ids:
        if attempts:
            pooled = {h for run in runs for h in run[task_id]["attempt_sha256"]}
        else:
            pooled = {run[task_id]["sha256"] for run in runs}
        count += len(pooled) == 1
    return count


def maybe(rels: list[str], fn):
    """fn(rels) when every record exists, else None (a pending cell)."""
    return fn(rels) if exists(*rels) else None


def he(gpu: str, slug: str, method: str) -> str:
    """The HumanEval run of a GPU that Tables 2 and 4 compare.

    On the H100 and the RTX 3080 Ti the four small models ran with two
    compile caches; the comparisons across GPUs use cache A (reused).
    """
    cache = "-cacheA" if gpu in ("h100", "rtx3080ti") and slug in SMALL \
        and method in ("batch-invariant", "xcalate") else ""
    return f"humaneval/{gpu}-{slug}-{method}{cache}.jsonl"


def mcnemar(lost: int, gained: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs.

    Appendix C.1 "Benchmarks and scoring" (Statistics)."""
    total = lost + gained
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(lost, gained) + 1))
    return min(1.0, 2 * tail / 2 ** total)


# === HumanEval pass@1 ==========================================================

def strip_code_fence(text: str) -> str:
    stripped = text.lstrip()
    if not stripped.startswith("```"):
        return text
    body = []
    for line in stripped.splitlines()[1:]:
        if line.strip().startswith("```"):
            break
        body.append(line)
    return "\n".join(body)


def should_indent(first_line: str) -> bool:
    stripped = first_line.lstrip()
    if not stripped or first_line.startswith((" ", "\t")):
        return False
    return not stripped.startswith(("def ", "class ", "from ", "import "))


def extract(text: str, entry_point: str) -> str:
    """The completion's code (appendix, "HumanEval extraction").

    Cut at the end of the first fenced block and at the first of the stop
    strings. A completion that defines the entry point at top level is a
    full program and keeps its imports and helpers; any other is also cut at
    the first top-level def or class and appended to the task prompt.
    """
    text = strip_code_fence(text.replace("\r\n", "\n"))
    fence = text.find("\n```")
    if fence >= 0:
        text = text[:fence]
    stops = ["\nif __name__", "\nprint(", "\n# Example", "\nassert "]
    if not re.search(rf"^def {re.escape(entry_point)}\(", text, re.M):
        stops = ["\nclass ", "\ndef "] + stops
    for stop in stops:
        cut = text.find(stop)
        if cut >= 0:
            text = text[:cut]
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and should_indent(lines[0]):
        lines = [f"    {line}" if line else line for line in lines]
    return "\n".join(lines).rstrip() + "\n"


RUNNER = r'''
import json, sys, resource
payload = json.loads(sys.stdin.read())
try:
    resource.setrlimit(resource.RLIMIT_CPU, (10, 11))
    if hasattr(resource, "RLIMIT_AS"):
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass
try:
    ns = {}
    exec(payload["source"], ns)
    exec(payload["test"], ns)
    ns["check"](ns[payload["entry_point"]])
    print(json.dumps({"passed": True}))
except BaseException as exc:
    print(json.dumps({"passed": False, "error": type(exc).__name__}))
'''


@lru_cache(maxsize=None)
def humaneval() -> dict[str, dict]:
    with gzip.open(DATA / "humaneval" / "HumanEval.jsonl.gz", "rt",
                   encoding="utf-8") as handle:
        return {row["task_id"]: row for row in map(json.loads, handle)}


def program(task_id: str, text: str) -> str:
    task = humaneval()[task_id]
    code = extract(text, task["entry_point"])
    if code.lstrip().startswith(("def ", "from ", "import ")):
        return code
    return task["prompt"] + code


def passes(task_id: str, source: str) -> bool:
    """Run the official tests in a fresh interpreter. A run killed by the CPU
    limit (no JSON verdict on its last line) or timed out is a failure."""
    task = humaneval()[task_id]
    payload = {"source": source, "test": task["test"],
               "entry_point": task["entry_point"]}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(
                [sys.executable, "-I", "-c", RUNNER],
                input=json.dumps(payload), text=True, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, timeout=15, cwd=tmp, check=False)
    except subprocess.TimeoutExpired:
        return False
    lines = done.stdout.strip().splitlines()
    try:
        return bool(lines and json.loads(lines[-1]).get("passed"))
    except ValueError:
        return False


def pass1_files() -> list[str]:
    """Runs whose pass@1 the paper reports."""
    rels = [p.relative_to(RES).as_posix() for p in sorted(
        list(RES.glob("humaneval/*-batch-invariant*.jsonl"))
        + list(RES.glob("humaneval/*-xcalate*.jsonl"))
        + list(RES.glob("ablation/*-xcalate-fixed-rule.jsonl")))]
    # The other techniques of Table 2.
    rels += [r for s in SMALL for m in ("layercast", "margingate", "llm-42")
             for r in table2_runs(s, m) if exists(r)]
    return rels


def score(rels: list[str]) -> dict[str, list[str]]:
    """{run: sorted task ids that pass}; each distinct program runs once."""
    jobs = {}
    for rel in rels:
        for task_id, row in tasks(rel).items():
            jobs[(task_id, program(task_id, row["text"]))] = None
    keys = sorted(jobs)
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for key, ok in zip(keys, pool.map(lambda k: passes(*k), keys)):
            jobs[key] = ok
    return {rel: sorted((t for t, row in tasks(rel).items()
                         if jobs[(t, program(t, row["text"]))]),
                        key=lambda t: int(t.split("/")[1]))
            for rel in rels}


def write_pass_lists() -> None:
    """Used by the release builder to precompute results/pass1.json."""
    lists = score(pass1_files())
    (RES / "pass1.json").write_text(json.dumps(lists, indent=1) + "\n")


PASS: dict[str, set[str]] = {}


def load_pass_lists(rerun: bool) -> None:
    stored = json.loads((RES / "pass1.json").read_text())
    if rerun:
        print("\nRunning the official HumanEval tests "
              f"({len(pass1_files())} runs) ...")
        fresh = score(pass1_files())
        for rel, passed in fresh.items():
            stored_list = stored.get(rel)
            label = f"pass list of {rel}"
            if stored_list is None:
                PENDING.append(f"{label}: not in pass1.json, recomputed")
            elif stored_list != passed:
                diff = sorted(set(stored_list) ^ set(passed))
                MISMATCH.append(f"{label}: differs from pass1.json at {diff}")
            else:
                CHECKED.append(label)
        print(f"  {len(fresh)} pass lists recomputed; "
              f"{sum(fresh[r] == stored.get(r) for r in fresh)} equal "
              "results/pass1.json")
        stored = fresh
    PASS.update({rel: set(v) for rel, v in stored.items()})


def pass1(rel: str) -> int | None:
    return len(PASS[rel]) if rel in PASS else None


# === GSM8K =====================================================================

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def gsm8k_answer(text: str) -> float | None:
    """Rule fixed before any GSM8K output was read: the number after the
    last '####', else in the last \\boxed{}, else the last number
    (Appendix C.1 "Benchmarks and scoring", GSM8K extraction)."""
    for pattern in (rf"####\s*\$?({NUMBER})", rf"\\boxed\{{\s*\$?({NUMBER})"):
        found = re.findall(pattern, text)
        if found:
            return float(found[-1].replace(",", ""))
    found = re.findall(NUMBER, text)
    return float(found[-1].replace(",", "")) if found else None


@lru_cache(maxsize=None)
def gsm8k_gold() -> dict[str, float]:
    with (DATA / "gsm8k" / "test.jsonl").open(encoding="utf-8") as handle:
        return {f"GSM8K/{i}": float(json.loads(line)["answer"]
                                    .split("####")[-1].strip()
                                    .replace(",", ""))
                for i, line in enumerate(handle)}


def correct(row: dict) -> bool:
    answer = gsm8k_answer(row["text"])
    return answer is not None and answer == gsm8k_gold()[row["task_id"]]


def gsm8k_full(slug: str, method: str) -> dict[str, dict] | None:
    """All 1,319 problems: the first 164 plus the four blocks, each block's
    pair from one GPU (appendix, Table "GSM8K")."""
    first_gpu, blocks = GSM8K_FULL[slug]
    rels = [f"gsm8k/{first_gpu}-{slug}-{method}.jsonl"] + [
        f"gsm8k/{gpu}-{slug}-{method}-b{start}.jsonl"
        for gpu, start in blocks]
    if not exists(*rels):
        return None
    merged = {}
    for rel in rels:
        merged.update(tasks(rel))
    assert len(merged) == 1319, (slug, method, len(merged))
    return merged


GSM8K_FULL = {
    "tinyllama-1.1b": ("rtx3080ti", [("rtx3080ti", b)
                                     for b in (164, 453, 742, 1031)]),
    "gemma-2-2b": ("rtx3080ti", [("rtx3080ti", 164), ("rtx3080ti", 453),
                                 ("rtx3090", 742), ("rtx3090", 1031)]),
    "qwen2.5-coder-3b": ("h100", [("h100", 164), ("h100", 453),
                                  ("rtx3090", 742), ("rtx3090", 1031)]),
    "phi4-mini": ("h100", [("h100", b) for b in (164, 453, 742, 1031)]),
}


# === per-decision records ======================================================

def changed(row: dict) -> bool:
    """Did an escalated decision commit a token other than the GPU's own?

    gpu_argmax in the records is the first index of a top-2 sort of the GPU
    logits, which at an exact tie (gap 0) is the higher-id tied token, while
    the sampler takes the lower id; there the reference changed the token
    iff it chose gpu_argmax or above. This rule reproduces the controller's
    per-task changed_tokens on every audited task (checked below).
    """
    if row["branch"] != "escalated":
        return False
    if row["gpu_top2_gap"] == 0:
        return row["reference_selected"] >= row["gpu_argmax"]
    return row["reference_selected"] != row["gpu_argmax"]


@lru_cache(maxsize=None)
def audit(gpu: str, slug: str) -> dict:
    """One pass over the per-decision audit records of one run."""
    run = tasks(f"audit/{gpu}-{slug}-xcalate-audit.jsonl")
    s = {"decisions": 0, "kept": 0, "kept_agree": 0, "slack90": 0,
         "above32": 0, "above32_ok": 0, "unique": True, "violations": [],
         "changes": {}, "tie_changes": 0, "selected": {}, "escalated": {},
         "commit": {}, "task157": []}
    for row in stream(f"audit/{gpu}-{slug}-xcalate-audit-decisions.jsonl.gz"):
        s["decisions"] += 1
        s["selected"][(row["task_id"], row["prefix_tokens"])] = \
            row["reference_selected"]
        kept = row["branch"] == "kept"
        s["commit"][(row["task_id"], row["prefix_tokens"])] = (
            kept, row["gpu_argmax"] if kept else row["reference_selected"])
        s["unique"] &= row["reference_top2_gap"] > 0
        if row["task_id"] == "HumanEval/157":
            s["task157"].append(row)
        if row["branch"] == "kept":
            margin = row["gpu_top2_gap"]
            s["kept"] += 1
            s["kept_agree"] += row["gpu_argmax"] == row["reference_argmax"]
            s["slack90"] += row["pairwise_slack"] > 0.9 * margin
            if margin > 3.2:
                s["above32"] += 1
                s["above32_ok"] += row["pairwise_slack"] > 0
            if row["pairwise_slack"] <= 0:
                position = (row["prefix_tokens"]
                            - run[row["task_id"]]["prompt_token_count"])
                s["violations"].append((row["task_id"], position, margin,
                                        row["pairwise_slack"],
                                        row["max_abs_deviation"]))
        else:
            s["escalated"].setdefault(row["task_id"], []).append(row)
            if changed(row):
                s["changes"][row["task_id"]] = \
                    s["changes"].get(row["task_id"], 0) + 1
                s["tie_changes"] += row["gpu_top2_gap"] == 0
    s["changes_match"] = all(s["changes"].get(t, 0) == r["changed_tokens"]
                             for t, r in run.items())
    s["changed"] = sum(r["changed_tokens"] for r in run.values())
    return s


def first_change(rows: list[dict]) -> dict | None:
    """The first escalated decision that changed the GPU's token."""
    return next((r for r in sorted(rows, key=lambda r: r["prefix_tokens"])
                 if changed(r)), None)


# === sections ==================================================================

def table1_and_section2() -> None:
    section("Section 2.2 and Table 1: the limitation of existing techniques")
    across = TABLE2_XEM
    rows = []
    for slug in SMALL:
        # Same GPU: every session with a new cache on the H100 (ten for
        # Batch-invariant, two for the others).
        same = [
            maybe([f"eight_models/h100-{slug}-batch-invariant-s{i:02d}"
                   ".jsonl.gz" for i in range(10)], one_string),
            maybe([he("h100", slug, "layercast"),
                   f"humaneval/h100-{slug}-layercast-s2.jsonl"], one_string),
            maybe([he("h100", slug, "margingate"),
                   f"humaneval/h100-{slug}-margingate-s2.jsonl"], one_string),
            maybe([f"llm-42/h100-{slug}-llm-42.jsonl",
                   f"llm-42/h100-{slug}-llm-42-s2.jsonl"], one_string)]
        row = [NAME[slug]]
        for method, value, value_x in zip(
                ("batch-inv.", "LayerCast", "MarginGate", "LLM-42"),
                same, across[slug][:4]):
            # Caption: "on the H100 alone ... 100 in every cell".
            same_cell = cell(f"Table 1 same GPU {method} {slug} (%)", "100",
                             None if value is None else pct(value, 164, 0))
            row.append(f"{same_cell} | {value_x}")
        rows.append(row)
    table("Table 1 (%): same GPU (caption) | across GPUs (cells, as Table 2)",
          ["Model", "Batch-inv.", "LayerCast", "MarginGate", "LLM-42"], rows)

    eight = eight_model_counts()
    total = sum(v[2] for v in eight.values())
    claim("eight models, pairs with one string over 20 sessions (of 1,312)",
          "583", str(total))
    claim("  share (abstract/intro '44%')", "44", pct(total, 1312, 0))
    a = he("rtx3080ti", "phi4-mini", "batch-invariant")
    b = "humaneval/rtx3080ti-phi4-mini-batch-invariant-cacheB.jsonl"
    claim("Phi-4 Mini, RTX 3080 Ti cache rebuilt: programs changed (%)",
          "83.5", pct(164 - one_string([a, b]), 164))
    claim("  pass rate cache A -> cache B (%)", "76.8 -> 74.4",
          f"{pct(len(PASS[a]), 164)} -> {pct(len(PASS[b]), 164)}")
    claim("Phi-4 Mini Batch-invariant pass@1 range over GPUs (%)",
          "74.4-77.4", of164(span(BI_PASS["phi4-mini"])))

    # Where the strings part (Phi-4 Mini, H100 vs RTX 3080 Ti, top-5
    # log-probabilities at every decision). Log-probabilities are fp32, so
    # a gap of 0.5 between bf16 logits can read 0.50000006: gaps are
    # compared with a 1e-6 tolerance.
    h = tasks("humaneval/h100-phi4-mini-batch-invariant-top5.jsonl.gz")
    r = tasks("humaneval/rtx3080ti-phi4-mini-batch-invariant-top5.jsonl.gz")

    differ = tie = within = 0
    for task_id in h:
        a_ids, b_ids = h[task_id]["token_ids"], r[task_id]["token_ids"]
        if h[task_id]["text"] == r[task_id]["text"]:
            continue
        differ += 1
        i = next(k for k in range(min(len(a_ids), len(b_ids)))
                 if a_ids[k] != b_ids[k])
        top_a = h[task_id]["top_candidates"][i]
        top_b = r[task_id]["top_candidates"][i]
        gaps = sorted([top_a[0][1] - top_a[1][1], top_b[0][1] - top_b[1][1]])
        tie += gaps[0] == 0
        within += gaps[1] <= 0.5 + 1e-6
    claim("Phi-4 Mini top-5 pair: tasks with different outputs",
          "137", str(differ))
    every = lambda n: "every" if n == differ else f"{n}/{differ}"
    claim("Phi-4 Mini H100 vs RTX 3080 Ti, every task with different "
          "outputs: one GPU tied its top two exactly at the first "
          "difference", "every", every(tie))
    claim("  ... and the top-two gap of the other GPU was at most 0.5",
          "every", every(within))


TABLE2_PAPER = {  # % of 164; XEM1 then pass@1, each for BI, LayerCast,
    # MarginGate, LLM-42, Xcalate
    "tinyllama-1.1b": ("14.6", "87.8", "20.7", "14.0", "100.0",
                       "9.1", "8.5-9.1", "8.5-9.8", "8.5-9.1", "9.1"),
    "gemma-2-2b": ("17.7", "--", "17.1", "11.6", "100.0",
                   "43.3-44.5", "42.7", "43.3-43.9", "43.3-44.5", "42.7"),
    "qwen2.5-coder-3b": ("80.5", "98.2", "72.0", "64.0", "100.0",
                         "84.1", "84.1", "83.5-84.8", "83.5-85.4", "84.1"),
    "phi4-mini": ("4.9", "89.6", "17.7", "6.7", "100.0",
                  "74.4-77.4", "75.6-76.2", "74.4-75.6", "75.0-76.2",
                  "76.2"),
}
TABLE2_METHODS = ("batch-invariant", "layercast", "margingate", "llm-42",
                  "xcalate")
TABLE2_XEM: dict[str, list[str]] = {}
TABLE2_XEM_VALUES: dict[str, list[str | None]] = {}
BI_PASS: dict[str, list[int]] = {}
FOUR = ("h100", "rtx3080ti", "rtx3090", "rtx5090")
THREE = ("h100", "rtx3090", "rtx5090")  # LayerCast and MarginGate
BI_ENVS = [("h100", ""), ("rtx3080ti", "A"), ("rtx3080ti", "B"),
           ("rtx3090", ""), ("rtx5090", "")]


def bi_env(gpu: str, cache: str, slug: str, method: str) -> str:
    if cache == "B":
        return f"humaneval/{gpu}-{slug}-{method}-cacheB.jsonl"
    return he(gpu, slug, method)


def table2_runs(slug: str, method: str) -> list[str]:
    """The runs of Table 2 for one model and method, one per GPU."""
    gpus = FOUR if method in ("batch-invariant", "llm-42", "xcalate") \
        else THREE
    if method == "llm-42":
        return [f"llm-42/{g}-{slug}-llm-42.jsonl" for g in gpus]
    return [he(g, slug, method) for g in gpus]


def table2() -> None:
    section("Table 2 (RQ1): HumanEval, one string over the GPUs compared "
            "(XEM1) and pass@1")
    rows = []
    base_pass: dict[str, list[list[int]]] = {}
    for slug, paper in TABLE2_PAPER.items():
        xem = []
        for method in TABLE2_METHODS:
            rels = table2_runs(slug, method)
            present = [rel for rel in rels if exists(rel)]
            if method == "layercast" and len(present) == 1:
                xem.append("--")  # runs on one GPU only
            else:
                xem.append(maybe(rels, lambda r: str(one_string(r))))
        BI_PASS[slug] = [pass1(bi_env(g, c, slug, "batch-invariant"))
                         for g, c in BI_ENVS]
        x_pass = {pass1(bi_env(g, c, slug, "xcalate")) for g, c in BI_ENVS}
        assert len(x_pass) == 1, (slug, x_pass)  # one score on every GPU
        # The other techniques: every GPU they ran on in Table 2.
        base_pass[slug] = [BI_PASS[slug]] + [
            [pass1(r) for r in table2_runs(slug, m) if exists(r)]
            for m in ("layercast", "margingate", "llm-42")]
        values = [of164(v) for v in xem + [span(p) for p in base_pass[slug]]
                  + [str(next(iter(x_pass)))]]
        cols = ("Batch-inv.", "LayerCast", "MarginGate", "LLM-42", "Xcalate")
        cols = tuple(f"XEM1 {c}" for c in cols) + tuple(
            f"pass@1 {c}" for c in cols)
        TABLE2_XEM_VALUES[slug] = values
        TABLE2_XEM[slug] = [cell(f"Table 2 {c} {slug}", p, v)
                            for c, p, v in zip(cols, paper, values)]
        rows.append([NAME[slug]] + TABLE2_XEM[slug])
    table("paper/recomputed, % of 164; four GPUs (LayerCast, MarginGate: "
          "H100, RTX 3090, RTX 5090); XEM1 then pass@1",
          ["Model"] + [f"{k} {m}" for k in ("XEM1", "pass@1")
                       for m in ("BI", "LC", "MG", "L42", "X")], rows)
    best_gap = max((max(BI_PASS[s]) - next(iter(
        {pass1(bi_env(g, c, s, "xcalate")) for g, c in BI_ENVS}))) / 164
        for s in SMALL)
    claim("Intro: Xcalate within ... points of the best Batch-inv. GPU "
          "(rounded)", "2", f(100 * best_gap, 0))
    for k, (name, paper) in enumerate((
            ("Batch-invariant", "4.9-80.5"), ("LayerCast", "87.8-98.2"),
            ("MarginGate", "17.1-72.0"), ("LLM-42", "6.7-64.0"))):
        values = [float(TABLE2_XEM_VALUES[s][k]) for s in SMALL
                  if TABLE2_XEM_VALUES[s][k] not in ("--", None)]
        claim(f"Section 4.2: {name}, XEM1 range over the four models (%)",
              paper, span(values, 1))
    inside = sum(min(v for p in base_pass[s] for v in p)
                 <= pass1(he("h100", s, "xcalate"))
                 <= max(v for p in base_pass[s] for v in p) for s in SMALL)
    claim("Section 4.2: Xcalate pass@1 within the range of existing "
          "techniques (models)", "4 of 4", f"{inside} of {len(SMALL)}")
    same = sum(PASS.get(he("h100", s, "layercast"))
               == PASS[he("h100", s, "xcalate")] for s in SMALL)
    claim("Section 4.2: Xcalate passes the same tasks as LayerCast (fp32) "
          "on the H100 (models)", "4 of 4", f"{same} of {len(SMALL)}")
    below = {s: min(BI_PASS[s]) - pass1(he("h100", s, "xcalate"))
             for s in SMALL}
    claim("Xcalate below the lowest Batch-invariant value only on (tasks)",
          "gemma-2-2b (1)", ",".join(f"{s} ({d})" for s, d in below.items()
                                     if d > 0))


def rq1_text() -> None:
    section("Section 4.2 (RQ1): text")
    bi, xc = [], []
    for slug in SMALL:
        envs = [f"k3/{g}-{slug}-{{}}-cache{c}.jsonl"
                for g in ("h100", "rtx3080ti") for c in "AB"]
        bi.append(one_string([e.format("batch-invariant") for e in envs],
                             attempts=True))
        xc.append(one_string([e.format("xcalate") for e in envs],
                             attempts=True))
    claim("XEM3 (twelve outputs) Xcalate, all four models (every task)",
          "164", span(xc))
    claim("XEM3 Batch-invariant, range over the four models (%)",
          "8.5-80.5", of164(span(bi)))
    claim("Table 2 XEM3 Batch-inv. per model (%)", "22.0/28.7/80.5/8.5",
          "/".join(of164(str(v)) for v in bi))
    claim("Table 2 XEM3 Xcalate per model (%)", "100.0/100.0/100.0/100.0",
          "/".join(of164(str(v)) for v in xc))

    changes = sum(audit(g, s)["changed"] for g in ("h100", "rtx3080ti")
                  for s in SMALL)
    ties = sum(audit(g, s)["tie_changes"] for g in ("h100", "rtx3080ti")
               for s in SMALL)
    claim("tokens Xcalate changed vs the GPU argmax (H100, RTX 3080 Ti)",
          "2,614", n(changes))
    claim("  of them at an exact bf16 tie", "2,471", n(ties))
    claim("  share (%)", "94.5", pct(ties, changes))


def tie_direction() -> tuple[int, int, int, int]:
    """Phi-4 Mini, 40 tasks on the RTX 3080 Ti: at an exact GPU tie the
    record's gpu_argmax is the higher-id tied token (see changed()). The
    reference picked it (larger id), something below it (counted as the
    smaller tied token; the records do not keep the second token), or a
    token above it (another token)."""
    rows = list(stream("reference/rtx3080ti-phi4-mini-xcalate-probe40-"
                       "decisions.jsonl"))
    ties = [r for r in rows if r["gpu_top2_gap"] == 0]
    hi = sum(r["reference_argmax"] == r["gpu_argmax"] for r in ties)
    lo = sum(r["reference_argmax"] < r["gpu_argmax"] for r in ties)
    third = sum(r["reference_argmax"] > r["gpu_argmax"] for r in ties)
    return hi, lo, third, len(ties)


def lost_gained(gpu: str, cache: str) -> tuple[list, list]:
    """(model, task) pairs Xcalate lost and gained against Batch-invariant
    on one GPU and cache, pooled over the four small models."""
    lost, gained = [], []
    for slug in SMALL:
        b = PASS[bi_env(gpu, cache, slug, "batch-invariant")]
        x = PASS[bi_env(gpu, cache, slug, "xcalate")]
        lost += [(slug, t) for t in sorted(b - x)]
        gained += [(slug, t) for t in sorted(x - b)]
    return lost, gained


COST_RUNS: list[tuple[str, str, str, str, str]] = []


def cost_runs() -> list[tuple[str, str, str, str, str]]:
    """The 33 (benchmark, model, GPU) runs of Tables 2 and 4 with Xcalate and
    Batch-invariant on the same host."""
    if COST_RUNS:
        return COST_RUNS
    for slug in SMALL:
        for gpu in FOUR:
            COST_RUNS.append(("humaneval", slug, gpu,
                              he(gpu, slug, "batch-invariant"),
                              he(gpu, slug, "xcalate")))
    for slug, gpus in (("qwen2.5-coder-7b", THREE),
                       ("qwen2.5-coder-14b", ("h100", "rtx5090"))):
        for gpu in gpus:
            COST_RUNS.append(("humaneval", slug, gpu,
                              he(gpu, slug, "batch-invariant"),
                              he(gpu, slug, "xcalate")))
    for slug, gpus in [(s, ("h100", "rtx3080ti")) for s in SMALL] + [
            ("qwen2.5-coder-7b", ("h100", "rtx3090")),
            ("qwen2.5-coder-14b", ("h100", "rtx5090"))]:
        for gpu in gpus:
            COST_RUNS.append(("gsm8k", slug, gpu,
                              f"gsm8k/{gpu}-{slug}-batch-invariant.jsonl",
                              f"gsm8k/{gpu}-{slug}-xcalate.jsonl"))
    return COST_RUNS


def ratio(bi: str, xc: str) -> float:
    return seconds(xc) / seconds(bi)


def verified_runs() -> list[tuple[str, str, str]]:
    out = []
    for bench, gpus, models in VERIFY_LAYOUT:
        for gpu in gpus:
            for slug in models:
                suffix = "" if bench == "humaneval" else "-gsm8k"
                rel = f"verified/{gpu}-{slug}-xcalate-verified{suffix}.jsonl"
                if exists(rel):
                    out.append((bench, gpu, slug))
    return out


def verify_overhead(bench: str, gpu: str, slug: str) -> float:
    """Verification time relative to the decoding time of the same run."""
    suffix = "" if bench == "humaneval" else "-gsm8k"
    rows = tasks(f"verified/{gpu}-{slug}-xcalate-verified{suffix}.jsonl")
    check = sum(r["verify_seconds"] for r in rows.values())
    total = sum(r["seconds"] for r in rows.values())
    return check / (total - check)


VERIFY_LAYOUT = (
    ("humaneval", ("h100", "rtx3090", "rtx5090"),
     SMALL + ("qwen2.5-coder-7b", "qwen2.5-coder-14b")),
    ("gsm8k", ("h100", "rtx5090"), SMALL),
)


def rq2() -> None:
    section("Section 4.3 (RQ2) and Figure 3: fidelity and cost")
    pairs = [(g, s) for g in ("h100", "rtx3080ti") for s in SMALL]
    kept = sum(audit(g, s)["kept"] for g, s in pairs)
    agree = sum(audit(g, s)["kept_agree"] for g, s in pairs)
    slack = sum(audit(g, s)["slack90"] for g, s in pairs)
    violations = [(g, s, v) for g, s in pairs for v in audit(g, s)[
        "violations"]]
    claim("kept decisions audited", "507,274", n(kept))
    claim("  ... where the GPU top-1 was the reference argmax", "507,274",
          n(agree))
    claim("  ... with at least 90% of the margin as slack (%)", "97.4",
          pct(slack, kept))
    claim("  decisions where the condition failed", "6",
          str(len(violations)))
    claim("  ... all of Phi-4 Mini", "phi4-mini",
          ",".join(sorted({s for _, s, _ in violations})))
    claim("  ... margins", "1.25-1.75",
          span([v[2] for _, _, v in violations], 2))

    common = same = 0
    for slug in SMALL:
        a, b = audit("h100", slug)["selected"], audit("rtx3080ti", slug)[
            "selected"]
        keys = set(a) & set(b)
        common += len(keys)
        same += sum(a[k] == b[k] for k in keys)
    claim("references of the two hosts: common positions", "281,824",
          n(common))
    claim("  ... with the same token", "281,824", n(same))
    flips, flip_same = {}, 0
    for slug in SMALL:
        a, b = audit("h100", slug)["commit"], audit("rtx3080ti", slug)[
            "commit"]
        keys = [k for k in set(a) & set(b) if a[k][0] != b[k][0]]
        flips[slug] = len(keys)
        flip_same += sum(a[k][1] == b[k][1] for k in keys)
    claim("positions where one GPU kept and the other escalated", "1,184",
          n(sum(flips.values())))
    claim("  ... per model (appendix)", "336/307/60/481",
          "/".join(str(flips[s]) for s in SMALL))
    claim("  ... where both committed the same token", "1,184", n(flip_same))
    claim("four CPUs: positions with the same argmax", "280,587",
          n(sum(replay_agreement()[s] for s in SMALL)))
    claim("threads / attention: positions with the same argmax", "19,762",
          n(sum(refcheck_summary()[s]["positions"] for s in REFCHECK)))
    claim("audit runs with the same strings as the escalation-only runs",
          "8", str(schedule_invariant_runs()))

    ratios = [ratio(bi, xc) for *_, bi, xc in cost_runs()]
    claim("cost: runs of RQ1 and RQ4 (Tables 2 and 4)", "33", str(len(ratios)))
    claim("  Xcalate / Batch-invariant time, mean", "3.3",
          f(sum(ratios) / len(ratios), 1))
    claim("  ... range", "1.6-5.3", span(ratios, 1))
    phi = he("h100", "phi4-mini", "xcalate")
    claim("Appendix (cost): Phi-4 Mini H100, reference seconds of the "
          "total", "1,961/2,866",
          f"{n(round(controller(phi)['reference_seconds']))}/"
          f"{n(round(seconds(phi)))}")
    claim("Phi-4 Mini ratio over the four hosts", "2.5-5.1",
          span([ratio(he(g, 'phi4-mini', 'batch-invariant'),
                      he(g, 'phi4-mini', 'xcalate')) for g in FOUR], 1))
    rates = {b: [100 * controller(xc)["escalation_rate"]
                 for bench, *_, xc in cost_runs() if bench == b]
             for b in ("humaneval", "gsm8k")}
    claim("escalated decisions on HumanEval (%)", "3.5-12.0",
          span(rates["humaneval"], 1))
    claim("escalated decisions on GSM8K (%)", "8.3-14.0",
          span(rates["gsm8k"], 1))
    bi = {s: seconds(he(cpu_host(s), s, "batch-invariant")) for s in CPU_ONLY}
    xc_bi = [xc / bi[s] for s, _, _, xc in cpu_only_rows()]
    only_bi = cpu_only_slowdown()
    claim("Figure 3: Xcalate / Batch-invariant, one host per model",
          "2.2/4.1/2.6/3.6/4.0", "/".join(f(v, 1) for v in xc_bi))
    claim("Figure 3: CPU only / Batch-invariant, one host per model",
          "8.8/15.5/14.9/13.4/16.6", "/".join(f(v, 1) for v in only_bi))
    claim("Section 4.3: Xcalate range in Figure 3", "2.2-4.1",
          span(xc_bi, 1))
    claim("Section 4.3: CPU-only range in Figure 3", "8.8-16.6",
          span(only_bi, 1))
    speed = [r[2] / r[3] for r in cpu_only_rows()]
    claim("faster than CPU-only decoding, mean", "4.3",
          f(sum(speed) / len(speed), 1))
    claim("  ... range", "3.7-5.8", span(speed, 1))
    slow = cpu_only_slowdown()
    claim("Intro and Section 2.2: CPU-only decoding / Batch-invariant "
          "time, mean (rounded)", "14", f(sum(slow) / len(slow), 0))
    over = [verify_overhead(*r) for r in verified_runs()]
    claim("verified mode added to the decoding time (%)", "16-50",
          span([100 * v for v in over], 0))
    esc = controller(phi)["escalation_count"]
    processed = controller(phi)["reference"]["reference_processed_token_count"]
    claim("Section 3.3: tokens per reference call, Phi-4 Mini (about)",
          "15", f(processed / esc, 0))


def gpu_recompute_fp32_rels(slug: str) -> list[str]:
    gpus = ("h100", "rtx5090") if slug == "phi4-mini" else THREE
    return [f"ablation/{g}-{slug}-xcalate-gpu-recompute-fp32.jsonl" for g in gpus]


def table3() -> None:
    section("Table 3 and Section 4.4 (RQ3): ablation, XEM1 on HumanEval")
    paper = {  # % of 164. Xcalate, bf16 MarginGate, fp32, fixed rule,
        # CPU only, 3.2
        "tinyllama-1.1b": ("100.0", "20.7", "78.7", "78.0", "100.0", "100.0"),
        "gemma-2-2b": ("100.0", "17.1", "89.6", "61.6", "100.0", "100.0"),
        "qwen2.5-coder-3b": ("100.0", "72.0", "98.8", "97.0", "100.0",
                             "100.0"),
        "phi4-mini": ("100.0", "17.7", "98.8", "93.3", "100.0", "100.0"),
    }
    rows = []
    for slug, p in paper.items():
        values = [
            str(one_string([he(g, slug, "xcalate") for g in FOUR])),
            str(one_string([he(g, slug, "margingate") for g in THREE])),
            maybe(gpu_recompute_fp32_rels(slug), lambda r: str(one_string(r))),
            maybe(fixed_rule_rels(slug), lambda r: str(one_string(r))),
            # CPU only: the number of tasks equal to Xcalate's string.
            str(one_string([f"ablation/{cpu_host(slug)}-{slug}-xcalate-"
                            "cpu-only.jsonl", he("h100", slug, "xcalate")])),
            str(one_string([f"ablation/{g}-{slug}-xcalate-tau3.2.jsonl"
                            for g in ("h100", "rtx3090")])),
        ]
        cols = ("Xcalate", "bf16 (MarginGate)", "fp32", "fixed rule",
                "CPU only", "tau=3.2")
        # CPU only and tau=3.2 left the table for the text of Section 4.4.
        rows.append([NAME[slug]] + [
            cell(f"{'Section 4.4' if c in ('CPU only', 'tau=3.2') else 'Table 3'}"
                 f" {c} {slug}", pv, of164(v))
            for c, pv, v in zip(cols, p, values)])
    table("paper/recomputed", ["Model", "Xcalate", "bf16 MarginGate", "fp32",
                               "fixed rule", "CPU only*", "tau=3.2"], rows)
    print("    * tasks whose CPU-only string equals Xcalate's")

    claim("GPU recompute in bf16 (MarginGate), range (%)", "17.1-72.0",
          of164(span([one_string([he(g, s, "margingate") for g in THREE])
                      for s in SMALL])))
    fp32 = [maybe(gpu_recompute_fp32_rels(s), one_string) for s in SMALL]
    claim("GPU recompute in fp32, range (%)", "78.7-98.8",
          None if None in fp32 else of164(span(fp32)))
    fixed = [maybe(fixed_rule_rels(s), one_string) for s in SMALL]
    claim("fixed rule, tasks with one string (range, %)", "61.6-97.0",
          None if None in fixed else of164(span(fixed)))
    shares, lower, drops, fixed_pass = [], 0, [], {}
    for slug in SMALL:
        rels = [rel for rel in fixed_rule_rels(slug) if exists(rel)]
        for rel in rels:
            c = controller(rel)
            shares.append(100 * c["changed_token_count"]
                          / c["escalation_count"])
        # pass@1 against Xcalate (one score per model).
        down = [pass1(he("h100", slug, "xcalate")) - pass1(rel)
                for rel in rels if pass1(rel) is not None]
        fixed_pass[slug] = [pass1(rel) for rel in rels
                            if pass1(rel) is not None]
        if down and min(down) > 0:
            lower += 1
            drops += down
    claim("fixed rule changes the GPU top-1 at ... of escalations (%)",
          "39-50", span(shares, 0) if shares else None)
    claim("fixed rule: models whose pass@1 is lower than Xcalate's on "
          "every GPU", "3", str(lower))
    claim("  by ... points", "2.4-3.7",
          of164(span(drops)) if drops else None)
    claim("Table 3 pass@1, Xcalate per model (%)", "9.1/42.7/84.1/76.2",
          "/".join(of164(str(pass1(he("h100", s, "xcalate"))))
                   for s in SMALL))
    claim("Table 3 pass@1, fixed rule per model (%)",
          "5.5-6.1/43.3/81.7/73.2",
          "/".join(of164(span(fixed_pass[s])) if fixed_pass.get(s) else "?"
                   for s in SMALL))
    claim("Gemma-2-2B: fixed rule minus Xcalate pass@1 (tasks)", "+1",
          "/".join(f"{v - pass1(he('h100', 'gemma-2-2b', 'xcalate')):+d}"
                   for v in sorted(set(fixed_pass.get("gemma-2-2b", [])))))
    claim("CPU only: tasks byte-identical to Xcalate (five models)",
          "820/820", f"{cpu_only_identical()}/{164 * len(CPU_ONLY)}")
    tau = [ratio(he("rtx3090", s, "xcalate"),
                 f"ablation/rtx3090-{s}-xcalate-tau3.2.jsonl") for s in SMALL]
    claim("tau = 3.2, time relative to tau = 1 on the RTX 3090", "1.4-1.8",
          span(tau, 1))


def fixed_rule_rels(slug: str) -> list[str]:
    return [f"ablation/{g}-{slug}-xcalate-fixed-rule.jsonl" for g in FOUR]


CPU_ONLY = SMALL + ("qwen2.5-coder-7b",)


def cpu_host(slug: str) -> str:
    return "rtx3080ti" if slug == "tinyllama-1.1b" else "h100"


def cpu_only_identical() -> int:
    """Tasks whose CPU-only string equals Xcalate's, over five models."""
    return sum(one_string([f"ablation/{cpu_host(s)}-{s}-xcalate-cpu-only"
                           ".jsonl", he("h100", s, "xcalate")])
               for s in CPU_ONLY)


def schedule_invariant_runs() -> int:
    """Audit runs (reference at every decision) whose 164 strings equal
    those of the run that called it only at escalations, same GPU."""
    return sum(one_string([f"audit/{g}-{s}-xcalate-audit.jsonl",
                           he(g, s, "xcalate")]) == 164
               for g in ("h100", "rtx3080ti") for s in SMALL)


def table4() -> None:
    section("Table 4 and Section 4.5 (RQ4): larger models and GSM8K")
    rows = []
    he_layout = (("qwen2.5-coder-7b", THREE,  # % of 164
                  ("68.3", "100.0", "90.9", "90.2")),
                 ("qwen2.5-coder-14b", ("h100", "rtx5090"),
                  ("74.4", "100.0", "91.5", "91.5")))
    he_gap, bi_xem, gsm_inside = [], [], []
    for slug, gpus, p in he_layout:
        bi = [he(g, slug, "batch-invariant") for g in gpus]
        xc = [he(g, slug, "xcalate") for g in gpus]
        x_scores = {pass1(r) for r in xc}
        # Section 4.5: within ... tasks of Batch-invariant on every GPU.
        he_gap.append(max(abs(x - pass1(r)) for x in x_scores for r in bi))
        bi_xem.append(one_string(bi))
        values = [of164(v) for v in (str(one_string(bi)),
                                     str(one_string(xc)),
                                     span([pass1(r) for r in bi]),
                                     span(x_scores))]
        rows.append([NAME[slug] + " (HumanEval)"] + [
            cell(f"Table 4 HumanEval {c} {slug}", pv, v) for c, pv, v in
            zip(("XEM1 BI", "XEM1 X", "pass@1 BI", "pass@1 X"), p, values)])
    gsm_layout = (
        ("tinyllama-1.1b", ("45.1", "100.0", "2.0", "2.4")),
        ("gemma-2-2b", ("68.9", "100.0", "65.4", "65.6")),
        ("qwen2.5-coder-3b", ("62.8", "100.0", "74.0", "73.5")),
        ("phi4-mini", ("24.4", "100.0", "89.5", "91.7")),
        ("qwen2.5-coder-7b", ("65.9", "100.0", "86.6-87.8", "87.2")),
        ("qwen2.5-coder-14b", ("67.1", "100.0", "94.5-95.1", "94.5")))
    for slug, p in gsm_layout:
        gpus = GSM8K_GPUS.get(slug, ("h100", "rtx3080ti"))
        bi = [f"gsm8k/{g}-{slug}-batch-invariant.jsonl" for g in gpus]
        xc = [f"gsm8k/{g}-{slug}-xcalate.jsonl" for g in gpus]
        if slug in SMALL:  # accuracy on all 1,319, paired GPU
            acc = [pct(sum(map(correct, gsm8k_full(slug, m).values())), 1319)
                   for m in ("batch-invariant", "xcalate")]
        else:  # first 164, every GPU compared
            acc = [span([float(pct(sum(map(correct, tasks(r).values())),
                                   164)) for r in rels], 1)
                   for rels in (bi, xc)]
        values = [of164(str(one_string(bi))),
                  of164(str(one_string(xc)))] + acc
        bi_xem.append(one_string(bi))
        if slug not in SMALL:  # Xcalate inside the Batch-invariant range
            lo, hi = (float(v) for v in (acc[0].split("-") * 2)[:2])
            gsm_inside.append(lo <= float(acc[1]) <= hi)
        rows.append([NAME[slug] + " (GSM8K)"] + [
            cell(f"Table 4 GSM8K {c} {slug}", pv, v) for c, pv, v in
            zip(("XEM1 BI", "XEM1 X", "acc BI", "acc X"), p, values)])
    table("paper/recomputed, % (XEM1 of 164; HumanEval pass@1 of 164; "
          "GSM8K accuracy, all 1,319 "
          "for the small models, first 164 for 7B and 14B)",
          ["Model", "XEM1 Batch-inv.", "XEM1 Xcalate", "Quality Batch-inv.",
           "Quality Xcalate"], rows)

    claim("Section 4.5: Batch-invariant XEM1 range in Table 4 (%)",
          "24.4-74.4", of164(span(bi_xem)))
    claim("Section 4.5: 7B / 14B HumanEval pass@1, |Xcalate - Batch-inv.| "
          "(tasks)", "1/0", "/".join(map(str, he_gap)))
    claim("Section 4.5: 7B and 14B GSM8K accuracy inside the Batch-inv. "
          "range", "2 of 2", f"{sum(gsm_inside)} of {len(gsm_inside)}")
    claim("LLM-42, one string on 7B (H100, RTX 3090, RTX 5090) (%)", "62.8",
          pct(one_string([f"llm-42/{g}-qwen2.5-coder-7b-llm-42.jsonl"
                          for g in THREE]), 164))
    claim("LLM-42, one string on 14B (H100, RTX 5090) (%)", "68.3",
          pct(one_string([f"llm-42/{g}-qwen2.5-coder-14b-llm-42.jsonl"
                          for g in ("h100", "rtx5090")]), 164))
    pair = ("h100", "rtx5090")
    claim("MarginGate on 7B (H100, RTX 5090) (%)", "77.4",
          pct(one_string([he(g, "qwen2.5-coder-7b", "margingate")
                          for g in pair]), 164))
    claim("  Batch-invariant on the same pair (every task)", "164",
          str(one_string([he(g, "qwen2.5-coder-7b", "batch-invariant")
                          for g in pair])))
    k3 = [one_string([f"k3/{g}-{s}-xcalate-gsm8k.jsonl"
                      for g in ("h100", "rtx3080ti")], attempts=True)
          for s in SMALL]
    claim("GSM8K, three generations per problem on two GPUs: one string",
          "164", span(k3))
    diffs, excludes = [], []
    for slug in SMALL:
        d, low, high, *_ = gsm8k_paired(slug)
        diffs.append(d)
        if low > 0 or high < 0:
            excludes.append(slug)
    claim("GSM8K accuracy change vs Batch-invariant (points)",
          "-0.5 to +2.1", f"{min(diffs):+.1f} to {max(diffs):+.1f}"
          .replace("+-", "-").lstrip("+"))
    claim("  only this model's 95% CI excludes zero", "phi4-mini",
          ",".join(excludes))
    _, low, high, *_ = gsm8k_paired("phi4-mini")
    claim("  Phi-4 Mini 95% CI", "[+1.0,+3.3]", f"[{low:+.1f},{high:+.1f}]")
    forks = gsm8k_forks()
    claim("GSM8K problems whose correctness differs (H100, RTX 3080 Ti)",
          "46", str(sum(v[0] for v in forks.values())))
    claim("  ... all first forked at an exact tie", "46",
          str(sum(v[1] for v in forks.values())))
    peak = records(he("h100", "qwen2.5-coder-14b", "xcalate"))[2][
        "peak_rss_bytes"] / 1e9
    claim("14B peak process memory of Xcalate, H100 (GB)", "65.7", f(peak, 1))
    q14 = refcheck_summary()["qwen2.5-coder-14b"]
    claim("14B reference resident memory, fp32 -> bf16-stored (GiB)",
          "55.7 -> 29.1", f"{f(q14['fp32_gb'], 1)} -> {f(q14['bf16_gb'], 1)}")
    claim("  positions with bitwise-identical logits (three models)",
          "19,762", n(sum(refcheck_summary()[s]["bf16_bitwise"]
                          for s in REFCHECK)))


GSM8K_GPUS = {"qwen2.5-coder-7b": ("h100", "rtx3090"),
              "qwen2.5-coder-14b": ("h100", "rtx5090")}


def gsm8k_paired(slug: str):
    """Paired difference in accuracy points with a Wald 95% CI.

    Appendix C.1 "Benchmarks and scoring" (Statistics)."""
    bi = gsm8k_full(slug, "batch-invariant")
    xc = gsm8k_full(slug, "xcalate")
    lost = sum(correct(bi[t]) and not correct(xc[t]) for t in bi)
    gained = sum(correct(xc[t]) and not correct(bi[t]) for t in bi)
    total = len(bi)
    d = (gained - lost) / total
    se = math.sqrt(((gained + lost) / total - d * d) / total)
    return 100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), \
        lost, gained, sum(map(correct, bi.values())), \
        sum(map(correct, xc.values()))


def gsm8k_forks() -> dict[str, tuple[int, int]]:
    """{gpu: (problems whose correctness differs from Batch-invariant on the
    same GPU, of them whose first changed token is an exact tie)} over the
    four small models, from the reruns with per-escalation records."""
    out = {}
    for gpu in ("h100", "rtx3080ti"):
        total = ties = 0
        for slug in SMALL:
            bi = tasks(f"gsm8k/{gpu}-{slug}-batch-invariant.jsonl")
            xc = tasks(f"gsm8k/{gpu}-{slug}-xcalate.jsonl")
            rerun = tasks(f"gsm8k/{gpu}-{slug}-xcalate-tie-rerun.jsonl")
            decisions: dict[str, list] = {}
            for row in stream(f"gsm8k/{gpu}-{slug}-xcalate-tie-rerun-"
                              "decisions.jsonl.gz"):
                decisions.setdefault(row["task_id"], []).append(row)
            for task_id in xc:
                if correct(xc[task_id]) == correct(bi[task_id]):
                    continue
                # the rerun reproduces the Xcalate string it explains
                assert rerun[task_id]["sha256"] == xc[task_id]["sha256"]
                first = first_change(decisions[task_id])
                total += 1
                ties += first is not None and first["gpu_top2_gap"] == 0
        out[gpu] = (total, ties)
    return out


def eight_model_counts() -> dict[str, tuple[int, int, int]]:
    out = {}
    for slug in SMALL + ("stablelm-2-1.6b", "falcon3-1b", "olmo-2-1b",
                         "smollm2-1.7b"):
        runs = {g: [f"eight_models/{g}-{slug}-batch-invariant-s{i:02d}"
                    ".jsonl.gz" for i in range(10)]
                for g in ("h100", "rtx3080ti")}
        out[slug] = (one_string(runs["h100"]), one_string(runs["rtx3080ti"]),
                     one_string(runs["h100"] + runs["rtx3080ti"]))
    return out


REPLAY_CPUS = ("e5-2690v4", "silver-4510", "ryzen-9950x", "m1-ultra")


@lru_cache(maxsize=None)
def replay_agreement() -> dict[str, int]:
    """Positions where the four CPUs return the same argmax, per model."""
    out = {}
    for slug in SMALL:
        runs = [tasks(f"reference/{c}-{slug}-replay.jsonl.gz")
                for c in REPLAY_CPUS]
        same = 0
        for task_id, row in runs[0].items():
            assert all(r[task_id]["output_token_ids"] == row[
                "output_token_ids"] for r in runs)
            columns = zip(*(r[task_id]["argmax"] for r in runs))
            same += sum(len(set(col)) == 1 for col in columns)
            assert all(len(r[task_id]["argmax"]) == len(row["argmax"])
                       for r in runs)
        out[slug] = same
        out["_positions"] = out.get("_positions", 0) + sum(
            len(r["argmax"]) for r in runs[0].values())
    return out


REFCHECK = ("tinyllama-1.1b", "phi4-mini", "qwen2.5-coder-14b")


@lru_cache(maxsize=None)
def refcheck_summary() -> dict[str, dict]:
    """Thread counts, SDPA and bf16-stored weights against the fp32,
    eight-thread, eager reference (H100 host CPU)."""
    out = {}
    for slug in REFCHECK:
        def load(variant):
            path = RES / f"reference/silver-4510-{slug}-refcheck-{variant}" \
                         ".json.gz"
            if not path.exists():
                return None
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return json.load(handle)
        base = load("fp32-t8")
        s = {"positions": sum(t["positions"] for t in base["tasks"]),
             "tasks": len(base["tasks"]), "argmax_same": True,
             "bitwise": {}}
        for variant in ("fp32-t16", "fp32-t24", "sdpa-t8", "bf16w-t8"):
            run = load(variant)
            if run is None:
                continue
            argmax = rows = 0
            for a, b in zip(base["tasks"], run["tasks"]):
                assert a["task_id"] == b["task_id"]
                argmax += sum(x == y for x, y in zip(a["argmax"], b["argmax"]))
                rows += sum(x == y for x, y in zip(a["row_sha256"],
                                                    b["row_sha256"]))
            s["argmax_same"] &= argmax == s["positions"]
            s["bitwise"][variant] = rows
        bf16 = load("bf16w-t8")
        s["bf16_bitwise"] = s["bitwise"]["bf16w-t8"]
        s["fp32_gb"] = base["resident_gb_after_load"]
        s["bf16_gb"] = bf16["resident_gb_after_load"]
        s["bf16_cpu"] = bf16["seconds"] / base["seconds"]
        out[slug] = s
    return out


def cpu_only_slowdown() -> list[float]:
    """CPU-only decoding time over Batch-invariant on the same host."""
    return [only / seconds(he(cpu_host(s), s, "batch-invariant"))
            for s, _, only, _ in cpu_only_rows()]


def cpu_only_rows() -> list[tuple[str, str, float, float]]:
    """(model, host CPU, CPU-only seconds, Xcalate seconds) on one host.

    TinyLlama ran on the RTX 3080 Ti host; its Xcalate time there is the
    mean of the three generations of the cache-A k = 3 run.
    """
    out = []
    for slug in CPU_ONLY:
        rel = f"ablation/{cpu_host(slug)}-{slug}-xcalate-cpu-only.jsonl"
        cpu = records(rel)[0]["host_cpu"]
        if slug == "tinyllama-1.1b":
            xc = seconds("k3/rtx3080ti-tinyllama-1.1b-xcalate-cacheA.jsonl") / 3
        else:
            xc = seconds(he("h100", slug, "xcalate"))
        out.append((slug, cpu, seconds(rel), xc))
    return out


# --- appendix ---------------------------------------------------------

def appendix_eight() -> None:
    section("Appendix: eight models under Batch-invariant (Table 'eight')")
    paper = {"tinyllama-1.1b": "28.0", "gemma-2-2b": "31.7",  # % of 164
             "qwen2.5-coder-3b": "80.5", "phi4-mini": "20.7",
             "stablelm-2-1.6b": "82.9", "falcon3-1b": "32.9",
             "olmo-2-1b": "42.1", "smollm2-1.7b": "36.6"}
    counts = eight_model_counts()
    rows = [[NAME[s], cell(f"eight H100 {s}", "100.0", pct(counts[s][0], 164)),
             cell(f"eight RTX {s}", "100.0", pct(counts[s][1], 164)),
             cell(f"eight all {s}", p, pct(counts[s][2], 164))]
            for s, p in paper.items()]
    total = [sum(v[i] for v in counts.values()) for i in range(3)]
    rows.append(["All (1,312 pairs)",
                 cell("eight H100 all", "100.0", pct(total[0], 1312)),
                 cell("eight RTX all", "100.0", pct(total[1], 1312)),
                 cell("eight all", "44.4", pct(total[2], 1312))])
    claim("  pairs with one string over all 20 (Section 2.2)", "583",
          str(total[2]))
    table("paper/recomputed, %", ["Model", "H100 (10)", "RTX 3080 Ti (10)",
                               "One string over all 20"], rows)


def appendix_cost() -> None:
    section("Appendix: escalation rate and cost (Table 'cost')")
    paper = {
        ("humaneval", "tinyllama-1.1b"): ["3.35 (11.41%)", "2.22 (11.43%)",
                                          "2.10 (11.43%)", "3.55 (11.43%)"],
        ("humaneval", "gemma-2-2b"): ["4.10 (11.95%)", "2.58 (11.94%)",
                                      "2.57 (11.94%)", "4.78 (11.96%)"],
        ("humaneval", "qwen2.5-coder-3b"): ["2.57 (3.47%)", "1.86 (3.48%)",
                                            "1.63 (3.48%)", "2.31 (3.47%)"],
        ("humaneval", "phi4-mini"): ["3.61 (9.63%)", "2.54 (9.63%)",
                                     "2.53 (9.65%)", "5.09 (9.63%)"],
        ("humaneval", "qwen2.5-coder-7b"): ["3.99 (5.93%)", "--",
                                            "2.58 (5.91%)", "4.61 (5.93%)"],
        ("humaneval", "qwen2.5-coder-14b"): ["3.68 (4.57%)", "--", "--",
                                             "3.84 (4.56%)"],
        ("gsm8k", "tinyllama-1.1b"): ["3.95 (13.93%)", "2.79 (13.98%)", "",
                                      ""],
        ("gsm8k", "gemma-2-2b"): ["3.68 (9.25%)", "2.31 (9.22%)", "", ""],
        ("gsm8k", "qwen2.5-coder-3b"): ["3.16 (8.37%)", "2.17 (8.38%)", "",
                                        ""],
        ("gsm8k", "phi4-mini"): ["4.22 (13.14%)", "2.86 (13.19%)", "", ""],
        ("gsm8k", "qwen2.5-coder-7b"): ["4.34 (8.32%)", "", "2.79 (8.30%)",
                                        ""],
        ("gsm8k", "qwen2.5-coder-14b"): ["4.83 (8.40%)", "", "",
                                         "5.35 (8.45%)"],
    }
    computed = {}
    for bench, slug, gpu, bi, xc in cost_runs():
        computed[(bench, slug, gpu)] = (
            f"{f(ratio(bi, xc), 2)} "
            f"({f(100 * controller(xc)['escalation_rate'], 2)}%)")
    rows = []
    for (bench, slug), cells in paper.items():
        row = [f"{NAME[slug]} ({bench})"]
        for gpu, p in zip(FOUR, cells):
            value = computed.get((bench, slug, gpu))
            row.append(cell(f"cost {bench} {slug} {gpu}", p, value)
                       if p not in ("", "--") else p)
        rows.append(row)
    table("ratio (escalation rate), paper/recomputed",
          ["Model", "H100", "RTX 3080 Ti", "RTX 3090", "RTX 5090"], rows)
    ratios = [ratio(bi, xc) for *_, bi, xc in cost_runs()]
    claim("runs; mean ratio; range", "33; 3.3; 1.63-5.35",
          f"{len(ratios)}; {f(sum(ratios) / len(ratios), 1)}; "
          f"{span(ratios, 2)}")
    by_model: dict[tuple, list] = {}
    for bench, slug, gpu, bi, xc in cost_runs():
        by_model.setdefault((bench, slug), []).append(
            100 * controller(xc)["escalation_rate"])
    spread, worst = max((max(v) - min(v), k) for k, v in by_model.items())
    claim(f"escalation rate of a model across GPUs (largest: {NAME[worst[1]]}"
          f" {worst[0]}, {spread:.4f}) less than", "0.06",
          "0.06" if spread < 0.06 else f(spread, 4))
    phi_bi = he("h100", "phi4-mini", "batch-invariant")
    claim("Phi-4 Mini H100: Batch-invariant run (s)", "794",
          n(round(seconds(phi_bi))))
    claim("Qwen2.5-Coder 3B / 7B / 14B escalation on HumanEval, H100 (%)",
          "3.5/5.9/4.6", "/".join(
              f(100 * controller(he("h100", s, "xcalate"))["escalation_rate"],
                1) for s in ("qwen2.5-coder-3b", "qwen2.5-coder-7b",
                             "qwen2.5-coder-14b")))
    claim("TinyLlama-1.1B and Gemma-2-2B escalate (%)", "11-12",
          span([r for s in ("tinyllama-1.1b", "gemma-2-2b")
                for r in by_model[("humaneval", s)]], 0))

    section("Appendix: CPU-only decoding versus Xcalate (Table 'cpuonly')")
    paper_cpu = {"tinyllama-1.1b": ("Intel Core i5-14600K", "1,690",
                                    "14,845", "3,732", "3.98"),
                 "gemma-2-2b": ("Intel Xeon Silver 4510", "909", "14,075",
                                "3,724", "3.78"),
                 "qwen2.5-coder-3b": ("Intel Xeon Silver 4510", "524",
                                      "7,812", "1,346", "5.80"),
                 "phi4-mini": ("Intel Xeon Silver 4510", "794", "10,668",
                               "2,866", "3.72"),
                 "qwen2.5-coder-7b": ("Intel Xeon Silver 4510", "891",
                                      "14,777", "3,557", "4.15")}
    rows = []
    for slug, cpu, only, xc in cpu_only_rows():
        p = paper_cpu[slug]
        bi = seconds(he(cpu_host(slug), slug, "batch-invariant"))
        rows.append([NAME[slug], cell(f"cpuonly host {slug}", p[0], cpu),
                     cell(f"cpuonly batch-invariant {slug}", p[1],
                          n(round(bi))),
                     cell(f"cpuonly seconds {slug}", p[2], n(round(only))),
                     cell(f"cpuonly xcalate {slug}", p[3], n(round(xc))),
                     cell(f"cpuonly ratio {slug}", p[4], f(only / xc, 2))])
    table("paper/recomputed", ["Model", "Host CPU", "Batch-inv. (s)",
                               "CPU only (s)", "Xcalate (s)", "Ratio"], rows)
    speed = [only / xc for _, _, only, xc in cpu_only_rows()]
    claim("byte-identical tasks; mean speed-up", "820; 4.3",
          f"{cpu_only_identical()}; {f(sum(speed) / len(speed), 1)}")
    slow = cpu_only_slowdown()
    claim("CPU-only / Batch-invariant time, mean; range", "13.8; 8.8-16.6",
          f"{f(sum(slow) / len(slow), 1)}; {span(slow, 1)}")


def appendix_tau() -> None:
    section("Appendix: the threshold (sweep, tau = 3.2 derivation, Table "
            "'tau')")
    sweep = {t: f"ablation/h100-phi4-mini-xcalate-tau{t}-sweep.jsonl"
             for t in ("0.25", "0.5", "1.0", "2.0")}
    base = "ablation/h100-phi4-mini-batch-invariant-sweep.jsonl"
    same = [one_string([sweep["1.0"], rel]) for rel in sweep.values()]
    claim("sweep: tasks (of 40) with tau = 1 output, every tau", "40",
          span(same))
    claim("  escalation rates (%)", "3.16-18.30",
          span([100 * controller(r)["escalation_rate"]
                for r in sweep.values()], 2))
    claim("  time relative to Batch-invariant", "2.74-5.21",
          span([ratio(base, r) for r in sweep.values()], 2))
    rows = list(stream("reference/rtx3080ti-phi4-mini-xcalate-probe40-"
                       "decisions.jsonl"))
    dev = sorted(r["max_abs_deviation"] for r in rows)
    q = lambda p: dev[min(len(dev) - 1, int(p * (len(dev) - 1)))]  # noqa
    claim("escalated Phi-4 decisions on 40 tasks (RTX 3080 Ti)", "1,524",
          n(len(rows)))
    claim("  max |Delta| (median, 99th percentile)", "1.585 (0.300, 0.577)",
          f"{f(dev[-1], 3)} ({f(q(0.5), 3)}, {f(q(0.99), 3)})")
    claim("  2 x max rounded up", "3.2", f(math.ceil(20 * dev[-1]) / 10, 1))

    paper = {"tinyllama-1.1b": ("27.65% / 27.66%", "1.64"),
             "gemma-2-2b": ("29.55% / 29.56%", "1.77"),
             "qwen2.5-coder-3b": ("9.63% / 9.62%", "1.35"),
             "phi4-mini": ("21.92% / 21.89%", "1.63")}
    rows, unchanged = [], 0
    for slug, p in paper.items():
        t32 = {g: f"ablation/{g}-{slug}-xcalate-tau3.2.jsonl"
               for g in ("h100", "rtx3090")}
        t1 = {g: he(g, slug, "xcalate") for g in ("h100", "rtx3090")}
        esc = " / ".join(f"{f(100 * controller(t32[g])['escalation_rate'], 2)}"
                         "%" for g in t32)
        unchanged += sum(one_string([t1[g], t32[g]]) == 164 for g in t32)
        rows.append([NAME[slug], cell(f"tau esc {slug}", p[0], esc),
                     cell(f"tau ratio rtx3090 {slug}", p[1],
                          f(ratio(t1["rtx3090"], t32["rtx3090"]), 2))])
    table("tau = 3.2 relative to tau = 1, paper/recomputed",
          ["Model", "Escalation (H100 / RTX 3090)", "RTX 3090 ratio"], rows)
    claim("runs with the tau = 1 strings on all 164 tasks", "8",
          str(unchanged))


def appendix_audit() -> None:
    section("Appendix: audit of kept decisions (Tables 'audit' and 'six')")
    pairs = [(g, s) for g in ("h100", "rtx3080ti") for s in SMALL]
    decisions = sum(audit(g, s)["decisions"] for g, s in pairs)
    unique = all(audit(g, s)["unique"] for g, s in pairs) and all(
        controller(f"audit/{g}-{s}-xcalate-audit.jsonl")["reference"][
            "maximum_reference_support_size"] == 1 for g, s in pairs)
    claim("audited decisions", "563,648", n(decisions))
    claim("  reference argmax unique at all of them", "yes",
          "yes" if unique else "no")
    claim("kept decisions above margin 3.2, condition holding at all",
          "426,780", n(sum(audit(g, s)["above32"] for g, s in pairs))
          if all(audit(g, s)["above32"] == audit(g, s)["above32_ok"]
                 for g, s in pairs) else "condition fails")
    claim("changed-token rule reproduces the controller counts (9 runs)",
          "yes", "yes" if all(audit(g, s)["changes_match"] for g, s in
                              pairs + [("rtx5090", "phi4-mini")]) else "no")
    paper = {"tinyllama-1.1b": ("78,979 / 78,963", "99.51% / 99.53%"),
             "gemma-2-2b": ("77,655 / 77,678", "97.96% / 97.89%"),
             "qwen2.5-coder-3b": ("40,692 / 40,686", "99.78% / 99.77%"),
             "phi4-mini": ("56,309 / 56,312", "92.07% / 91.75%")}
    rows = []
    for slug, p in paper.items():
        a, b = audit("h100", slug), audit("rtx3080ti", slug)
        rows.append([NAME[slug],
                     cell(f"audit kept {slug}", p[0],
                          f"{n(a['kept'])} / {n(b['kept'])}"),
                     cell(f"audit slack {slug}", p[1],
                          f"{pct(a['slack90'], a['kept'], 2)}% / "
                          f"{pct(b['slack90'], b['kept'], 2)}%")])
    kept = sum(audit(g, s)["kept"] for g, s in pairs)
    slack = sum(audit(g, s)["slack90"] for g, s in pairs)
    rows.append(["All", cell("audit kept all", "507,274", n(kept)),
                 cell("audit slack all", "97.38%", f"{pct(slack, kept, 2)}%")])
    table("paper/recomputed", ["Model", "Kept (H100 / RTX 3080 Ti)",
                               "Slack > 0.9 margin"], rows)
    paper_six = [
        ("h100", "HumanEval/85", "262", "1.25", "-0.229", "0.884"),
        ("h100", "HumanEval/122", "423", "1.75", "-0.383", "1.366"),
        ("h100", "HumanEval/139", "268", "1.50", "-0.677", "1.112"),
        ("rtx3080ti", "HumanEval/27", "214", "1.50", "-0.641", "1.279"),
        ("rtx3080ti", "HumanEval/139", "268", "1.25", "-0.677", "1.112"),
        ("rtx3080ti", "HumanEval/160", "454", "1.50", "-0.694", "1.361")]
    found = {(g, v[0]): v for g, s in pairs for v in audit(g, s)[
        "violations"]}
    rows = []
    for gpu, task, *p in paper_six:
        v = found.pop((gpu, task), None)
        values = [None] * 4 if v is None else [
            str(v[1]), f(v[2], 2), f(v[3], 3), f(v[4], 3)]
        rows.append([GPU_NAME[gpu], task] + [
            cell(f"six {gpu} {task} {c}", pv, val) for c, pv, val in
            zip(("position", "margin", "slack", "max dev"), p, values)])
    for (gpu, task), v in found.items():
        rows.append([GPU_NAME[gpu], task + " (not in the paper) !"])
        MISMATCH.append(f"six: extra violation {gpu} {task}")
    table("kept decisions that violate the condition, paper/recomputed",
          ["GPU", "Task", "Position", "Margin", "Slack", "max|Delta|"], rows)


def appendix_reference() -> None:
    section("Appendix: reference diagnostics")
    paper = {"tinyllama-1.1b": "88,882", "gemma-2-2b": "87,879",
             "phi4-mini": "61,999", "qwen2.5-coder-3b": "41,827"}
    agree = replay_agreement()
    claim("four CPUs, positions with the same argmax", "280,587",
          n(sum(agree[s] for s in SMALL)))
    claim("  of all replayed positions", "280,587",
          n(agree["_positions"]))
    for slug, p in paper.items():
        claim(f"  {NAME[slug]}", p, n(agree[slug]))
    ref = refcheck_summary()
    paper = {"tinyllama-1.1b": ("9,313", "20"), "phi4-mini": ("7,918", "20"),
             "qwen2.5-coder-14b": ("2,531", "10")}
    for slug, (positions, task_count) in paper.items():
        s = ref[slug]
        claim(f"threads 8/16/24 and SDPA: {NAME[slug]} positions (tasks)",
              f"{positions} ({task_count})",
              f"{n(s['positions'])} ({s['tasks']})")
        claim("  argmax unchanged in every variant", "yes",
              "yes" if s["argmax_same"] else "no")
        changed_all = all(rows < s["positions"] for variant, rows in
                          s["bitwise"].items() if variant != "bf16w-t8")
        claim("  logits changed bitwise in every thread and SDPA variant",
              "yes", "yes" if changed_all else "no")
        claim("  rows bitwise equal at 24 threads", "0",
              str(s["bitwise"]["fp32-t24"]))
    claim("schedule invariance: audit runs equal to escalation-only runs",
          "8 runs x 164", f"{schedule_invariant_runs()} runs x 164")
    gb = [("tinyllama-1.1b", "4.7 -> 3.0", "1.06"),
          ("phi4-mini", "14.9 -> 7.8", "1.34"),
          ("qwen2.5-coder-14b", "55.7 -> 29.1", "1.53")]
    claim("bf16-stored weights: bitwise-identical logits (positions)",
          "19,762", n(sum(ref[s]["bf16_bitwise"] for s in REFCHECK)))
    for slug, memory, cpu in gb:
        claim(f"  {NAME[slug]} resident GB; CPU time", f"{memory}; {cpu}",
              f"{f(ref[slug]['fp32_gb'], 1)} -> {f(ref[slug]['bf16_gb'], 1)};"
              f" {f(ref[slug]['bf16_cpu'], 2)}")
    peaks = [records(he(g, "qwen2.5-coder-14b", "xcalate"))[2][
        "peak_rss_bytes"] / 1e9 for g in ("h100", "rtx5090")]
    claim("14B peak memory of Xcalate (GB): H100; RTX 5090", "65.7; 65.5",
          "; ".join(f(v, 1) for v in peaks))


def appendix_ablation() -> None:
    section("Appendix: fixed rule and GPU recompute by pair (Table "
            "'ablpairs')")
    dash = ("--",) * 4
    paper = {  # (fp32 GPU recompute, fixed rule), models as in SMALL
        # % of 164
        ("h100", "rtx3080ti"): (dash, ("86.6", "76.8", "97.0", "97.0")),
        ("h100", "rtx3090"): (("80.5", "90.9", "98.8", "--"),
                              ("86.6", "76.8", "97.0", "95.1")),
        ("h100", "rtx5090"): (("94.5", "97.6", "100.0", "98.8"),
                              ("84.1", "70.1", "100.0", "96.3")),
        ("rtx3080ti", "rtx3090"): (dash, ("100.0", "100.0", "100.0",
                                          "97.0")),
        ("rtx3080ti", "rtx5090"): (dash, ("82.9", "70.1", "97.0", "97.0")),
        ("rtx3090", "rtx5090"): (("81.7", "90.9", "98.8", "--"),
                                 ("82.9", "70.1", "97.0", "96.3")),
    }
    rows = []
    for (a, b), (p32, pfix) in paper.items():
        row = [f"{GPU_NAME[a]} - {GPU_NAME[b]}"]
        for slug, pv in zip(SMALL, p32):
            rels = [r for r in gpu_recompute_fp32_rels(slug)
                    if r.split("/")[1].split("-")[0] in (a, b)]
            value = str(one_string(rels)) if len(rels) == 2 else "--"
            row.append(cell(f"fp32 {a}-{b} {slug}", pv, of164(value)))
        for slug, pv in zip(SMALL, pfix):
            rels = [f"ablation/{g}-{slug}-xcalate-fixed-rule.jsonl"
                    for g in (a, b)]
            row.append(cell(f"fixed {a}-{b} {slug}", pv,
                            of164(str(one_string(rels)))))
        rows.append(row)
    table("paper/recomputed, %: fp32 GPU recompute | fixed rule",
          ["Pair"] + [f"fp32 {NAME[s][:6]}" for s in SMALL]
          + [f"fixed {NAME[s][:6]}" for s in SMALL], rows)
    for slug, pv in zip(SMALL, ("49.8-50.0", "47.7-48.2", "45.1-45.2",
                                "38.6-39.0")):
        shares = [100 * controller(r)["changed_token_count"]
                  / controller(r)["escalation_count"]
                  for r in fixed_rule_rels(slug)]
        claim(f"fixed rule changes the GPU top-1, {NAME[slug]} (%)", pv,
              span(shares, 1))
    own = [100 * controller(he("h100", s, "xcalate"))["changed_token_count"]
           / controller(he("h100", s, "xcalate"))["escalation_count"]
           for s in SMALL]
    claim("Xcalate changes the GPU top-1 on the H100 (%)", "3.2-8.6",
          span(own, 1))
    for slug, pv in zip(SMALL, ("5.5-6.1", "43.3", "81.7", "73.2")):
        claim(f"fixed rule pass@1 over the four GPUs, {NAME[slug]} (%)", pv,
              of164(span([pass1(r) for r in fixed_rule_rels(slug)])))
    claim("  against Xcalate (%)", "9.1, 42.7, 84.1, 76.2",
          ", ".join(pct(pass1(he("h100", s, "xcalate")), 164) for s in SMALL))


def appendix_k3() -> None:
    section("Appendix: repetition and compile caches (Table 'k3')")
    paper = {  # % of 164
        "tinyllama-1.1b": ("61.0/61.0; 100.0/100.0", "22.0", "100.0"),
        "gemma-2-2b": ("93.9/93.9; 100.0/100.0", "28.7", "100.0"),
        "qwen2.5-coder-3b": ("100.0/100.0; 100.0/100.0", "80.5", "100.0"),
        "phi4-mini": ("100.0/100.0; 100.0/100.0", "8.5", "100.0")}
    rows = []
    for slug, p in paper.items():
        envs = {(g, c): f"k3/{g}-{slug}-{{}}-cache{c}.jsonl"
                for g in ("h100", "rtx3080ti") for c in "AB"}
        em = {k: sum(t["exact_match_all_attempts"] for t in tasks(
            v.format("batch-invariant")).values()) for k, v in envs.items()}
        em = {k: pct(v, 164) for k, v in em.items()}
        em_s = (f"{em[('h100', 'A')]}/{em[('h100', 'B')]}; "
                f"{em[('rtx3080ti', 'A')]}/{em[('rtx3080ti', 'B')]}")
        xem = [one_string([v.format(m) for v in envs.values()],
                          attempts=True) for m in ("batch-invariant",
                                                   "xcalate")]
        rows.append([NAME[slug], cell(f"k3 EM3 {slug}", p[0], em_s),
                     cell(f"k3 XEM3 BI {slug}", p[1], pct(xem[0], 164)),
                     cell(f"k3 XEM3 X {slug}", p[2], pct(xem[1], 164))])
    table("paper/recomputed, %", ["Model",
                                  "EM3 BI (H100 A/B; RTX 3080 Ti A/B)",
                               "XEM3 BI", "XEM3 Xcalate"], rows)
    tiny = [t["attempt_sha256"] for c in "AB" for t in tasks(
        f"k3/h100-tinyllama-1.1b-batch-invariant-cache{c}.jsonl").values()
        if not t["exact_match_all_attempts"]]
    claim("TinyLlama H100: non-EM3 tasks where only generation 1 differs",
          "all", "all" if all(a[0] != a[1] and a[1] == a[2] for a in tiny)
          else f"{sum(a[0] != a[1] and a[1] == a[2] for a in tiny)} of "
               f"{len(tiny)}")
    claim("RTX 3080 Ti Phi-4 Mini Batch-inv.: caches A and B agree on (%)",
          "16.5", pct(one_string([f"k3/rtx3080ti-phi4-mini-batch-invariant-"
                                  f"cache{c}.jsonl" for c in "AB"],
                                 attempts=True), 164))
    k3 = []
    for slug in SMALL:
        runs = [f"k3/{g}-{slug}-xcalate-gsm8k.jsonl"
                for g in ("h100", "rtx3080ti")]
        single = [f"gsm8k/{g}-{slug}-xcalate.jsonl"
                  for g in ("h100", "rtx3080ti")]
        k3.append(one_string(runs, attempts=True)
                  if one_string(runs + single) == 164 else -1)
    claim("GSM8K: one string over six, equal to single-generation strings",
          "164", span(k3))


def appendix_quality() -> None:
    section("Appendix: quality")
    for gpu, p in (("h100", "1,251 of 1,323"), ("rtx3080ti", "1,220 of 1,291")):
        ties = sum(audit(gpu, s)["tie_changes"] for s in SMALL)
        changes = sum(audit(gpu, s)["changed"] for s in SMALL)
        claim(f"changed tokens at exact ties, {GPU_NAME[gpu]}", p,
              f"{n(ties)} of {n(changes)}")
    hi, lo, third, total = tie_direction()
    claim("Phi-4 Mini 40 tasks: larger / smaller / third token, of ties",
          "120/119/5 of 244", f"{hi}/{lo}/{third} of {total}")
    spread = max(max(rates) - min(rates) for rates in (
        [100 * controller(he(g, s, "xcalate"))["escalation_rate"]
         for g in FOUR] for s in SMALL))
    claim(f"escalation share across the four GPUs, largest spread "
          f"{spread:.4f}: within", "0.03", within(spread, 0.03))

    paper = {("h100", ""): "0.29", ("rtx3080ti", "A"): "0.69",
             ("rtx3080ti", "B"): "0.73", ("rtx3090", ""): "1.00",
             ("rtx5090", ""): "0.55"}
    occurrences = []
    rows = []
    for (gpu, cache), pv in paper.items():
        lost, gained = lost_gained(gpu, cache)
        occurrences += [(gpu, cache, slug, t) for slug, t in lost]
        label = GPU_NAME[gpu] + (f" {cache}" if cache else "")
        rows.append([label, cell(f"McNemar {label}", pv,
                                 f(mcnemar(len(lost), len(gained)), 2))])
    table("pooled over the four small models, paper/recomputed",
          ["Comparison", "Exact McNemar p"], rows)

    # First divergence of each task that passed only under Batch-invariant,
    # where per-decision records exist.
    # Batch-invariant follows the GPU's own token, so its output and
    # Xcalate's part at Xcalate's first changed token (changed()).
    with_records, ties, other, undetermined = 0, 0, [], []
    for gpu, cache, slug, task_id in occurrences:
        if not exists(f"audit/{gpu}-{slug}-xcalate-audit.jsonl"):
            continue
        xc = tasks(he(gpu, slug, "xcalate"))[task_id]["text"]
        bi = tasks(bi_env(gpu, cache, slug, "batch-invariant"))[task_id][
            "text"]
        same_path = tasks(he(gpu, slug, "batch-invariant"))[task_id]["text"]
        # Cache B on the RTX 3080 Ti changed some Batch-invariant strings;
        # use the records only where that string parts from Xcalate's at
        # the same character as the cache-A string does.
        if bi != same_path and divergence(bi, xc) != divergence(same_path, xc):
            undetermined.append((gpu, cache, slug, task_id))
            continue
        with_records += 1
        first = first_change(audit(gpu, slug)["escalated"][task_id])
        if first["gpu_top2_gap"] == 0:
            ties += 1
        else:
            twin = audit("rtx3080ti" if gpu == "h100" else "h100", slug)
            at = next(r for r in twin["escalated"].get(task_id, [])
                      if r["prefix_tokens"] == first["prefix_tokens"])
            other.append((gpu, slug, task_id, first["gpu_top2_gap"],
                          at["gpu_top2_gap"]))
    claim("Batch-invariant-only passes with per-decision records "
          "(also Section 4.2)", "16", str(with_records))
    claim("  first diverged at an exact tie", "15", str(ties))
    claim("  the other: model, task, GPU gap; same decision on the other GPU",
          "gemma-2-2b HumanEval/104 0.125 (h100); tie",
          "; ".join(f"{o[1]} {o[2]} {o[3]} ({o[0]}); "
                    f"{'tie' if o[4] == 0 else o[4]}" for o in other)
          or "none")
    claim("  occurrences the records cannot place", "0",
          str(len(undetermined)))

    paper = {  # % of 164
        "tinyllama-1.1b": ("9.1", "9.1", "9.1", "9.1", "9.1", "9.1"),
        "gemma-2-2b": ("43.9", "43.3", "43.3", "43.3", "44.5", "42.7"),
        "qwen2.5-coder-3b": ("84.1", "84.1", "84.1", "84.1", "84.1", "84.1"),
        "phi4-mini": ("77.4", "76.8", "74.4", "76.2", "76.2", "76.2")}
    rows = []
    for slug, p in paper.items():
        values = [pct(pass1(bi_env(g, c, slug, "batch-invariant")), 164)
                  for g, c in BI_ENVS] + [pct(pass1(he("h100", slug,
                                                       "xcalate")), 164)]
        cols = ["H100", "3080Ti A", "3080Ti B", "3090", "5090", "Xcalate"]
        rows.append([NAME[slug]] + [cell(f"pass@1 {c} {slug}", pv, v)
                                    for c, pv, v in zip(cols, p, values)])
    table("HumanEval pass@1, % (Table 'pass'), paper/recomputed",
          ["Model", "H100", "RTX 3080 Ti A", "RTX 3080 Ti B", "RTX 3090",
           "RTX 5090", "Xcalate"], rows)

    paper = {"tinyllama-1.1b": ("26 (2.0%)", "32 (2.4%)",
                                "+0.45 [-0.30, +1.21]"),
             "gemma-2-2b": ("863 (65.4%)", "865 (65.6%)",
                            "+0.15 [-0.96, +1.26]"),
             "qwen2.5-coder-3b": ("976 (74.0%)", "970 (73.5%)",
                                  "-0.45 [-1.86, +0.95]"),
             "phi4-mini": ("1,181 (89.5%)", "1,209 (91.7%)",
                           "+2.12 [+0.98, +3.27]")}
    rows = []
    for slug, p in paper.items():
        d, low, high, _, _, nb, nx = gsm8k_paired(slug)
        values = [f"{n(nb)} ({pct(nb, 1319)}%)", f"{n(nx)} ({pct(nx, 1319)}%)",
                  f"{d:+.2f} [{low:+.2f}, {high:+.2f}]"]
        rows.append([NAME[slug]] + [cell(f"gsm {c} {slug}", pv, v) for c, pv, v
                                    in zip(("BI", "X", "diff"), p, values)])
    table("GSM8K accuracy on all 1,319 problems (Table 'gsm'), "
          "paper/recomputed",
          ["Model", "Batch-invariant", "Xcalate", "Difference [95% CI]"],
          rows)
    forks = gsm8k_forks()
    claim("correctness changes vs the same host (H100 + RTX 3080 Ti)",
          "46 (24 + 22)", f"{forks['h100'][0] + forks['rtx3080ti'][0]} "
                          f"({forks['h100'][0]} + {forks['rtx3080ti'][0]})")
    claim("  ... first forked at an exact tie", "46",
          str(forks["h100"][1] + forks["rtx3080ti"][1]))

    paper = {("humaneval", "h100"): ("27.6", "25.5", "34.1", "50.2", "42.8",
                                     "43.7"),
             ("humaneval", "rtx3090"): ("15.5", "21.8", "18.5", "32.4", "--",
                                        "--"),
             ("humaneval", "rtx5090"): ("19.1", "19.3", "29.8", "44.2", "42.7",
                                        "45.2"),
             ("gsm8k", "h100"): ("27.9", "32.7", "28.0", "35.0", "--", "--"),
             ("gsm8k", "rtx5090"): ("18.6", "32.7", "25.0", "25.9", "--",
                                    "--")}
    order = ("tinyllama-1.1b", "gemma-2-2b", "phi4-mini", "qwen2.5-coder-3b",
             "qwen2.5-coder-7b", "qwen2.5-coder-14b")
    done = set(verified_runs())
    rows = []
    for (bench, gpu), p in paper.items():
        row = [f"{bench}, {GPU_NAME[gpu]}"]
        for slug, pv in zip(order, p):
            if pv == "--":
                row.append("--")
                continue
            value = (f(100 * verify_overhead(bench, gpu, slug), 1)
                     if (bench, gpu, slug) in done else None)
            row.append(cell(f"verify {bench} {gpu} {slug}", pv, value))
        rows.append(row)
    table("verification time relative to decoding time, % (Table 'verify')",
          ["Run", "TinyLlama", "Gemma", "Phi-4", "Qwen-3B", "Qwen-7B",
           "Qwen-14B"], rows)
    over = [100 * verify_overhead(*r) for r in verified_runs()]
    claim("range (%)", "15.5-50.2", span(over, 1))
    same = 0
    for bench, gpu, slug in verified_runs():
        suffix = "" if bench == "humaneval" else "-gsm8k"
        rel = f"verified/{gpu}-{slug}-xcalate-verified{suffix}.jsonl"
        ref = (he("h100", slug, "xcalate") if bench == "humaneval"
               else f"gsm8k/h100-{slug}-xcalate.jsonl")
        same += one_string([rel, ref]) == 164
    claim("verified runs whose strings equal Xcalate's on the H100", "24",
          str(same))


def divergence(a: str, b: str) -> int:
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]),
                min(len(a), len(b)))


def figure1() -> None:
    section("Figure 1: TinyLlama-1.1B, HumanEval/157 (H100 vs RTX 3080 Ti)")
    a = {r["prefix_tokens"]: r for r in audit("h100", "tinyllama-1.1b")[
        "task157"]}
    b = {r["prefix_tokens"]: r for r in audit("rtx3080ti", "tinyllama-1.1b")[
        "task157"]}
    split = [p for p in sorted(a) if p in b
             and a[p]["gpu_argmax"] != b[p]["gpu_argmax"]]
    p = split[0]
    claim("first decision where the two GPUs rank different tokens first:"
          " gaps", "0.125/0.125",
          f"{a[p]['gpu_top2_gap']}/{b[p]['gpu_top2_gap']}")
    claim("  both escalated and wrote the same token", "yes",
          "yes" if a[p]["branch"] == b[p]["branch"] == "escalated"
          and a[p]["reference_selected"] == b[p]["reference_selected"]
          else "no")
    h = tasks(he("h100", "tinyllama-1.1b", "batch-invariant"))[
        "HumanEval/157"]["text"]
    r = tasks(he("rtx3080ti", "tinyllama-1.1b", "batch-invariant"))[
        "HumanEval/157"]["text"]
    i = divergence(h, r)
    claim("  Batch-invariant outputs part at '+' (H100) vs '*' (RTX)", "+/*",
          f"{h[i]}/{r[i]}")


def integrity() -> None:
    section("Record integrity and settings")
    # tau = 1.0 everywhere except the threshold ablations; the fixed rule
    # uses a band of 1.0 (Section 4.4).
    taus, bands = set(), set()
    for path in sorted(RES.glob("*/*.jsonl")):
        head = records(path.relative_to(RES).as_posix())[0]
        if head.get("method") not in ("xcalate", "margingate"):
            continue
        if "-tau" in path.name:
            continue
        taus.add(head["threshold"])
        if "fixed-rule" in path.name:
            bands.add(head["controller"]["fixed_rule_band"])
    claim("threshold of every Xcalate and MarginGate run (no tau ablation)",
          "1.0", ",".join(map(str, sorted(taus))))
    claim("band of the fixed rule", "1.0",
          ",".join(map(str, sorted(bands))) or None)
    count = 0
    for path in sorted(RES.rglob("*.jsonl*")):
        for row in stream(path.relative_to(RES).as_posix()):
            if row.get("record") == "task" and "text" in row:
                digest = hashlib.sha256(row["text"].encode("utf-8"))
                if digest.hexdigest() != row["sha256"]:
                    MISMATCH.append(f"sha256 of {path.name} {row['task_id']}")
                count += 1
    claim("task records whose sha256 matches their text", n(count), n(count))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-pass1", action="store_true",
                        help="rerun the official HumanEval tests (executes "
                             "model-generated code)")
    args = parser.parse_args(argv)
    load_pass_lists(args.with_pass1)
    print("pass@1 from " + ("the official tests, run now" if args.with_pass1
                            else "results/pass1.json (use --with-pass1 to "
                                 "rerun the tests)"))

    table2()  # Table 1 reuses its cross-GPU cells
    table1_and_section2()
    rq1_text()
    rq2()
    table3()
    table4()
    figure1()
    appendix_eight()
    appendix_cost()
    appendix_tau()
    appendix_audit()
    appendix_reference()
    appendix_ablation()
    appendix_k3()
    appendix_quality()
    integrity()

    section("Summary")
    print(f"  {len(CHECKED)} values reproduced, {len(MISMATCH)} differ, "
          f"{len(PENDING)} pending")
    for item in PENDING:
        print(f"  pending: {item}")
    for item in MISMATCH:
        print(f"  DIFFERS: {item}")
    return 1 if MISMATCH else 0


if __name__ == "__main__":
    raise SystemExit(main())
