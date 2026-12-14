"""Run LLM-42 (official code) on the same HumanEval prompt token IDs.

    python run.py llm-42 prompts [DIR]                 # write the prompt IDs
    python run.py llm-42 serve GPU BACKEND SESSION SLUG...
    python run.py llm-42 client PROMPTS.json OUT.jsonl [--port 30000]

The released records come from microsoft/llm-42 at commit 143cb707 (a fork
of SGLang 0.5.3). `prompts` writes, with Transformers 4.57.6, the exact
token IDs that `run.py generate` sends to vLLM, so both systems decode from
the same prompt. `serve` starts one LLM-42 server per model and session,
each with a new Triton cache (llm42_serve.sh), and runs `client`, which
sends one request at a time: greedy, 1,024 new tokens,
is_deterministic=True. Outputs go to results/runs/llm-42/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs" / "llm-42"

MODELS = {
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "gemma-2-2b": "google/gemma-2-2b-it",
    "qwen2.5-coder-3b": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
    "qwen2.5-coder-7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "qwen2.5-coder-14b": "Qwen/Qwen2.5-Coder-14B-Instruct",
}


def prompts(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    from experiments.generate import encode_humaneval_prompt, load_humaneval

    args.dir.mkdir(parents=True, exist_ok=True)
    tasks = load_humaneval(ROOT / "data" / "humaneval" / "HumanEval.jsonl.gz")
    for slug, model_id in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        rows = [
            {"task_id": task["task_id"],
             "input_ids": encode_humaneval_prompt(tokenizer, task["prompt"])}
            for task in tasks
        ]
        (args.dir / f"{slug}.json").write_text(json.dumps(rows))
        print(slug, len(rows))
    return 0


def serve(args: argparse.Namespace) -> int:
    script = Path(__file__).with_name("llm42_serve.sh")
    env = {**os.environ, "OUT": str(RUNS), "PROMPTS": str(RUNS / "prompts"),
           "CLIENT": f"{sys.executable} {ROOT / 'run.py'} llm-42 client"}
    return subprocess.run(["bash", str(script), args.gpu, args.backend,
                           args.session, *args.slugs], env=env).returncode


def client(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise FileExistsError(args.output)
    url = f"http://127.0.0.1:{args.port}/generate"
    started = time.perf_counter()
    with args.output.open("w", encoding="utf-8") as handle:
        for row in json.loads(args.prompts.read_text()):
            body = {
                "input_ids": row["input_ids"],
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": args.max_new_tokens,
                    "is_deterministic": True,
                },
            }
            request = urllib.request.Request(
                url, json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            task_started = time.perf_counter()
            with urllib.request.urlopen(request, timeout=3600) as response:
                result = json.loads(response.read())
            meta = result.get("meta_info", {})
            text = result["text"]
            handle.write(json.dumps({
                "record": "task",
                "task_id": row["task_id"],
                "text": text,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "output_ids": result.get("output_ids"),
                "finish_reason": meta.get("finish_reason"),
                "completion_tokens": meta.get("completion_tokens"),
                "llm42_num_rollbacks": meta.get("llm42_num_rollbacks"),
                "llm42_tokens_rolled_back": meta.get("llm42_tokens_rolled_back"),
                "seconds": time.perf_counter() - task_started,
            }) + "\n")
            handle.flush()
        handle.write(json.dumps({
            "record": "footer", "complete": True,
            "total_seconds": time.perf_counter() - started,
        }) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run.py llm-42",
                                     description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prompts", help="write the HumanEval prompt token IDs")
    p.add_argument("dir", type=Path, nargs="?", default=RUNS / "prompts")
    p.set_defaults(func=prompts)
    p = sub.add_parser("serve", help="one LLM-42 server per model and session")
    p.add_argument("gpu")
    p.add_argument("backend", help="attention backend, e.g. triton")
    p.add_argument("session")
    p.add_argument("slugs", nargs="+", choices=sorted(MODELS))
    p.set_defaults(func=serve)
    p = sub.add_parser("client", help="send the prompts to a running server")
    p.add_argument("prompts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.set_defaults(func=client)
    args = parser.parse_args(argv)
    return args.func(args)
