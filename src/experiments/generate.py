"""Run one model on one GPU with one method and write a JSONL record.

    python run.py generate --model-id ID --model-slug SLUG --gpu-label GPU \
        --method METHOD --output results/runs/NAME.jsonl

One process, one model load, one ``LLM.generate`` call per generation. The
record has a header (resolved configuration), one line per task (output
string, its hash and time, and, for Xcalate, its decision counts) and a
footer (totals and controller statistics).

Methods:
  batch-invariant  vLLM with batch-invariant kernels, no controller
  layercast        the same, serving the whole model in fp32
  margingate       the MarginGate reimplementation: Xcalate's margin test with
                   escalated decisions recomputed on the serving GPU in bf16
  xcalate          the Decision Rule with the CPU Reference

Ablations of Xcalate: --reference-device cuda (GPU recompute, fp32 by
default), --fixed-rule-band B (fixed rule below the threshold) and
--threshold. --audit also queries the reference at kept decisions and
--verified runs verified mode.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# Set before importing vLLM; batch-invariant kernels are on for every method
# (paper Sec. 4.1, Appendix C.1 "Run settings").
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_BATCH_INVARIANT"] = "1"


METHODS = ("batch-invariant", "layercast", "margingate", "xcalate")
GPU_LABELS = ("h100", "rtx3080ti", "rtx3090", "rtx5090")
BENCHMARKS = ("humaneval", "gsm8k")
GSM8K_TASK_COUNT = 164
# Prompts of Appendix C.1 "Benchmarks and scoring", rendered with the
# model's own chat template.
GSM8K_INSTRUCTION = (
    "Solve the problem step by step. End your response with the final "
    "numeric answer in the form '#### <number>'."
)
# EvalPlus prompt format for HumanEval.
INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)
RESPONSE_PREFIX = (
    "Below is a Python script with a self-contained function that solves the "
    "problem and passes corresponding tests:"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-slug", required=True)
    parser.add_argument("--gpu-label", choices=GPU_LABELS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument(
        "--fixed-rule-band",
        type=float,
        default=0.0,
        help=(
            "ablation: below the threshold, commit the smallest token id "
            "within this band of the top reference logit"
        ),
    )
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument(
        "--reference-dtype", choices=("float32", "bfloat16"), default=None
    )
    parser.add_argument(
        "--reference-device",
        choices=("cpu", "cuda"),
        default=None,
        help="ablation: cuda recomputes escalated decisions on the GPU",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help=(
            "also query the reference at kept decisions and record both "
            "(needs --record-decisions); the audit answers never enter "
            "token selection"
        ),
    )
    parser.add_argument(
        "--verified",
        action="store_true",
        help=(
            "verified mode: after each generation, check every token in one "
            "teacher-forced pass of the CPU reference and decode again from "
            "the first token it rejects"
        ),
    )
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="humaneval")
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="for a model whose default context does not fit the GPU",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="for a shared GPU; unset, LLM() receives only model and seed",
    )
    parser.add_argument(
        "--record-decisions",
        type=Path,
        default=None,
        help=(
            "write per-decision GPU and reference logit statistics to this "
            "JSONL path (Xcalate only)"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-start", type=int, default=0)
    parser.add_argument("--task-count", type=int, default=164)
    parser.add_argument(
        "--gsm8k-problems",
        type=int,
        choices=(GSM8K_TASK_COUNT, 1319),
        default=GSM8K_TASK_COUNT,
        help="GSM8K problems the task window indexes into (1319 = all)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="generations of the same input inside this one process",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-file",
        type=Path,
        default=None,
        help="defaults to the benchmark's file under data/",
    )
    args = parser.parse_args(argv)
    resolve_method(args)
    if args.data_file is None:
        args.data_file = {
            "humaneval": ROOT / "data" / "humaneval" / "HumanEval.jsonl.gz",
            "gsm8k": ROOT / "data" / "gsm8k" / "test.jsonl",
        }[args.benchmark]
    return args


def resolve_method(args: argparse.Namespace) -> None:
    """Expand a method into its serving dtype and reference placement.

    The compared techniques of paper Sec. 4.1 and Appendix C.1: LayerCast as
    fp32 serving, MarginGate as Xcalate with escalated decisions recomputed
    in bf16 on the serving GPU.
    """

    controlled = args.method in ("margingate", "xcalate")
    args.dtype = "float32" if args.method == "layercast" else "auto"
    if args.method == "margingate":
        defaults = ("cuda", "bfloat16")
    else:
        defaults = ("cpu", "float32")
    if not controlled and (
        args.reference_device is not None
        or args.reference_dtype is not None
        or args.fixed_rule_band != 0.0
        or args.audit
        or args.verified
    ):
        raise ValueError(f"reference options do not apply to {args.method}")
    if args.method == "margingate" and (
        args.reference_device not in (None, "cuda")
        or args.reference_dtype not in (None, "bfloat16")
    ):
        raise ValueError("margingate recomputes in bf16 on the serving GPU")
    if args.reference_device is None:
        args.reference_device = defaults[0]
    if args.reference_dtype is None:
        args.reference_dtype = defaults[1]
    if args.reference_device == "cpu" and args.reference_dtype != "float32":
        raise ValueError("the CPU Reference computes in fp32 (paper Sec. 3.3)")
    if args.verified and args.reference_device != "cpu":
        raise ValueError("--verified needs the CPU reference")
    if args.audit and args.record_decisions is None:
        raise ValueError("--audit requires --record-decisions")


def load_humaneval(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        tasks = [
            {"task_id": str(row["task_id"]), "prompt": str(row["prompt"])}
            for row in map(json.loads, handle)
        ]
    if [task["task_id"] for task in tasks] != [
        f"HumanEval/{index}" for index in range(164)
    ]:
        raise ValueError("expected the 164 HumanEval tasks in order")
    return tasks


def encode_humaneval_prompt(tokenizer: Any, prompt: str) -> list[int]:
    """EvalPlus format: the assistant turn is prefilled up to the code."""

    marker = "-[[]]-this-is-really-our-highest-priority-[[]]-"
    user_content = f"{INSTRUCTION_PREFIX}\n```\n{prompt.strip()}\n```\n"
    assistant_content = f"{RESPONSE_PREFIX}\n```python\n{marker}\n```\n"
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        tokenize=False,
        continue_final_message=True,
    )
    if not isinstance(rendered, str) or rendered.count(marker) != 1:
        raise ValueError("chat template did not preserve the EvalPlus marker")
    token_ids = tokenizer.encode(
        rendered.split(marker, 1)[0], add_special_tokens=False
    )
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    return [int(value) for value in token_ids]


def load_gsm8k(
    path: Path, problems: int = GSM8K_TASK_COUNT
) -> list[dict[str, str]]:
    """First 164 GSM8K test problems in file order, fixed before any run.

    ``problems=1319`` selects the whole test split (quality runs only).
    """

    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != 1319:
        raise ValueError(
            f"expected 1319 GSM8K test problems, found {len(rows)}"
        )
    return [
        {"task_id": f"GSM8K/{index}", "prompt": str(row["question"])}
        for index, row in enumerate(rows[:problems])
    ]


def encode_gsm8k_prompt(tokenizer: Any, question: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{question}\n{GSM8K_INSTRUCTION}"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    return [int(value) for value in token_ids]


VERIFY_BLOCK = 64


def reference_first_mismatch(
    model: Any,
    prompt_ids: list[int],
    output_ids: list[int],
    start: int,
    block: int = VERIFY_BLOCK,
) -> tuple[int, int] | None:
    """Check output tokens against the reference in one teacher-forced pass.

    Verified mode (paper Sec. 3.4, Appendix B.2 "Verified mode"). Returns the
    first position at or after ``start`` whose token is not the
    reference's minimum-id argmax for its prefix, with the reference token.
    vLLM's token IDs end with the stop token, so the stop decision is checked
    like any other token. The prompt is one prefill and the output follows in
    fixed-size blocks aligned to the end of the prompt (the last one padded),
    so the scores at a position depend on its prefix alone, never on the
    length of the output under check.
    """

    import inspect

    import torch

    if start >= len(output_ids):
        return None

    def first_in(logits: Any, offset: int) -> tuple[int, int] | None:
        # torch.argmax returns the first maximum: the same minimum-id
        # tie-break as the escalation branch.
        chosen = logits.float().argmax(dim=-1).tolist()
        for row, token in enumerate(chosen):
            position = offset + row
            if position >= start and token != output_ids[position]:
                return position, token
        return None

    prefill: dict[str, Any] = {"use_cache": True}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        prefill["logits_to_keep"] = 1
    inputs = list(output_ids[:-1])
    deterministic_before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([list(prompt_ids)]), **prefill)
            found = first_in(out.logits[0, -1:], 0)
            # Block b holds input tokens [b, b + block) and predicts output
            # positions b + 1 .. b + block.
            for begin in range(0, len(inputs), block):
                if found is not None:
                    break
                chunk = inputs[begin : begin + block]
                padded = chunk + chunk[-1:] * (block - len(chunk))
                out = model(
                    input_ids=torch.tensor([padded]),
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
                found = first_in(out.logits[0, : len(chunk)], begin + 1)
    finally:
        torch.use_deterministic_algorithms(deterministic_before)
    return found


def verify_and_repair(
    prompt_ids: list[int],
    output_ids: list[int],
    *,
    first_mismatch: Any,
    regenerate: Any,
    stop_ids: set[int],
    max_tokens: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Commit only tokens the reference confirms; re-decode after a rejection.

    The rejected token is replaced by the reference token, decoding resumes
    from that prefix, and only the new tokens are checked again, so every
    committed token is the reference argmax for its prefix.
    """

    output, start = list(output_ids), 0
    repairs: list[dict[str, Any]] = []
    while True:
        found = first_mismatch(prompt_ids, output, start)
        if found is None:
            return output, repairs
        position, token = found
        repairs.append(
            {
                "position": position,
                "gpu_token": output[position],
                "reference_token": token,
            }
        )
        output = output[:position] + [token]
        start = position + 1
        if token in stop_ids or len(output) >= max_tokens:
            return output, repairs
        output += list(
            regenerate(list(prompt_ids) + output, max_tokens - len(output))
        )


def install_controller(args: argparse.Namespace) -> Any:
    if args.method not in ("margingate", "xcalate"):
        return None
    from xcalate import install_xcalate

    return install_xcalate(
        model_id=args.model_id,
        threshold=args.threshold,
        cpu_threads=args.cpu_threads,
        local_files_only=False,
        reference_dtype=args.reference_dtype,
        reference_device=args.reference_device,
        fixed_rule_band=args.fixed_rule_band,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.task_start < 0 or args.task_count <= 0:
        raise ValueError("task window must be non-negative and non-empty")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")

    if args.reference_device == "cuda":
        # Deterministic cuBLAS for the GPU-placed reference (it can also
        # reach vLLM's own cuBLAS calls, so CPU-reference runs never set it).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.benchmark == "humaneval":
        tasks = load_humaneval(args.data_file)
        encode = encode_humaneval_prompt
    else:
        tasks = load_gsm8k(args.data_file, args.gsm8k_problems)
        encode = encode_gsm8k_prompt
    window = tasks[args.task_start : args.task_start + args.task_count]

    started = time.perf_counter()
    controller = install_controller(args)

    decision_sink: list[dict[str, Any]] | None = None
    if args.record_decisions is not None:
        if controller is None:
            raise ValueError("--record-decisions requires Xcalate")
        reference = controller.reference
        decision_sink = []
        reference._reference_logit_probe = []
        reference._reference_deviation_sink = decision_sink
        reference._reference_audit = args.audit
        args.record_decisions.parent.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {"model": args.model_id, "seed": args.seed}
    if args.gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = args.gpu_memory_utilization
    if args.dtype != "auto":
        llm_kwargs["dtype"] = args.dtype
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    # Greedy decoding: temperature 0, seed 42, at most 1,024 tokens, one
    # request per generate call (paper Sec. 4.1, Appendix C.1).
    sampling_params = SamplingParams(
        temperature=0.0, seed=args.seed, max_tokens=args.max_tokens
    )
    load_seconds = time.perf_counter() - started

    if args.verified:
        reference = controller.reference
        # vLLM stops on the tokenizer EOS plus the generation-config EOS ids.
        eos = reference.reference_model.generation_config.eos_token_id
        stop_ids = {int(value) for value in (
            eos if isinstance(eos, (list, tuple)) else [eos]
        ) if value is not None}
        if tokenizer.eos_token_id is not None:
            stop_ids.add(int(tokenizer.eos_token_id))

        def first_mismatch(prompt, output, start):
            with reference._model_lock:
                return reference_first_mismatch(
                    reference.reference_model, prompt, output, start
                )

        def regenerate(prompt, budget):
            outputs = llm.generate(
                [{"prompt_token_ids": prompt}],
                SamplingParams(
                    temperature=0.0, seed=args.seed, max_tokens=budget
                ),
                use_tqdm=False,
            )
            controller.clear_request_state()
            return list(outputs[0].outputs[0].token_ids)

    header = {
        "record": "header",
        "protocol_id": "xcalate_run_v1",
        "benchmark": args.benchmark,
        "data_sha256": hashlib.sha256(args.data_file.read_bytes()).hexdigest(),
        "audit": args.audit,
        "verified": args.verified,
        "model_id": args.model_id,
        "model_slug": args.model_slug,
        "gpu_label": args.gpu_label,
        "method": args.method,
        "threshold": args.threshold if controller is not None else None,
        "controller": controller.config() if controller is not None else None,
        "explicit_llm_kwargs": llm_kwargs,
        "explicit_sampling_kwargs": {
            "temperature": 0.0,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
        },
        "requests_per_generate_call": 1,
        "repeats_per_task": args.repeats,
        "task_start": args.task_start,
        "gsm8k_problems": args.gsm8k_problems,
        "task_count": len(window),
        "load_seconds": load_seconds,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with args.output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

        for offset, task in enumerate(window):
            index = args.task_start + offset
            prompt_token_ids = encode(tokenizer, task["prompt"])
            task_started = time.perf_counter()
            before = (
                controller.summary() if controller is not None else None
            )
            attempts: list[dict[str, Any]] = []
            for attempt in range(args.repeats):
                outputs = llm.generate(
                    [{"prompt_token_ids": prompt_token_ids}],
                    sampling_params,
                    use_tqdm=False,
                )
                if controller is not None:
                    controller.clear_request_state()
                if len(outputs) != 1 or len(outputs[0].outputs) != 1:
                    raise RuntimeError("expected exactly one completion")
                choice = outputs[0].outputs[0]
                text = str(choice.text)
                finish_reason = str(
                    getattr(choice, "finish_reason", "") or ""
                )
                verified: dict[str, Any] = {}
                if args.verified:
                    verify_started = time.perf_counter()
                    token_ids, repairs = verify_and_repair(
                        prompt_token_ids,
                        list(choice.token_ids),
                        first_mismatch=first_mismatch,
                        regenerate=regenerate,
                        stop_ids=stop_ids,
                        max_tokens=args.max_tokens,
                    )
                    if repairs:
                        text = tokenizer.decode(
                            token_ids, skip_special_tokens=True
                        )
                        finish_reason = (
                            "stop" if token_ids[-1] in stop_ids else "length"
                        )
                    verified = {
                        "token_ids": token_ids,
                        "repairs": repairs,
                        "verify_seconds": time.perf_counter()
                        - verify_started,
                    }
                attempts.append(
                    {
                        "attempt": attempt,
                        "text": text,
                        "sha256": hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest(),
                        "token_count": len(
                            verified.get("token_ids", choice.token_ids)
                        ),
                        "finish_reason": finish_reason,
                        **verified,
                    }
                )
            after = controller.summary() if controller is not None else None
            hashes = [item["sha256"] for item in attempts]
            first = attempts[0]
            record = {
                "record": "task",
                "index": index,
                "task_id": task["task_id"],
                "sha256": first["sha256"],
                "text": first["text"],
                "token_count": first["token_count"],
                "finish_reason": first["finish_reason"],
                "prompt_token_count": len(prompt_token_ids),
                "repeats": args.repeats,
                "attempt_sha256": hashes,
                "unique_output_count": len(set(hashes)),
                "exact_match_all_attempts": len(set(hashes)) == 1,
                "seconds": time.perf_counter() - task_started,
            }
            for key in ("token_ids", "repairs", "verify_seconds"):
                if key in first:
                    record[key] = first[key]
            if decision_sink is not None:
                with args.record_decisions.open(
                    "a", encoding="utf-8"
                ) as sink_handle:
                    for entry in decision_sink:
                        entry["task_id"] = task["task_id"]
                        sink_handle.write(
                            json.dumps(entry, ensure_ascii=False) + "\n"
                        )
                decision_sink.clear()
            if before is not None and after is not None:
                record["decisions"] = (
                    after["decision_count"] - before["decision_count"]
                )
                record["escalations"] = (
                    after["escalation_count"]
                    - before["escalation_count"]
                )
                record["changed_tokens"] = (
                    after["changed_token_count"]
                    - before["changed_token_count"]
                )
                record["reference_seconds"] = (
                    after["reference_seconds"] - before["reference_seconds"]
                )
                if record["decisions"] <= 0:
                    raise RuntimeError(
                        "Xcalate recorded no token decisions; the controller "
                        "is installed but not intercepting"
                    )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        footer = {
            "record": "footer",
            "complete": True,
            "total_seconds": time.perf_counter() - started,
            # Linux reports kilobytes: the whole process, vLLM and reference.
            "peak_rss_bytes": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            * 1024,
            "controller": (
                controller.summary() if controller is not None else None
            ),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        handle.write(json.dumps(footer, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


if __name__ == "__main__":
    main()
