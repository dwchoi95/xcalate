# Xcalate: Escalation to a CPU Reference for Exact-String Reproducibility

This is the artifact of the paper *Same Model, Same Prompt, Different GPU:
Escalation to a CPU Reference for Exact-String Reproducibility* (AAAI 2027).
Greedy decoding of one model on one prompt can give a different output string
on a different GPU, because floating-point differences flip decisions whose top
two tokens are nearly tied. Xcalate, installed at the sampler boundary of vLLM,
reads the top-2 margin at each step, keeps the GPU token if the margin exceeds
a threshold, and otherwise escalates the decision to a CPU reference that
computes the same model in fp32. While the GPU error at a kept decision stays
within its margin (Proposition 1), both branches return the argmax of the same
model, so GPUs that judge the threshold differently still commit the same
token; verified mode (`--verified`) removes that condition. The artifact holds Xcalate's implementation, the run drivers,
the records of every run, the script that recomputes every result of the paper
and the appendix from those records, the machine-checked proofs, and the paper
with its appendix in one file (`xcalate.pdf`), where each appendix reference
is a link.

| Path | Contents | Paper |
| --- | --- | --- |
| `run.py` | the only entry point: `generate`, `compare`, `verify`, `proofs`, `llm-42` | |
| `src/xcalate/` | Xcalate: `controller.py` (the Decision Rule, `install_xcalate`) and `reference.py` (the CPU Reference) | Section 3, Appendix B |
| `src/experiments/` | one module per command: `generate.py` (the vLLM methods and ablations), `compare.py` (XEMk), `verify.py` (every result), `proofs.py`, `llm42.py` | Section 4, Appendix C |
| `src/proofs/` | Z3 and Lean 4 checks of Lemmas 1–2 and Propositions 1–2 | Sections 2–3, Appendix B.3 |
| `data/` | the HumanEval and GSM8K test files | Section 4.1 |
| `results/` | the records of every run and the outputs of the proofs | Sections 2.2 and 4, Appendices A.2 and C |
| `xcalate.pdf` | the paper and its appendix | |

Most records are named `<gpu>-<model>-<method>[-<variant>].jsonl`, with the
GPUs `h100`, `rtx3080ti`, `rtx3090` and `rtx5090`, the methods
`batch-invariant`, `layercast`, `margingate`, `llm-42` and `xcalate`, and a
variant that names the ablation (`fixed-rule`, `gpu-recompute-fp32`,
`cpu-only`, `tau3.2`), the compile cache (`cacheA`, `cacheB`) or the session
(`s2`). Each record has a header with the resolved configuration of its run,
one line per task with the output string, its SHA-256 and its time, and a
footer with the controller statistics.

| Directory | Records |
| --- | --- |
| `results/eight_models/` | Batch-invariant, eight models, ten sessions on each of two GPUs (Section 2.2) |
| `results/humaneval/` | Tables 1, 2 and 4: every method on HumanEval, all GPUs |
| `results/gsm8k/` | Table 4: GSM8K agreement, full-split accuracy, exact-tie reruns |
| `results/k3/` | XEM3: three generations per task with two compile caches (Section 4.2) |
| `results/ablation/` | Table 3: fixed rule, GPU recompute, CPU-only decoding, τ = 3.2, τ sweep |
| `results/audit/` | Section 4.3: the reference at every decision, with per-decision logit records |
| `results/reference/` | Reference checks: four CPUs, threads and attention, bf16-stored weights |
| `results/verified/` | Verified mode |
| `results/llm-42/` | LLM-42, official code |
| `results/proofs/` | the outputs of the Z3 and Lean 4 checks |

## Requirements

What we ran on:

```text
GPU runs: H100 NVL, RTX 3080 Ti, RTX 3090 and RTX 5090, one host each (two for the RTX 3090; Appendix C.1)
          vLLM 0.20.2, PyTorch 2.11, Transformers 4.57.6, Ubuntu 22.04 or 26.04
Checks:   Mac Studio, Apple M1 Ultra, 64 GB memory; no GPU
          CPython 3.11; Lean 4 v4.36.0 (src/proofs/lean-toolchain); z3-solver 5.4.1.0
```

The repository takes about 160 MB, almost all of it the records. Modes A and B
below need no GPU: mode A uses only the Python standard library, and mode B
needs Z3 (`z3-solver`) and Lean 4. Only mode C needs Linux with an NVIDIA GPU.

## Getting Started (about 5 minutes)

```sh
git clone https://github.com/dwchoi95/xcalate && cd xcalate
python3 run.py verify                                                 # 10 s
uv run --no-project --with z3-solver==5.4.1.0 python run.py proofs     # 3 s
```

Expected:

- `verify` prints every table and number as `paper/recomputed`, ends with
  `518 values reproduced, 0 differ, 0 pending`, and exits 0. Its first block
  is Table 2, where the `XEM1 X` column reads `100.0/100.0` for all four
  models.
- `proofs` prints `ALL CHECKS AS EXPECTED` for Z3, then
  `'step_agree' depends on axioms: [propext]` and the same line for
  `sequence_consistency` for Lean, and writes both outputs to
  `results/proofs/`.

`python3 run.py --help` lists the commands, and `python3 run.py COMMAND --help`
gives the options of each.

## Step-by-Step Instructions

### Mode A: every result from the records (no GPU)

`python3 run.py verify` recomputes all values in one run and exits non-zero if
any differs from the text. Its output has one block per part of the paper:

| Paper | Block of `verify` output |
| --- | --- |
| Figure 1 | `Figure 1: TinyLlama-1.1B, HumanEval/157 (H100 vs RTX 3080 Ti)` |
| Section 2.2, Table 1 | `Section 2.2 and Table 1: the limitation of existing techniques` |
| Table 2, Section 4.2 | `Table 2 (RQ1)`, `Section 4.2 (RQ1): text` |
| Figure 3, Section 4.3 | `Section 4.3 (RQ2) and Figure 3: fidelity and cost` |
| Table 3, Section 4.4 | `Table 3 and Section 4.4 (RQ3): ablation` |
| Table 4, Section 4.5, App. C.5 | `Table 4 and Section 4.5 (RQ4): larger models and GSM8K` |
| App. A.2, eight models | `Appendix: eight models under Batch-invariant` |
| App. C.2, compile caches and token changes | `Appendix: repetition and compile caches`, `Appendix: quality` |
| App. C.3, audit, reference diagnostics, cost | `Appendix: audit of kept decisions`, `Appendix: reference diagnostics`, `Appendix: escalation rate and cost`, `Appendix: CPU-only decoding versus Xcalate` |
| App. C.4, ablation by pair and the threshold | `Appendix: fixed rule and GPU recompute by pair`, `Appendix: the threshold` |
| Record integrity | `Record integrity and settings`: every task record's SHA-256 matches its text (77,576) |

Without `--with-pass1`, `verify` reads pass@1 from `results/pass1.json`.
`python3 run.py verify --with-pass1` also reruns the official HumanEval tests,
each model-generated program in its own process with a 10 s CPU limit, a 1 GiB
memory limit and a 15 s timeout (Appendix C.1).

### Mode B: the proofs

`run.py proofs` runs `src/proofs/check_z3.py` (63 checks) and
`src/proofs/SequenceConsistency.lean`, and exits non-zero on any unexpected
result. Z3 checks each universal claim by asserting its negation (`unsat`
means the claim holds for all real values) and prints the model of each
deliberate counterexample (`sat`). Lean checks Proposition 2 by induction in
core Lean 4 (no Mathlib, no `sorry`), with one `decide`-checked counterexample
for each dropped hypothesis.

| Paper | Check |
| --- | --- |
| Lemma 1 (greedy-margin stability) | `check_z3.py` L1.1–L1.4 |
| Equation 2 and Lemma 2 (branch inconsistency) | `check_z3.py` L2.1–L2.13 |
| The numeric example of Section 2.2 | `check_z3.py` N.1–N.3, in exact rationals, binary32 and binary64 |
| The quantization-bucket variant | `check_z3.py` Q.1–Q.5 |
| Proposition 1 and one step of Equation 3 | `check_z3.py` P1.1–P1.11 |
| Proposition 2 (sequence consistency) | `SequenceConsistency.lean`: `step_agree`, `sequence_consistency` |

Lemma 1 (3 and 5 tokens) and Proposition 1 (4 tokens) are checked pairwise
and with the maximum encoded; the pairwise form covers any vocabulary, because each
conclusion is a conjunction over tokens of statements about two tokens.
Lemma 2 is checked for 2 to 5 tokens, and the same per-token argument covers
any vocabulary. The bucket variant is checked for width 1, and any width
follows from scale invariance. The Lean model abstracts an environment as
`⟨gpu, keep, ref⟩`; equal token sequences give equal strings under the same
detokenizer.

### Mode C: running Xcalate on a GPU

On Linux with an NVIDIA GPU and Python 3.10 or 3.11:

```sh
pip install -e ".[vllm,hf]"
```

Transformers is pinned to 4.57.6 and vLLM is held to the 0.20 series
(`>=0.20.2,<0.21`). Every vLLM run of the paper used 0.20.2, and the model
implementation is part of the exact-output contract, so install that version
(`pip install vllm==0.20.2`) to reproduce the strings exactly; another version
may produce other strings. In your own code:

```python
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # before importing vLLM
os.environ["VLLM_BATCH_INVARIANT"] = "1"

from xcalate import install_xcalate
from vllm import LLM, SamplingParams

model = "Qwen/Qwen2.5-Coder-3B-Instruct"
controller = install_xcalate(model_id=model, threshold=1.0,
                             local_files_only=False)
llm = LLM(model=model, seed=42)
params = SamplingParams(temperature=0.0, seed=42, max_tokens=1024)
for prompt in prompts:                       # one request per generate call
    output = llm.generate([prompt], params)[0].outputs[0].text
    controller.clear_request_state()
print(controller.summary()["escalation_rate"])
```

`run.py generate` is the driver of the vLLM runs:

```sh
python3 run.py generate --model-id Qwen/Qwen2.5-Coder-3B-Instruct \
  --model-slug qwen2.5-coder-3b --gpu-label h100 --method xcalate \
  --benchmark humaneval --output results/runs/h100-qwen2.5-coder-3b-xcalate.jsonl
python3 run.py compare results/runs/h100-qwen2.5-coder-3b-xcalate.jsonl \
  results/humaneval/*-qwen2.5-coder-3b-xcalate.jsonl
```

`compare` reports the tasks on which the given runs produced one string
(XEMk). `--method` is one of `batch-invariant` (vLLM with batch-invariant
kernels), `layercast` (the same in fp32), `margingate` (escalated decisions
recomputed on the serving GPU in bf16) and `xcalate`. The ablations of the
paper are `--reference-device cuda` (GPU recompute), `--fixed-rule-band 1.0`
(a fixed rule below the threshold) and `--threshold 3.2`; `--verified` runs
verified mode and `--audit` also queries the reference at kept decisions. The
CPU reference keeps an fp32 copy of the weights in host memory, 4 bytes per
parameter.

LLM-42 runs from its official code,
[microsoft/llm-42](https://github.com/microsoft/llm-42) at commit `143cb707`
(a fork of SGLang 0.5.3), on the same prompt token IDs as every vLLM run.
Install it per its instructions and build its `sgl-kernel` for the GPU family
(`-DSGL_KERNEL_GPU_FAMILY=blackwell|hopper|ampere`). Our builds used PyTorch
2.9.1 (CUDA 12.8), sgl-kernel 0.3.21, FlashInfer 0.6.3 and Triton 3.5.1, and
the image `lmsysorg/sglang:v0.5.4` on the RTX 5090.

```sh
python3 run.py llm-42 prompts                  # prompt token IDs, Transformers 4.57.6
PY=/path/to/llm-42/python python3 run.py llm-42 serve h100 triton 1 tinyllama-1.1b
```

`serve` starts one server per model and session, each from a new Triton
cache, and its client sends one request at a time with temperature 0, at most
1,024 new tokens and `is_deterministic=True`; the records go to
`results/runs/llm-42/`. The released records use the Triton attention backend
on every GPU, one session per GPU and a second session on the H100 (Table 1).
The server memory fraction was 0.6 on the H100 and the RTX 5090 and 0.85 on
the RTX 3080 Ti and RTX 3090 (0.75 for Phi-4 Mini on the RTX 3080 Ti); the 14B
model used `--context-length 4096` and 0.95 on the RTX 5090. Pass these in
`EXTRA`, for example `EXTRA="--mem-fraction-static 0.6"`.

## Claims Supported

- Every result in the paper and the appendix is recomputed exactly from the
  records by mode A, without a GPU.
- Lemmas 1–2 and Propositions 1–2 are machine-checked by mode B.
- Mode C runs every method of the paper and the ablations listed above with
  the configuration stored in each record's header, and `compare` checks a new
  Xcalate run against the released records of the same model.

## Claims Not Supported

- The times in the records are those of our hosts; a rerun on another host
  takes other times, so compare the ratios between methods rather than the
  seconds.
- The existing techniques reproduce their strings only on the same GPU, so a
  rerun of them on another GPU can give other strings than the records; that
  variation is what the paper measures.
- LLM-42's code is not included; mode C gives the commit of its official code
  and the settings we ran.

## Data

- HumanEval: the 164 problems of the official release, with its unit tests.
- GSM8K: the 1,319 problems of the test split.
- Models: TinyLlama-1.1B, OLMo-2-1B, Falcon3-1B, StableLM-2-1.6B, SmolLM2-1.7B,
  Gemma-2-2B, Qwen2.5-Coder-3B, 7B and 14B, and Phi-4 Mini, all instruction
  tuned, from Hugging Face. Appendix A.2 gives the identifiers of the eight
  smaller models; the larger two are `Qwen/Qwen2.5-Coder-7B-Instruct` and
  `Qwen/Qwen2.5-Coder-14B-Instruct`.

## Citation

```bibtex
@inproceedings{choi2027xcalate,
  title     = {Same Model, Same Prompt, Different {GPU}: Escalation to a {CPU}
               Reference for Exact-String Reproducibility},
  author    = {Choi, Dongwook and Heo, Jinseok and Kim, Jinyoung and
               Lee, Eunseok},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT. HumanEval and GSM8K are distributed under their own licenses (MIT).
