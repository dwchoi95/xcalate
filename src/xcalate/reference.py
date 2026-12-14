"""The CPU Reference of Xcalate: a full-prefix fp32 reference at vLLM's sampler boundary.

Paper Sec. 3.3 and Appendix B.2 describe the reference; ``install_reference``
installs it at the sampler hook.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import inspect
import math
from threading import Lock
import time
from typing import Any


_INSTALLED_CONTROLLER: CPUReference | None = None
REFERENCE_ACTIVATION_LATTICES = (
    "none",
    "bfloat16",
    "fixed_1_16",
    "fixed_1_32",
    "fixed_1_64",
    "fixed_1_128",
    "fixed_1_256",
    "fixed_1_512",
)


@dataclass
class CPUReferenceRequestState:
    """Incremental CPU state retained only while one request is active.

    The KV cache is kept only for the current request and discarded at its
    end (paper Sec. 3.3 and Figure B.1).
    """

    processed_prefix: tuple[int, ...]
    past_key_values: Any


@dataclass
class CPUReference:
    """Recompute uncertain next-token decisions from the exact token prefix."""

    model_id: str
    cpu_threads: int = 1
    reference_workers: int = 1
    verification_mode: str = "margin"
    raw_absolute_margin: float = 0.2
    reference_score_lattice: str = "vllm"
    reference_support_margin: float = 0.0
    reference_candidate_top_k: int = 0
    forced_logit_margin: float = 1.0
    verification_generated_token_limit: int = 0
    reference_activation_lattice: str = "none"
    local_files_only: bool = True
    log_verifications: bool = False
    lazy_reference_model: bool = False
    enabled: bool = False
    reference_model: Any | None = None
    reference_dtype: str = "float32"
    # Ablation only: "cuda" places the reference on the serving GPU, which
    # makes it depend on the environment the method is meant to factor out.
    reference_device: str = "cpu"
    reference_load_seconds: float = 0.0
    reference_lattice_module_count: int = 0
    decision_count: int = 0
    active_decision_count: int = 0
    verification_count: int = 0
    reference_call_count: int = 0
    changed_token_count: int = 0
    sampler_override_count: int = 0
    reference_seconds: float = 0.0
    reference_input_token_count: int = 0
    reference_processed_token_count: int = 0
    maximum_reference_input_tokens: int = 0
    reference_support_token_count: int = 0
    maximum_reference_support_size: int = 0
    selected_token_counts: dict[int, int] = field(default_factory=dict)
    request_prefixes: dict[str, tuple[tuple[int, ...], list[int]]] = field(
        default_factory=dict
    )
    reference_states: dict[str, CPUReferenceRequestState] = field(
        default_factory=dict
    )
    reference_cache_initialization_count: int = 0
    reference_cache_continuation_count: int = 0
    request_state_recovery_count: int = 0
    maximum_active_request_count: int = 0
    install_count: int = 1
    _reference_executor: ThreadPoolExecutor | None = field(
        default=None, init=False, repr=False
    )
    _reference_hook_handles: list[Any] = field(
        default_factory=list, init=False, repr=False
    )
    _metrics_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _model_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _reference_load_lock: Lock = field(
        default_factory=Lock, init=False, repr=False
    )

    def config(self) -> dict[str, Any]:
        return {
            "method": "incremental_cpu_reference_verifier",
            "stateless": True,
            "intervention": (
                "vLLM raw logits uncertainty gate -> exact prompt and generated "
                f"prefix -> fixed {self.cpu_threads}-thread CPU "
                f"{self.reference_dtype} incremental reference with "
                f"{self.reference_activation_lattice} activation lattice and "
                "request-lifetime KV state -> "
                "vLLM logit-dtype lattice projection -> minimum-token "
                "canonical greedy decision"
            ),
            "model_id": self.model_id,
            "verification_mode": self.verification_mode,
            "raw_absolute_margin": (
                self.raw_absolute_margin
                if self.verification_mode == "margin"
                else None
            ),
            "reference_score_lattice": self.reference_score_lattice,
            "reference_support_margin": self.reference_support_margin,
            "reference_candidate_top_k": self.reference_candidate_top_k,
            "forced_logit_margin": self.forced_logit_margin,
            "verification_generated_token_limit": (
                self.verification_generated_token_limit
            ),
            "reference_activation_lattice": (
                self.reference_activation_lattice
            ),
            "reference_device": self.reference_device,
            "reference_dtype": self.reference_dtype,
            "reference_attention": "eager",
            "reference_use_cache": True,
            "reference_deterministic_algorithms": "scoped",
            "cpu_threads": self.cpu_threads,
            "reference_workers": self.reference_workers,
            "log_verifications": self.log_verifications,
            "reference_load_policy": (
                "on_first_verification"
                if self.lazy_reference_model
                else "eager_before_vllm_import"
            ),
            "tie_break": (
                "minimum_token_id_within_bounded_reference_support"
            ),
            "model_weights_changed": False,
            "prompt_or_output_cache": False,
            "request_state": (
                "prompt/generated token IDs and CPU KV tensors retained only "
                "for the lifetime of an active generation"
            ),
            "enabled": self.enabled,
        }

    def summary(self) -> dict[str, Any]:
        return {
            **self.config(),
            "reference_load_seconds": self.reference_load_seconds,
            "reference_model_loaded": self.reference_model is not None,
            "reference_lattice_module_count": (
                self.reference_lattice_module_count
            ),
            "decision_count": self.decision_count,
            "active_decision_count": self.active_decision_count,
            "verification_count": self.verification_count,
            "reference_call_count": self.reference_call_count,
            "verification_rate": (
                self.verification_count / self.active_decision_count
                if self.active_decision_count
                else 0.0
            ),
            "changed_token_count": self.changed_token_count,
            "sampler_override_count": self.sampler_override_count,
            "changed_token_rate": (
                self.changed_token_count / self.verification_count
                if self.verification_count
                else 0.0
            ),
            "reference_seconds": self.reference_seconds,
            "mean_reference_seconds": (
                self.reference_seconds / self.verification_count
                if self.verification_count
                else 0.0
            ),
            "reference_input_token_count": self.reference_input_token_count,
            "reference_processed_token_count": (
                self.reference_processed_token_count
            ),
            "reference_cache_initialization_count": (
                self.reference_cache_initialization_count
            ),
            "reference_cache_continuation_count": (
                self.reference_cache_continuation_count
            ),
            "request_state_recovery_count": (
                self.request_state_recovery_count
            ),
            "mean_reference_input_tokens": (
                self.reference_input_token_count / self.verification_count
                if self.verification_count
                else 0.0
            ),
            "maximum_reference_input_tokens": (
                self.maximum_reference_input_tokens
            ),
            "mean_reference_support_size": (
                self.reference_support_token_count
                / self.verification_count
                if self.verification_count
                else 0.0
            ),
            "maximum_reference_support_size": (
                self.maximum_reference_support_size
            ),
            "unique_selected_token_count": len(self.selected_token_counts),
            "active_request_state_count": len(self.request_prefixes),
            "active_reference_state_count": len(self.reference_states),
            "maximum_active_request_count": self.maximum_active_request_count,
            "install_count": self.install_count,
        }

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def clear_request_state(self) -> None:
        self.request_prefixes.clear()
        self.reference_states.clear()

    def prune_request_state(self, request_ids: list[str]) -> None:
        current = {str(request_id) for request_id in request_ids}
        stale = [
            request_id
            for request_id in self.request_prefixes
            if request_id not in current
        ]
        for request_id in stale:
            del self.request_prefixes[request_id]
            self.reference_states.pop(request_id, None)

    def prefix_for_request(
        self, input_batch: Any, row: int
    ) -> tuple[int, ...]:
        request_id = str(input_batch.req_ids[row])
        prompt = extract_prompt_token_ids(input_batch, row)
        state = self.request_prefixes.get(request_id)
        if state is None:
            generated = list(
                extract_existing_generated_token_ids(
                    input_batch, row, prompt_length=len(prompt)
                )
            )
            self.request_prefixes[request_id] = (prompt, generated)
            self.maximum_active_request_count = max(
                self.maximum_active_request_count,
                len(self.request_prefixes),
            )
        else:
            expected_prompt, generated = state
            if expected_prompt != prompt:
                raise RuntimeError(
                    "active request prompt token IDs changed during decoding"
                )
        expected_generated = (
            int(input_batch.num_tokens_no_spec[row]) - len(prompt)
        )
        if expected_generated != len(generated):
            recovered = list(
                extract_existing_generated_token_ids(
                    input_batch, row, prompt_length=len(prompt)
                )
            )
            if len(recovered) != expected_generated:
                raise RuntimeError(
                    "Xcalate could not recover active request state from "
                    f"vLLM for {request_id}: expected={expected_generated}, "
                    f"recovered={len(recovered)}"
                )
            shared = min(len(generated), len(recovered))
            if generated[:shared] != recovered[:shared]:
                raise RuntimeError(
                    "Xcalate recovered request history differs from its "
                    f"recorded prefix for {request_id}"
                )
            generated[:] = recovered
            self.reference_states.pop(request_id, None)
            self.request_state_recovery_count += 1
        return prompt + tuple(generated)

    def record_sampled_tokens(
        self,
        input_batch: Any,
        active_rows: list[int],
        sampled_token_ids: Any,
    ) -> None:
        if sampled_token_ids.ndim != 2:
            raise RuntimeError("sampled token IDs must be two-dimensional")
        if int(sampled_token_ids.shape[1]) != 1:
            raise RuntimeError(
                "CPU reference controller requires non-speculative decoding"
            )
        sampled_cpu = sampled_token_ids.detach().to(device="cpu")
        for row in active_rows:
            request_id = str(input_batch.req_ids[row])
            if request_id not in self.request_prefixes:
                self.prefix_for_request(input_batch, row)
            self.request_prefixes[request_id][1].append(
                int(sampled_cpu[row, 0])
            )

    def load_reference_model(self) -> None:
        if self.reference_model is not None:
            raise RuntimeError("CPU reference model is already loaded")

        import torch
        from transformers import AutoModelForCausalLM

        reference_torch_dtype = resolve_reference_torch_dtype(
            self.reference_dtype
        )
        # Configuration of paper Sec. 3.3 and Appendix B.2
        # ("Configuration"): eight threads (set by install_xcalate), highest fp32
        # matmul precision, oneDNN off, eager attention, same checkpoint as
        # the server. float32 converts the weights to fp32 once at load: the
        # reported runs store them in fp32.
        torch.set_num_threads(self.cpu_threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.mkldnn.enabled = False
        started = time.perf_counter()
        with torch.device("cpu"):
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                local_files_only=self.local_files_only,
                trust_remote_code=False,
                torch_dtype=reference_torch_dtype,
                attn_implementation="eager",
                low_cpu_mem_usage=True,
            )
        model.to(device=self.reference_device, dtype=reference_torch_dtype)
        stray_devices = {
            str(parameter.device)
            for parameter in model.parameters()
            if parameter.device.type != self.reference_device
        }
        if stray_devices:
            raise RuntimeError(
                f"reference model has parameters off {self.reference_device}: "
                + ", ".join(sorted(stray_devices))
            )
        model.eval()
        model.config.use_cache = True
        (
            self._reference_hook_handles,
            self.reference_lattice_module_count,
        ) = install_reference_activation_lattice(
            model,
            lattice=self.reference_activation_lattice,
        )
        self.reference_model = model
        self.reference_load_seconds = time.perf_counter() - started

    def ensure_reference_model_loaded(self) -> None:
        if self.reference_model is not None:
            return
        with self._reference_load_lock:
            if self.reference_model is None:
                self.load_reference_model()

    def verification_mask(self, logits: Any, active_mask: Any):
        import torch

        if logits.ndim != 2:
            raise ValueError("logits must be a two-dimensional tensor")
        if active_mask.ndim != 1 or len(active_mask) != len(logits):
            raise ValueError("active mask must align with logit rows")
        if self.verification_mode == "always":
            return active_mask.clone()
        # Decision Rule (paper Sec. 3.2, Eq. 3): escalate iff the observed
        # top-2 margin of the GPU logits is at most tau, else keep.
        top_values = torch.topk(
            logits, k=2, dim=-1, largest=True, sorted=True
        ).values
        raw_margins = top_values[:, 0] - top_values[:, 1]
        if self.verification_mode == "exact_tie":
            return active_mask & raw_margins.eq(0)
        return active_mask & (raw_margins <= self.raw_absolute_margin)

    def verification_eligibility_mask(
        self, active_mask: Any, request_ids: list[Any]
    ):
        """Limit reference arbitration to an initial generation window."""

        if active_mask.ndim != 1 or len(active_mask) != len(request_ids):
            raise ValueError(
                "active mask must align with request identifiers"
            )
        eligible = active_mask.clone()
        if self.verification_generated_token_limit == 0:
            return eligible
        for row, request_id in enumerate(request_ids):
            if not bool(active_mask[row]):
                continue
            state = self.request_prefixes.get(str(request_id))
            if state is None:
                raise RuntimeError(
                    "verification eligibility requires active request state"
                )
            if (
                len(state[1])
                >= self.verification_generated_token_limit
            ):
                eligible[row] = False
        return eligible

    def canonical_next_token(
        self,
        prefix_token_ids: tuple[int, ...],
        *,
        request_id: str | None = None,
        decision_dtype: Any | None = None,
        candidate_token_ids: tuple[int, ...] | None = None,
    ) -> int:
        if self.reference_model is None:
            raise RuntimeError("CPU reference model is not loaded")
        if not prefix_token_ids:
            raise ValueError("CPU reference requires a non-empty token prefix")

        import torch

        input_embeddings = self.reference_model.get_input_embeddings()
        vocabulary_size = int(input_embeddings.num_embeddings)
        invalid = [
            token_id
            for token_id in prefix_token_ids
            if token_id < 0 or token_id >= vocabulary_size
        ]
        if invalid:
            raise RuntimeError(
                "CPU reference prefix contains token IDs outside the model "
                f"vocabulary [0, {vocabulary_size}): {invalid[:8]}"
            )
        if candidate_token_ids is not None:
            candidate_token_ids = tuple(
                sorted({int(token_id) for token_id in candidate_token_ids})
            )
            if not candidate_token_ids:
                raise RuntimeError("CPU reference candidate set is empty")
            invalid_candidates = [
                token_id
                for token_id in candidate_token_ids
                if token_id < 0 or token_id >= vocabulary_size
            ]
            if invalid_candidates:
                raise RuntimeError(
                    "CPU reference candidates contain token IDs outside "
                    f"the model vocabulary: {invalid_candidates[:8]}"
                )
        state = (
            None
            if request_id is None
            else self.reference_states.get(str(request_id))
        )
        # Batched calls (Appendix B.2): feed every prefix token added since
        # the previous call of this request in one chunk on its KV state.
        # Schedule invariance (paper Sec. 3.3) asks that the chunking never
        # change the argmax.
        if state is None:
            incremental_ids = prefix_token_ids
            past_key_values = None
        else:
            processed = state.processed_prefix
            if (
                len(prefix_token_ids) < len(processed)
                or prefix_token_ids[: len(processed)] != processed
            ):
                raise RuntimeError(
                    "CPU reference prefix is not an extension of its "
                    "request-lifetime KV state"
                )
            incremental_ids = prefix_token_ids[len(processed) :]
            past_key_values = state.past_key_values
            if not incremental_ids:
                raise RuntimeError(
                    "CPU reference received a duplicate verified prefix"
                )
        input_ids = torch.tensor(
            [incremental_ids], dtype=torch.long, device=self.reference_device
        )
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones(
                (1, len(prefix_token_ids)),
                dtype=torch.long,
                device=self.reference_device,
            ),
            "use_cache": True,
            "return_dict": True,
        }
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        signature = inspect.signature(self.reference_model.forward)
        if "logits_to_keep" in signature.parameters:
            kwargs["logits_to_keep"] = 1
        elif "num_logits_to_keep" in signature.parameters:
            kwargs["num_logits_to_keep"] = 1
        started = time.perf_counter()
        with self._metrics_lock:
            self.reference_call_count += 1
            call_index = self.reference_call_count
        with self._model_lock:
            # Deterministic algorithms, scoped to each forward pass (paper
            # Sec. 3.3, Appendix B.2 "Configuration").
            deterministic_before = (
                torch.are_deterministic_algorithms_enabled()
            )
            torch.use_deterministic_algorithms(True)
            try:
                with torch.inference_mode():
                    output = self.reference_model(**kwargs)
            finally:
                torch.use_deterministic_algorithms(
                    deterministic_before
                )
        logits = output.logits[0, -1].to(device="cpu")
        updated_cache = getattr(output, "past_key_values", None)
        if request_id is not None:
            if updated_cache is None:
                raise RuntimeError(
                    "CPU reference model did not return a KV cache"
                )
            self.reference_states[str(request_id)] = (
                CPUReferenceRequestState(
                    processed_prefix=prefix_token_ids,
                    past_key_values=updated_cache,
                )
            )
        elapsed = time.perf_counter() - started
        with self._metrics_lock:
            self.reference_seconds += elapsed
            self.reference_input_token_count += len(prefix_token_ids)
            self.reference_processed_token_count += len(incremental_ids)
            self.maximum_reference_input_tokens = max(
                self.maximum_reference_input_tokens, len(prefix_token_ids)
            )
            if state is None:
                self.reference_cache_initialization_count += 1
            else:
                self.reference_cache_continuation_count += 1
        decision_logits = logits
        lattice_dtype = str(logits.dtype)
        if (
            self.reference_score_lattice == "vllm"
            and decision_dtype is not None
        ):
            decision_logits = logits.to(dtype=decision_dtype)
            lattice_dtype = str(decision_dtype)
        probe = getattr(self, "_reference_logit_probe", None)
        if probe is not None:
            # Diagnostic only: lets a caller that also holds the GPU logits
            # for this decision measure their deviation. Inert unless a
            # runner installs the list, and it takes no part in selection.
            probe.append(
                decision_logits.detach().to(dtype=torch.float32).clone()
            )
        # Score the whole vocabulary, not a GPU candidate set, which could
        # itself depend on the GPU (paper Sec. 3.3); Xcalate passes None.
        if candidate_token_ids is None:
            candidate_ids = torch.arange(
                len(decision_logits), dtype=torch.long, device="cpu"
            )
            candidate_scores = decision_logits
        else:
            candidate_ids = torch.tensor(
                candidate_token_ids, dtype=torch.long, device="cpu"
            )
            candidate_scores = decision_logits.index_select(
                0, candidate_ids
            )
        maximum = torch.amax(candidate_scores)
        support_offsets = torch.nonzero(
            candidate_scores
            >= maximum - self.reference_support_margin,
            as_tuple=False,
        ).squeeze(1)
        support = candidate_ids.index_select(0, support_offsets)
        support_size = int(support.numel())
        if support_size <= 0:
            raise RuntimeError("CPU reference support is empty")
        # The min argmax of Eq. 3: an exact tie of the reference logits goes
        # to the smallest token id (paper Sec. 3.2). A positive support
        # margin turns this into the fixed rule h of Eq. 2 (paper Sec. 4.4).
        selected = int(torch.amin(support).detach().cpu())
        with self._metrics_lock:
            self.reference_support_token_count += support_size
            self.maximum_reference_support_size = max(
                self.maximum_reference_support_size,
                support_size,
            )
        if self.log_verifications:
            top_count = min(5, int(logits.shape[0]))
            top_values, top_indices = torch.topk(
                logits, k=top_count, largest=True, sorted=True
            )
            candidates = ",".join(
                f"{int(token_id)}:{float(value):.9g}"
                for token_id, value in zip(
                    top_indices.detach().cpu().tolist(),
                    top_values.detach().cpu().tolist(),
                    strict=True,
                )
            )
            top2_gap = (
                float(top_values[0] - top_values[1])
                if top_count >= 2
                else float("inf")
            )
            print(
                "Xcalate CPU reference "
                f"call={call_index} "
                f"prefix_tokens={len(prefix_token_ids)} "
                f"processed_tokens={len(incremental_ids)} "
                f"selected={selected} "
                f"support_size={support_size} "
                f"lattice={self.reference_score_lattice}:{lattice_dtype} "
                f"top2_gap={top2_gap:.9g} "
                f"top={candidates} "
                f"seconds={elapsed:.3f}",
                flush=True,
            )
        return selected

    def canonical_next_tokens(
        self,
        prefixes: list[tuple[int, ...]],
        *,
        request_ids: list[str] | None = None,
        decision_dtype: Any | None = None,
        candidate_token_ids: list[tuple[int, ...]] | None = None,
    ) -> list[int]:
        if not prefixes:
            return []
        if request_ids is None:
            request_ids = [None] * len(prefixes)
        elif len(request_ids) != len(prefixes):
            raise ValueError("request IDs must align with CPU prefixes")
        if candidate_token_ids is None:
            candidate_token_ids = [None] * len(prefixes)
        elif len(candidate_token_ids) != len(prefixes):
            raise ValueError("candidate sets must align with CPU prefixes")
        if self.reference_workers == 1 or len(prefixes) == 1:
            return [
                self.canonical_next_token(
                    prefix,
                    request_id=request_id,
                    decision_dtype=decision_dtype,
                    candidate_token_ids=candidates,
                )
                for prefix, request_id, candidates in zip(
                    prefixes,
                    request_ids,
                    candidate_token_ids,
                    strict=True,
                )
            ]
        if self._reference_executor is None:
            self._reference_executor = ThreadPoolExecutor(
                max_workers=self.reference_workers,
                thread_name_prefix="xcalate-reference",
            )
        futures = [
            self._reference_executor.submit(
                self.canonical_next_token,
                prefix,
                request_id=request_id,
                decision_dtype=decision_dtype,
                candidate_token_ids=candidates,
            )
            for prefix, request_id, candidates in zip(
                prefixes,
                request_ids,
                candidate_token_ids,
                strict=True,
            )
        ]
        return [future.result() for future in futures]

    def close_reference_executor(self) -> None:
        if self._reference_executor is not None:
            self._reference_executor.shutdown(wait=True)
            self._reference_executor = None


def extract_prompt_token_ids(input_batch: Any, row: int) -> tuple[int, ...]:
    """Read immutable prompt token IDs from one vLLM InputBatch row."""

    if row < 0 or row >= len(input_batch.req_ids):
        raise IndexError("request row is outside the active input batch")
    length = int(input_batch.num_prompt_tokens[row])
    if length <= 0:
        raise RuntimeError("active request has an empty token prompt")
    if hasattr(input_batch, "is_token_ids"):
        known = input_batch.is_token_ids[row, :length]
        if not bool(known.all()):
            raise RuntimeError(
                "CPU reference does not support prompt embeddings without "
                "corresponding token IDs"
            )
    values = input_batch.token_ids_cpu[row, :length].tolist()
    negative = [int(value) for value in values if int(value) < 0]
    if negative:
        raise RuntimeError(
            "CPU reference prompt contains negative token IDs"
        )
    return tuple(int(value) for value in values)


def extract_existing_generated_token_ids(
    input_batch: Any,
    row: int,
    *,
    prompt_length: int,
) -> tuple[int, ...]:
    """Recover generated tokens when a preempted request re-enters a batch."""

    total_length = int(input_batch.num_tokens_no_spec[row])
    if total_length < prompt_length:
        raise RuntimeError(
            "active request token count is shorter than its prompt"
        )
    if total_length == prompt_length:
        return ()
    if hasattr(input_batch, "is_token_ids"):
        known = input_batch.is_token_ids[
            row, prompt_length:total_length
        ]
        if not bool(known.all()):
            raise RuntimeError(
                "CPU reference cannot recover generated tokens after "
                "request preemption"
            )
    values = input_batch.token_ids_cpu[
        row, prompt_length:total_length
    ].tolist()
    negative = [int(value) for value in values if int(value) < 0]
    if negative:
        raise RuntimeError(
            "recovered generated prefix contains negative token IDs"
        )
    return tuple(int(value) for value in values)


def active_sample_mask(runner: Any, row_count: int):
    """Return logit rows that correspond to requests ready for sampling."""

    import torch

    request_ids = runner.input_batch.req_ids
    if len(request_ids) != row_count:
        raise RuntimeError(
            "CPU reference requires one logit row per active request"
        )
    discarded = runner.discard_request_mask.np[:row_count]
    return torch.tensor(
        [not bool(value) for value in discarded],
        dtype=torch.bool,
        device="cpu",
    )


def reference_decision_dtype(runner: Any, logits: Any):
    """Resolve the model's decode dtype instead of the FP32 logit container."""

    model_config = getattr(runner, "model_config", None)
    dtype = getattr(model_config, "dtype", None)
    if dtype is None:
        vllm_config = getattr(runner, "vllm_config", None)
        nested_model_config = getattr(vllm_config, "model_config", None)
        dtype = getattr(nested_model_config, "dtype", None)
    return dtype if dtype is not None else logits.dtype


def logit_deviation_record(gpu_row: Any, reference_row: Any) -> dict:
    """Summarize |GPU logit - reference logit| for one decision.

    `pairwise_slack` is min over v != a of
    (gpu[a] - gpu[v]) - |d[a]| - |d[v]| with a the GPU argmax: positive
    means the measured deviation provably cannot reorder a below any v,
    the state-local condition of Proposition 1 (paper Sec. 3.4). It is the
    slack s_t of the audit (paper Sec. 4.3, Appendix C.3).
    """

    import torch

    difference = (gpu_row - reference_row).abs()
    gpu_top = torch.topk(gpu_row, k=min(2, gpu_row.numel()))
    reference_top = torch.topk(reference_row, k=min(2, gpu_row.numel()))
    leader = int(gpu_top.indices[0])
    slack = (
        gpu_row[leader] - gpu_row - difference[leader] - difference
    )
    slack[leader] = float("inf")
    top_offsets = torch.topk(gpu_row, k=min(32, gpu_row.numel())).indices
    return {
        "gpu_top2_gap": (
            float(gpu_top.values[0] - gpu_top.values[1])
            if gpu_top.values.numel() >= 2
            else float("inf")
        ),
        "reference_top2_gap": (
            float(reference_top.values[0] - reference_top.values[1])
            if reference_top.values.numel() >= 2
            else float("inf")
        ),
        "max_abs_deviation": float(difference.max()),
        "max_abs_deviation_top32": float(
            difference.index_select(0, top_offsets).max()
        ),
        "mean_abs_deviation": float(difference.mean()),
        "pairwise_slack": float(slack.min()),
        "gpu_argmax": leader,
        "reference_argmax": int(torch.argmax(reference_row)),
    }


def resolve_reference_torch_dtype(reference_dtype: str):
    """Map the explicit canonical-reference dtype to PyTorch."""

    import torch

    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[reference_dtype]
    except KeyError as error:
        raise ValueError(
            "reference_dtype must be float32 or bfloat16"
        ) from error


def install_reference_activation_lattice(
    model: Any,
    *,
    lattice: str,
) -> tuple[list[Any], int]:
    """Emulate BF16 activation boundaries with deterministic FP32 kernels."""

    import torch
    from torch import nn

    if lattice == "none":
        return [], 0
    if lattice not in REFERENCE_ACTIVATION_LATTICES:
        raise ValueError(
            "unsupported reference_activation_lattice"
        )
    fixed_denominators = {
        "fixed_1_16": 16,
        "fixed_1_32": 32,
        "fixed_1_64": 64,
        "fixed_1_128": 128,
        "fixed_1_256": 256,
        "fixed_1_512": 512,
    }

    def project(value: Any) -> Any:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if lattice == "bfloat16":
                return value.to(dtype=torch.bfloat16).to(
                    dtype=torch.float32
                )
            denominator = fixed_denominators[lattice]
            return (
                torch.round(value * denominator) / denominator
            ).to(dtype=torch.float32)
        if isinstance(value, tuple):
            return tuple(project(item) for item in value)
        if isinstance(value, list):
            return [project(item) for item in value]
        return value

    def project_inputs(
        _module: nn.Module,
        inputs: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        return project(inputs)

    def project_output(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        return project(output)

    handles: list[Any] = []
    module_count = 0
    for module in model.modules():
        is_linear = isinstance(module, nn.Linear)
        is_embedding = isinstance(module, nn.Embedding)
        is_normalization = "norm" in type(module).__name__.lower()
        if is_linear:
            handles.append(
                module.register_forward_pre_hook(project_inputs)
            )
        if is_linear or is_embedding or is_normalization:
            handles.append(module.register_forward_hook(project_output))
            module_count += 1
    if module_count == 0:
        for handle in handles:
            handle.remove()
        raise RuntimeError(
            "reference activation lattice found no supported modules"
        )
    return handles, module_count


def install_reference(
    *,
    model_id: str,
    cpu_threads: int = 1,
    reference_workers: int = 1,
    verification_mode: str = "margin",
    raw_absolute_margin: float = 0.2,
    reference_score_lattice: str = "vllm",
    reference_support_margin: float = 0.0,
    reference_candidate_top_k: int = 0,
    forced_logit_margin: float = 1.0,
    verification_generated_token_limit: int = 0,
    reference_activation_lattice: str = "none",
    reference_dtype: str = "float32",
    local_files_only: bool = True,
    log_verifications: bool = False,
    lazy_reference_model: bool = False,
    reference_device: str = "cpu",
) -> CPUReference:
    """Install the controller before constructing :class:`vllm.LLM`."""

    global _INSTALLED_CONTROLLER

    if not model_id:
        raise ValueError("model_id is required")
    if cpu_threads <= 0:
        raise ValueError("cpu_threads must be positive")
    if reference_workers <= 0:
        raise ValueError("reference_workers must be positive")
    if verification_mode not in {"always", "margin", "exact_tie"}:
        raise ValueError(
            "verification_mode must be always, margin, or exact_tie"
        )
    if reference_score_lattice not in {"fp32", "vllm"}:
        raise ValueError(
            "reference_score_lattice must be fp32 or vllm"
        )
    if reference_dtype not in {"float32", "bfloat16"}:
        raise ValueError(
            "reference_dtype must be float32 or bfloat16"
        )
    if reference_device not in {"cpu", "cuda"}:
        raise ValueError("reference_device must be cpu or cuda")
    if reference_candidate_top_k < 0:
        raise ValueError(
            "reference_candidate_top_k must be non-negative"
        )
    if not math.isfinite(forced_logit_margin) or forced_logit_margin <= 0:
        raise ValueError("forced_logit_margin must be finite and positive")
    if verification_generated_token_limit < 0:
        raise ValueError(
            "verification_generated_token_limit must be non-negative"
        )
    if reference_activation_lattice not in REFERENCE_ACTIVATION_LATTICES:
        raise ValueError(
            "unsupported reference_activation_lattice"
        )
    if (
        not math.isfinite(reference_support_margin)
        or reference_support_margin < 0.0
    ):
        raise ValueError(
            "reference_support_margin must be finite and non-negative"
        )
    if (
        not math.isfinite(raw_absolute_margin)
        or raw_absolute_margin < 0.0
    ):
        raise ValueError(
            "raw_absolute_margin must be finite and non-negative"
        )

    existing = _INSTALLED_CONTROLLER
    if existing is not None:
        expected = (
            model_id,
            int(cpu_threads),
            int(reference_workers),
            verification_mode,
            float(raw_absolute_margin),
            reference_score_lattice,
            float(reference_support_margin),
            int(reference_candidate_top_k),
            float(forced_logit_margin),
            int(verification_generated_token_limit),
            reference_activation_lattice,
            reference_dtype,
            bool(local_files_only),
            bool(log_verifications),
            bool(lazy_reference_model),
            reference_device,
        )
        observed = (
            existing.model_id,
            existing.cpu_threads,
            existing.reference_workers,
            existing.verification_mode,
            existing.raw_absolute_margin,
            existing.reference_score_lattice,
            existing.reference_support_margin,
            existing.reference_candidate_top_k,
            existing.forced_logit_margin,
            existing.verification_generated_token_limit,
            existing.reference_activation_lattice,
            existing.reference_dtype,
            existing.local_files_only,
            existing.log_verifications,
            existing.lazy_reference_model,
            existing.reference_device,
        )
        if observed != expected:
            raise RuntimeError(
                "CPU reference controller is installed with other settings"
            )
        existing.install_count += 1
        return existing

    controller = CPUReference(
        model_id=model_id,
        cpu_threads=int(cpu_threads),
        reference_workers=int(reference_workers),
        verification_mode=verification_mode,
        raw_absolute_margin=float(raw_absolute_margin),
        reference_score_lattice=reference_score_lattice,
        reference_support_margin=float(reference_support_margin),
        reference_candidate_top_k=int(reference_candidate_top_k),
        forced_logit_margin=float(forced_logit_margin),
        verification_generated_token_limit=int(
            verification_generated_token_limit
        ),
        reference_activation_lattice=reference_activation_lattice,
        reference_dtype=reference_dtype,
        local_files_only=bool(local_files_only),
        log_verifications=bool(log_verifications),
        lazy_reference_model=bool(lazy_reference_model),
        reference_device=reference_device,
    )
    if not controller.lazy_reference_model:
        controller.load_reference_model()

    import torch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    class_existing = getattr(
        GPUModelRunner, "_xcalate_reference", None
    )
    if class_existing is not None:
        raise RuntimeError(
            "GPUModelRunner already has a CPU reference controller"
        )
    original_sample = GPUModelRunner._sample

    @torch.no_grad()
    def canonical_sample(self, logits, spec_decode_metadata):
        if not controller.enabled:
            return original_sample(self, logits, spec_decode_metadata)
        if spec_decode_metadata is not None:
            raise RuntimeError(
                "CPU reference controller does not support speculative decode"
            )
        controller.prune_request_state(self.input_batch.req_ids)
        active_cpu = active_sample_mask(self, int(logits.shape[0]))
        active_rows = torch.nonzero(
            active_cpu, as_tuple=False
        ).squeeze(1).tolist()
        prefixes = {
            int(row): controller.prefix_for_request(
                self.input_batch, int(row)
            )
            for row in active_rows
        }
        verification_active_cpu = controller.verification_eligibility_mask(
            active_cpu, self.input_batch.req_ids
        )
        verify_cpu = controller.verification_mask(
            logits.detach().to(device="cpu", dtype=torch.float32),
            verification_active_cpu,
        )
        # Keep: the GPU argmax, from logits vLLM computed unchanged. Escalate:
        # rows of verify_rows get the reference token below (Figure B.1).
        baseline = torch.argmax(logits, dim=-1)
        selected = baseline.clone()
        verify_rows = torch.nonzero(
            verify_cpu, as_tuple=False
        ).squeeze(1).tolist()
        audit_rows: list[int] = []
        if getattr(controller, "_reference_audit", False):
            # Audit only: also ask the reference at kept rows so a runner
            # can check the condition of Proposition 1 where it is needed
            # (paper Sec. 4.3, Appendix C.3 "Audit of kept decisions").
            # Those answers are recorded, never selected.
            verified = set(verify_rows)
            audit_rows = [
                int(row) for row in active_rows if int(row) not in verified
            ]
        reference_rows = verify_rows + audit_rows
        if reference_rows:
            controller.ensure_reference_model_loaded()
        candidate_sets = None
        if controller.reference_candidate_top_k:
            candidate_sets = [
                tuple(
                    int(token_id)
                    for token_id in torch.topk(
                        logits[int(row)],
                        k=min(
                            controller.reference_candidate_top_k,
                            int(logits.shape[1]),
                        ),
                        largest=True,
                        sorted=True,
                    )
                    .indices.detach()
                    .to(device="cpu")
                    .tolist()
                )
                for row in verify_rows
            ]
        if audit_rows and candidate_sets is not None:
            raise RuntimeError(
                "audit reference calls require full-vocabulary verification"
            )
        probe = getattr(controller, "_reference_logit_probe", None)
        if probe is not None:
            probe.clear()
        reference_tokens = controller.canonical_next_tokens(
            [prefixes[int(row)] for row in reference_rows],
            request_ids=[
                str(self.input_batch.req_ids[int(row)])
                for row in reference_rows
            ],
            decision_dtype=reference_decision_dtype(self, logits),
            candidate_token_ids=candidate_sets,
        )
        canonical_tokens = reference_tokens[: len(verify_rows)]
        if probe is not None and len(probe) == len(reference_rows):
            sink = getattr(controller, "_reference_deviation_sink", None)
            for offset, row in enumerate(reference_rows):
                gpu_row = (
                    logits[int(row)]
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )
                reference_row = probe[offset]
                if gpu_row.shape != reference_row.shape:
                    continue
                if sink is not None:
                    sink.append(
                        {
                            "prefix_tokens": len(prefixes[int(row)]),
                            "branch": (
                                "escalated"
                                if offset < len(verify_rows)
                                else "kept"
                            ),
                            "reference_selected": int(
                                reference_tokens[offset]
                            ),
                            **logit_deviation_record(gpu_row, reference_row),
                        }
                    )
        for row, token_id in zip(
            verify_rows, canonical_tokens, strict=True
        ):
            if controller.log_verifications:
                raw_top_values, raw_top_indices = torch.topk(
                    logits[int(row)].detach().to(
                        device="cpu", dtype=torch.float32
                    ),
                    k=min(2, int(logits.shape[1])),
                    largest=True,
                    sorted=True,
                )
                raw_selected = int(baseline[int(row)].detach().cpu())
                raw_gap = (
                    float(raw_top_values[0] - raw_top_values[1])
                    if len(raw_top_values) >= 2
                    else float("inf")
                )
                raw_top = ",".join(
                    f"{int(candidate)}:{float(value):.9g}"
                    for candidate, value in zip(
                        raw_top_indices.tolist(),
                        raw_top_values.tolist(),
                        strict=True,
                    )
                )
                print(
                    "Xcalate decision "
                    f"request={self.input_batch.req_ids[int(row)]} "
                    f"prefix_tokens={len(prefixes[int(row)])} "
                    f"raw_selected={raw_selected} "
                    f"canonical_selected={int(token_id)} "
                    f"changed={raw_selected != int(token_id)} "
                    f"raw_top2_gap={raw_gap:.9g} "
                    f"raw_top={raw_top}",
                    flush=True,
                )
            selected[int(row)] = token_id

        controller.decision_count += int(logits.shape[0])
        controller.active_decision_count += int(active_cpu.sum().item())
        controller.verification_count += len(verify_rows)
        if verify_rows:
            index = torch.tensor(
                verify_rows, dtype=torch.int64, device=logits.device
            )
            controller.changed_token_count += int(
                (
                    selected.index_select(0, index)
                    != baseline.index_select(0, index)
                )
                .sum()
                .item()
            )
        for token_id in selected[active_cpu.to(logits.device)].tolist():
            token = int(token_id)
            controller.selected_token_counts[token] = (
                controller.selected_token_counts.get(token, 0) + 1
            )

        forced = logits.clone()
        if verify_rows:
            verify_index = torch.tensor(
                verify_rows, dtype=torch.int64, device=logits.device
            )
            verified_logits = forced.index_select(0, verify_index)
            verified_tokens = selected.index_select(0, verify_index)
            verified_logits.scatter_(
                1,
                verified_tokens.unsqueeze(1),
                (
                    torch.amax(verified_logits, dim=-1)
                    + controller.forced_logit_margin
                ).unsqueeze(1),
            )
            forced.index_copy_(0, verify_index, verified_logits)

        # A composed downstream controller may still process unverified rows,
        # but CPU-arbitrated exact ties are final for the verified rows.
        bypass_rows = verify_cpu.to(device=logits.device)
        self._xcalate_bypass_rows = bypass_rows
        try:
            result = original_sample(self, forced, spec_decode_metadata)
        finally:
            self._xcalate_bypass_rows = None
        sampled = result.sampled_token_ids
        if verify_rows:
            index = torch.tensor(
                verify_rows, dtype=torch.int64, device=logits.device
            )
            expected = selected.index_select(0, index)
            controller.sampler_override_count += enforce_sampled_tokens(
                sampled,
                row_index=index,
                expected=expected,
            )
        controller.record_sampled_tokens(
            self.input_batch, active_rows, sampled
        )
        return result

    GPUModelRunner._sample = canonical_sample
    GPUModelRunner._xcalate_reference = controller
    GPUModelRunner._xcalate_original_sample = original_sample
    _INSTALLED_CONTROLLER = controller
    return controller


def enforce_sampled_tokens(
    sampled_token_ids: Any,
    *,
    row_index: Any,
    expected: Any,
) -> int:
    """Make CPU-arbitrated rows final even under compiled samplers, which
    can ignore an in-place rewrite of the logits."""

    import torch

    if sampled_token_ids.ndim != 2:
        raise RuntimeError("sampled token IDs must be two-dimensional")
    if int(sampled_token_ids.shape[1]) != 1:
        raise RuntimeError(
            "CPU reference controller requires non-speculative decoding"
        )
    selected_column = sampled_token_ids[:, 0]
    expected = expected.to(
        device=selected_column.device,
        dtype=selected_column.dtype,
    )
    observed = selected_column.index_select(0, row_index)
    mismatch_count = int((observed != expected).sum().item())
    if mismatch_count:
        selected_column.index_copy_(0, row_index, expected)
    observed = selected_column.index_select(0, row_index)
    if not torch.equal(expected, observed):
        raise RuntimeError(
            "vLLM sampler result cannot be updated with Xcalate tokens"
        )
    return mismatch_count


def uninstall_reference(
    controller: CPUReference | None = None,
) -> None:
    """Remove the process-global vLLM hook and release reference state."""

    global _INSTALLED_CONTROLLER

    installed = _INSTALLED_CONTROLLER
    if installed is None:
        return
    if controller is not None and controller is not installed:
        raise RuntimeError(
            "cannot uninstall a different CPU reference controller"
        )

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    class_controller = getattr(
        GPUModelRunner, "_xcalate_reference", None
    )
    if class_controller is not installed:
        raise RuntimeError(
            "GPUModelRunner CPU reference hook state is inconsistent"
        )
    original_sample = getattr(
        GPUModelRunner,
        "_xcalate_original_sample",
        None,
    )
    if original_sample is None:
        raise RuntimeError("missing original vLLM sampler")

    GPUModelRunner._sample = original_sample
    delattr(GPUModelRunner, "_xcalate_reference")
    delattr(GPUModelRunner, "_xcalate_original_sample")
    installed.set_enabled(False)
    installed.clear_request_state()
    installed.close_reference_executor()
    for handle in installed._reference_hook_handles:
        handle.remove()
    installed._reference_hook_handles.clear()
    installed.reference_lattice_module_count = 0
    installed.reference_model = None
    _INSTALLED_CONTROLLER = None
