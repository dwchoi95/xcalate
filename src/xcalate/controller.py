"""Xcalate: escalate small-margin decisions to a CPU reference.

At each step the Decision Rule reads the observed margin between the two
largest GPU logits and either keeps the GPU token or escalates the decision:

    margin >  threshold -> commit the GPU argmax
    margin <= threshold -> commit the CPU fp32 reference argmax

This is Eq. 3 of the paper (Sec. 3.2); Figure 2 (Sec. 3.1) and the
pseudocode of Figure B.1 (Appendix B.1) show the decoding loop.

Both branches answer the argmax of the same model's logits, so two GPUs that
judge the threshold differently still commit the same token as long as the
GPU error stays below the margin (Proposition 1 of the paper) and the
reference returns the same token for the same prefix on every host
(Proposition 2, paper Sec. 3.4; assumptions (A1)-(A3) in Appendix B.3).

The reference decision depends only on the token prefix: it scores the whole
vocabulary (no GPU-provided candidate set), runs the frozen model in fp32 on
the CPU with deterministic algorithms and breaks exact ties by the smallest
token identifier. No weight is changed and no prompt- or output-specific
state takes part in the decision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


METHOD = "xcalate"


@dataclass
class XcalateController:
    """The Decision Rule around the CPU Reference."""

    reference: Any
    threshold: float

    @property
    def enabled(self) -> bool:
        return bool(self.reference.enabled)

    @property
    def escalation_count(self) -> int:
        return int(self.reference.verification_count)

    def config(self) -> dict[str, Any]:
        reference = dict(self.reference.config())
        reference.pop("enabled", None)
        return {
            "method": METHOD,
            "stateless": True,
            "decision_rule": (
                "every decision whose GPU top-2 margin is at or below the "
                "threshold is escalated to a full-prefix CPU fp32 reference "
                "argmax over the whole vocabulary; every other decision "
                "keeps the GPU argmax"
            ),
            "branch_consistency": (
                "both branches select an argmax of the same logits, so a "
                "flip at the threshold changes which side answers, not the "
                "token"
            ),
            "threshold": self.threshold,
            "verification_mode": reference["verification_mode"],
            "reference_candidate_top_k": reference[
                "reference_candidate_top_k"
            ],
            # The fixed-rule ablation: a positive band makes the lower
            # branch commit the smallest identifier within this band of the
            # top reference logit instead of the reference argmax.
            "fixed_rule_band": reference["reference_support_margin"],
            "reference_score_lattice": reference["reference_score_lattice"],
            "verification_generated_token_limit": reference[
                "verification_generated_token_limit"
            ],
            "reference_device": reference["reference_device"],
            "reference_dtype": reference["reference_dtype"],
            "reference_load_policy": reference["reference_load_policy"],
            "reference_attention": reference["reference_attention"],
            "reference_use_cache": reference["reference_use_cache"],
            "reference_deterministic_algorithms": reference[
                "reference_deterministic_algorithms"
            ],
            "cpu_threads": reference["cpu_threads"],
            "reference_workers": reference["reference_workers"],
            "selection_policy": (
                "gpu_argmax_above_threshold_else_reference_argmax"
                if reference["reference_support_margin"] == 0.0
                else "gpu_argmax_above_threshold_else_min_id_within"
                "_reference_band"
            ),
            "tie_break": "minimum_token_id_within_exact_reference_tie",
            "model_weights_changed": False,
            "prompt_or_output_cache": False,
            "request_state": reference["request_state"],
            "enabled": bool(self.reference.enabled),
        }

    def summary(self) -> dict[str, Any]:
        reference = self.reference.summary()
        decision_count = int(reference["decision_count"])
        escalation_count = int(reference["verification_count"])
        return {
            **self.config(),
            "decision_count": decision_count,
            "active_decision_count": reference["active_decision_count"],
            "escalation_count": escalation_count,
            "escalation_rate": (
                escalation_count / decision_count if decision_count else 0.0
            ),
            "reference_call_count": reference["reference_call_count"],
            "changed_token_count": reference["changed_token_count"],
            "sampler_override_count": reference["sampler_override_count"],
            "reference_seconds": reference["reference_seconds"],
            "reference_load_seconds": reference["reference_load_seconds"],
            "active_request_state_count": reference[
                "active_request_state_count"
            ],
            "active_reference_state_count": reference[
                "active_reference_state_count"
            ],
            "reference": reference,
        }

    def set_enabled(self, enabled: bool) -> None:
        self.reference.set_enabled(enabled)

    def clear_request_state(self) -> None:
        self.reference.clear_request_state()


def validate_threshold(threshold: float) -> float:
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be finite and positive")
    return float(threshold)


def install_xcalate(
    *,
    model_id: str,
    threshold: float = 1.0,
    cpu_threads: int = 8,
    local_files_only: bool = True,
    log_decisions: bool = False,
    reference_dtype: str = "float32",
    reference_device: str = "cpu",
    fixed_rule_band: float = 0.0,
) -> XcalateController:
    """Install Xcalate at the sampler boundary of vLLM.

    ``reference_device="cuda"`` recomputes escalated decisions on the serving
    GPU instead (the MarginGate reimplementation and the GPU-recompute
    ablation), and ``fixed_rule_band > 0`` replaces the lower branch by the
    fixed rule of the ablation.

    The hook sits at vLLM's sampler and changes no weight, kernel or model
    code (paper Sec. 3.1). ``threshold`` is tau: 1.0 for every
    model, benchmark and GPU, set as a calibration (paper Sec. 3.4, Appendix
    C.4 "The threshold"). The GPU recompute is the MarginGate of paper Sec.
    4.1 and Appendix C.1 "Compared techniques" (bf16) and the ablation of
    Sec. 4.4 (fp32); the fixed rule is h of Eq. 2 with b = tau (Sec. 4.4,
    Appendix C.4), which forks at the threshold as Lemma 2 states (Sec. 2.2,
    Appendix A.2).
    """

    tau = validate_threshold(threshold)

    from xcalate.reference import install_reference

    # The CPU Reference of paper Sec. 3.3 and Appendix B.2 ("Configuration"):
    # one worker, the whole vocabulary (no GPU candidate set, top_k=0), fp32
    # scores, and escalation at margin <= tau ("margin" mode, Eq. 3).
    reference = install_reference(
        model_id=model_id,
        cpu_threads=cpu_threads,
        reference_workers=1,
        verification_mode="margin",
        raw_absolute_margin=tau,
        reference_score_lattice="fp32",
        reference_support_margin=fixed_rule_band,
        reference_candidate_top_k=0,
        forced_logit_margin=1.0,
        verification_generated_token_limit=0,
        reference_activation_lattice="none",
        reference_dtype=reference_dtype,
        reference_device=reference_device,
        local_files_only=local_files_only,
        log_verifications=log_decisions,
        lazy_reference_model=False,
    )
    controller = XcalateController(reference=reference, threshold=tau)
    # The reference installs disabled; Xcalate needs it to arbitrate.
    controller.set_enabled(True)
    return controller


def uninstall_xcalate(controller: XcalateController) -> None:
    from xcalate.reference import uninstall_reference

    controller.set_enabled(False)
    uninstall_reference(controller.reference)
