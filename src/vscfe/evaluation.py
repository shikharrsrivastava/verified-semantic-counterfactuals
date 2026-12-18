"""Independent post-selection audit, outcome metrics, and bootstrap uncertainty.

Implements Proposal Pages 6-7:
  - Frozen decisions audited on fresh unseen seeds (8 target + 4 control).
  - Identical audit draws shared across methods ONLY after decisions freeze.
  - Explicit metrics: Visual validity (V/N), Repeatability (S/V), Verified
    success (S/N + raw hits), Specificity gap, unclear-case bounds, coverage,
    and source-level bootstrap confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .config import AuditConfig
from .decision_rules import AllocationOutcome, TrialObservation
from .verification import VisualVerdict


@dataclass(frozen=True)
class SourceAuditMetrics:
    """Held-out audit metrics for one (source_id, selected_recipe) pair."""

    source_id: int
    recipe_id: str
    prompt_mode: str
    n_target: int
    v_target: int
    s_target: int
    raw_target_hits: int
    unclear_target: int
    n_control: int
    v_control: int
    s_control: int
    unclear_control: int

    @property
    def visual_validity(self) -> float:
        return self.v_target / self.n_target if self.n_target > 0 else float("nan")

    @property
    def repeatability(self) -> Optional[float]:
        """S/V; undefined (None) if V == 0 (Proposal p. 6)."""
        return (self.s_target / self.v_target) if self.v_target > 0 else None

    @property
    def repeatability_bounds_with_unclear(self) -> Tuple[Optional[float], Optional[float]]:
        """Best- and worst-case S/V assigning unclear target trials to either outcome."""
        if self.v_target == 0 and self.unclear_target == 0:
            return (None, None)
        # Worst case: all unclear trials count as valid non-hits (or excluded if lower)
        denom_max = self.v_target + self.unclear_target
        worst_candidates = []
        best_candidates = []
        if self.v_target > 0:
            base = self.s_target / self.v_target
            worst_candidates.append(base)
            best_candidates.append(base)
        if denom_max > 0:
            worst_candidates.append(self.s_target / denom_max)
            best_candidates.append((self.s_target + self.unclear_target) / denom_max)
        return (min(worst_candidates), max(best_candidates))

    @property
    def verified_success(self) -> float:
        return self.s_target / self.n_target if self.n_target > 0 else float("nan")

    @property
    def raw_flip_rate(self) -> float:
        return (
            self.raw_target_hits / self.n_target
            if self.n_target > 0
            else float("nan")
        )

    @property
    def control_hit_rate(self) -> Optional[float]:
        return (self.s_control / self.v_control) if self.v_control > 0 else None

    @property
    def specificity_gap(self) -> Optional[float]:
        """(S/V) - (S_ctrl/V_ctrl); None if either denominator is zero."""
        if self.v_target == 0 or self.v_control == 0:
            return None
        return (self.s_target / self.v_target) - (self.s_control / self.v_control)


@dataclass(frozen=True)
class AuditSummary:
    """Method-level aggregated metrics across all source requests."""

    method: str
    total_requests: int
    accepted_requests: int
    abstained_requests: int
    coverage: float
    mean_calls_used: float
    mean_visual_validity: Optional[float]
    mean_repeatability: Optional[float]
    repeatability_ci95: Tuple[Optional[float], Optional[float]]
    mean_verified_success: Optional[float]
    mean_specificity_gap: Optional[float]
    undefined_repeatability_count: int
    undefined_specificity_count: int
    unclear_target_total: int
    unclear_control_total: int


def compute_source_metrics(
    source_id: int,
    recipe_id: str,
    prompt_mode: str,
    target_trials: Sequence[TrialObservation],
    control_trials: Sequence[TrialObservation],
) -> SourceAuditMetrics:
    """Compute Page 6 outcome metrics from independent audit trials."""
    v_t = sum(1 for o in target_trials if o.visual_verdict == VisualVerdict.VALID)
    s_t = sum(
        1
        for o in target_trials
        if o.visual_verdict == VisualVerdict.VALID and o.target_flip
    )
    raw_t = sum(1 for o in target_trials if o.target_flip)
    unc_t = sum(
        1 for o in target_trials if o.visual_verdict == VisualVerdict.UNCLEAR
    )

    v_c = sum(1 for o in control_trials if o.visual_verdict == VisualVerdict.VALID)
    s_c = sum(
        1
        for o in control_trials
        if o.visual_verdict == VisualVerdict.VALID and o.target_flip
    )
    unc_c = sum(
        1 for o in control_trials if o.visual_verdict == VisualVerdict.UNCLEAR
    )

    return SourceAuditMetrics(
        source_id=source_id,
        recipe_id=recipe_id,
        prompt_mode=prompt_mode,
        n_target=len(target_trials),
        v_target=v_t,
        s_target=s_t,
        raw_target_hits=raw_t,
        unclear_target=unc_t,
        n_control=len(control_trials),
        v_control=v_c,
        s_control=s_c,
        unclear_control=unc_c,
    )


def run_shared_audit(
    frozen_outcomes: Dict[str, Sequence[AllocationOutcome]],
    audit_runner: Callable[[int, str, int, str], TrialObservation],
    config: Optional[AuditConfig] = None,
) -> Dict[Tuple[int, str, str], SourceAuditMetrics]:
    """Audit distinct selected (source, recipe, prompt_mode) pairs AFTER freeze.

    Identical fresh audit draws are generated once per distinct selected triple
    and shared across all methods that selected it (Proposal p. 6).
    """
    cfg = config or AuditConfig()
    distinct_keys = sorted(
        {
            (
                out.source_id,
                out.selected_recipe_id,
                out.selected_prompt_mode or "constrained",
            )
            for outcomes in frozen_outcomes.values()
            for out in outcomes
            if out.accepted and out.selected_recipe_id is not None
        }
    )

    audit_cache: Dict[Tuple[int, str, str], SourceAuditMetrics] = {}
    stride = max(100, cfg.target_trials + cfg.control_trials)
    for src_id, recipe_id, prompt_mode in distinct_keys:
        base = cfg.audit_seed_offset + src_id * stride
        t_obs = [
            audit_runner(src_id, recipe_id, base + j, prompt_mode)
            for j in range(cfg.target_trials)
        ]
        c_obs = [
            audit_runner(
                src_id, recipe_id, base + cfg.target_trials + j, "control"
            )
            for j in range(cfg.control_trials)
        ]
        audit_cache[(src_id, recipe_id, prompt_mode)] = compute_source_metrics(
            source_id=src_id,
            recipe_id=recipe_id,
            prompt_mode=prompt_mode,
            target_trials=t_obs,
            control_trials=c_obs,
        )
    return audit_cache


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    """Source-level nonparametric bootstrap CI (Proposal p. 7)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (None, None)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


def aggregate_method_metrics(
    method: str,
    outcomes: Sequence[AllocationOutcome],
    audit_cache: Dict[Tuple[int, str, str], SourceAuditMetrics],
) -> AuditSummary:
    """Aggregate coverage, reliability, specificity gap, and cost for one method."""
    total = len(outcomes)
    accepted = [o for o in outcomes if o.accepted and o.selected_recipe_id]
    abstained = total - len(accepted)
    coverage = len(accepted) / total if total > 0 else 0.0
    mean_calls = (
        float(np.mean([o.calls_used for o in outcomes])) if total > 0 else 0.0
    )

    vis_vals: List[float] = []
    rep_vals: List[float] = []
    ver_vals: List[float] = []
    gap_vals: List[float] = []
    undef_rep = 0
    undef_gap = 0
    unc_t = 0
    unc_c = 0

    for o in accepted:
        key = (
            o.source_id,
            o.selected_recipe_id,
            o.selected_prompt_mode or "constrained",
        )
        m = audit_cache[key]
        vis_vals.append(m.visual_validity)
        ver_vals.append(m.verified_success)
        unc_t += m.unclear_target
        unc_c += m.unclear_control
        if m.repeatability is None:
            undef_rep += 1
        else:
            rep_vals.append(m.repeatability)
        if m.specificity_gap is None:
            undef_gap += 1
        else:
            gap_vals.append(m.specificity_gap)

    return AuditSummary(
        method=method,
        total_requests=total,
        accepted_requests=len(accepted),
        abstained_requests=abstained,
        coverage=coverage,
        mean_calls_used=mean_calls,
        mean_visual_validity=float(np.mean(vis_vals)) if vis_vals else None,
        mean_repeatability=float(np.mean(rep_vals)) if rep_vals else None,
        repeatability_ci95=bootstrap_mean_ci(rep_vals),
        mean_verified_success=float(np.mean(ver_vals)) if ver_vals else None,
        mean_specificity_gap=float(np.mean(gap_vals)) if gap_vals else None,
        undefined_repeatability_count=undef_rep,
        undefined_specificity_count=undef_gap,
        unclear_target_total=unc_t,
        unclear_control_total=unc_c,
    )
