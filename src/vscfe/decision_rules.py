"""Equal-budget counterfactual selection, fixed splits, and sequential Bayesian rules.

Implements Proposal Page 5 ("How to spend twelve generations") and Page 6
("Equal-budget comparisons") with zero SciPy dependency for exact Beta math.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence
import numpy as np

from .config import BetaDecisionConfig, BudgetConfig
from .verification import VisualVerdict


@dataclass(frozen=True)
class TrialObservation:
    """Outcome of a single operational diffusion call (costs 1 unit of budget)."""

    call_index: int
    phase: str  # "search", "repeat", or "control"
    recipe_id: str
    seed: int
    is_control: bool
    visual_verdict: VisualVerdict
    target_flip: bool
    target_score: float
    prompt_mode: str = "constrained"  # "direct", "constrained", "control"


@dataclass
class AllocationOutcome:
    """Frozen decision produced by a method for one source request."""

    method: str
    source_id: int
    accepted: bool
    abstained: bool
    selected_recipe_id: Optional[str]
    selected_seed: Optional[int]
    selected_prompt_mode: Optional[str]
    calls_used: int
    valid_repeats: int
    repeat_hits: int
    valid_controls: int
    control_hits: int
    posterior_prob_gt_threshold: Optional[float]
    stop_reason: str
    first_hit_recipe_id: Optional[str] = None
    first_hit_seed: Optional[int] = None
    trace: List[TrialObservation] = field(default_factory=list)


# Callback signature: (recipe_id, seed, prompt_mode) -> TrialObservation
TrialRunner = Callable[[str, int, str], TrialObservation]


def beta_posterior_prob_gt(
    successes: int,
    trials: int,
    threshold: float = 0.50,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> float:
    """Exact posterior probability P(q > threshold | Beta(alpha+s, beta+v-s)).

    For integer a = alpha + s, b = beta + (v - s):
        P(q <= t) = I_t(a, b) = sum_{k=a}^{a+b-1} C(a+b-1, k) t^k (1-t)^{a+b-1-k}
        P(q > t)  = 1 - I_t(a, b) = sum_{k=0}^{a-1} C(a+b-1, k) t^k (1-t)^{a+b-1-k}

    Checks against Proposal Page 5:
        v=3, s=3, t=0.5 -> Beta(4, 1) -> P(q > 0.5) = 0.9375 (93.75%)
        v=3, s=2, t=0.5 -> Beta(3, 2) -> P(q > 0.5) = 0.6875 (68.75%)
    """
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"Invalid counts: successes={successes}, trials={trials}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Invalid threshold: {threshold}")

    a = prior_alpha + successes
    b = prior_beta + (trials - successes)

    if float(a).is_integer() and float(b).is_integer():
        ai, bi = int(a), int(b)
        n = ai + bi - 1
        prob_gt = 0.0
        for k in range(ai):
            prob_gt += (
                math.comb(n, k)
                * (threshold ** k)
                * ((1.0 - threshold) ** (n - k))
            )
        return float(min(max(prob_gt, 0.0), 1.0))

    # Numerical Simpson fallback for non-integer priors
    grid = np.linspace(threshold, 1.0, 2001)
    log_norm = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    eps = 1e-12
    g = np.clip(grid, eps, 1.0 - eps)
    pdf = np.exp((a - 1.0) * np.log(g) + (b - 1.0) * np.log(1.0 - g) - log_norm)
    return float(min(max(np.trapezoid(pdf, grid), 0.0), 1.0))


def decision_rule_passes(
    repeat_hits: int,
    valid_repeats: int,
    valid_controls: int,
    control_hits: int,
    rule: BetaDecisionConfig,
    use_controls: bool = True,
) -> Tuple[bool, float]:
    """Check whether current confirmation evidence passes the pilot rule."""
    prob = beta_posterior_prob_gt(
        successes=repeat_hits,
        trials=valid_repeats,
        threshold=rule.rate_threshold,
        prior_alpha=rule.prior_alpha,
        prior_beta=rule.prior_beta,
    )
    controls_ok = (
        True
        if not use_controls
        else (
            valid_controls >= rule.required_valid_controls
            and control_hits <= rule.max_control_target_hits
        )
    )
    passed = (
        valid_repeats >= rule.min_valid_repeats
        and prob > rule.posterior_prob_threshold
        and controls_ok
    )
    return passed, prob


def can_still_pass(
    repeat_hits: int,
    valid_repeats: int,
    valid_controls: int,
    control_hits: int,
    remaining_calls: int,
    rule: BetaDecisionConfig,
    use_controls: bool = True,
) -> bool:
    """Return False if even perfect remaining trials cannot pass the rule."""
    if use_controls and control_hits > rule.max_control_target_hits:
        return False

    controls_needed = (
        0
        if not use_controls
        else max(0, rule.required_valid_controls - valid_controls)
    )
    if remaining_calls < controls_needed:
        return False

    max_extra_repeats = remaining_calls - controls_needed
    best_v = valid_repeats + max_extra_repeats
    best_s = repeat_hits + max_extra_repeats
    if best_v < rule.min_valid_repeats:
        return False

    best_prob = beta_posterior_prob_gt(
        successes=best_s,
        trials=best_v,
        threshold=rule.rate_threshold,
        prior_alpha=rule.prior_alpha,
        prior_beta=rule.prior_beta,
    )
    return best_prob > rule.posterior_prob_threshold


class BaseEditorPolicy:
    """Direct prompt, spend full budget B, rank by target score (+ track first-hit)."""

    name = "base_editor"
    _prompt_mode = "direct"

    def __init__(self, budget: Optional[BudgetConfig] = None) -> None:
        self.budget = budget or BudgetConfig()

    def run(
        self,
        source_id: int,
        recipe_ids: Sequence[str],
        runner: TrialRunner,
        base_seed: int = 1000,
    ) -> AllocationOutcome:
        if not recipe_ids:
            raise ValueError("recipe_ids must be non-empty.")
        trace: List[TrialObservation] = []
        hits: List[TrialObservation] = []

        for idx in range(self.budget.total_calls):
            rid = recipe_ids[idx % len(recipe_ids)]
            obs = runner(rid, base_seed + idx, self._prompt_mode)
            obs = TrialObservation(
                call_index=idx + 1,
                phase="search",
                recipe_id=obs.recipe_id,
                seed=obs.seed,
                is_control=False,
                visual_verdict=obs.visual_verdict,
                target_flip=obs.target_flip,
                target_score=obs.target_score,
                prompt_mode=self._prompt_mode,
            )
            trace.append(obs)
            if obs.target_flip:
                hits.append(obs)

        if not hits:
            return AllocationOutcome(
                method=self.name,
                source_id=source_id,
                accepted=False,
                abstained=True,
                selected_recipe_id=None,
                selected_seed=None,
                selected_prompt_mode=None,
                calls_used=len(trace),
                valid_repeats=0,
                repeat_hits=0,
                valid_controls=0,
                control_hits=0,
                posterior_prob_gt_threshold=None,
                stop_reason="no_target_hit",
                trace=trace,
            )

        best = max(hits, key=lambda o: o.target_score)
        first = hits[0]
        return AllocationOutcome(
            method=self.name,
            source_id=source_id,
            accepted=True,
            abstained=False,
            selected_recipe_id=best.recipe_id,
            selected_seed=best.seed,
            selected_prompt_mode=self._prompt_mode,
            calls_used=len(trace),
            valid_repeats=0,
            repeat_hits=0,
            valid_controls=0,
            control_hits=0,
            posterior_prob_gt_threshold=None,
            stop_reason="best_target_hit",
            first_hit_recipe_id=first.recipe_id,
            first_hit_seed=first.seed,
            trace=trace,
        )


class ConstrainedEditorPolicy(BaseEditorPolicy):
    """Preservation prompt, spend full budget B, rank by target score."""

    name = "constrained_editor"
    _prompt_mode = "constrained"


class VisualSelectionPolicy:
    """Constrained prompt + individual visual pass + target hit; 0 confirmation calls."""

    name = "visual_selection"

    def __init__(self, budget: Optional[BudgetConfig] = None) -> None:
        self.budget = budget or BudgetConfig()

    def run(
        self,
        source_id: int,
        recipe_ids: Sequence[str],
        runner: TrialRunner,
        base_seed: int = 1000,
    ) -> AllocationOutcome:
        if not recipe_ids:
            raise ValueError("recipe_ids must be non-empty.")
        trace: List[TrialObservation] = []
        compliant_hits: List[TrialObservation] = []

        for idx in range(self.budget.total_calls):
            rid = recipe_ids[idx % len(recipe_ids)]
            obs = runner(rid, base_seed + idx, "constrained")
            obs = TrialObservation(
                call_index=idx + 1,
                phase="search",
                recipe_id=obs.recipe_id,
                seed=obs.seed,
                is_control=False,
                visual_verdict=obs.visual_verdict,
                target_flip=obs.target_flip,
                target_score=obs.target_score,
                prompt_mode="constrained",
            )
            trace.append(obs)
            if obs.visual_verdict == VisualVerdict.VALID and obs.target_flip:
                compliant_hits.append(obs)

        if not compliant_hits:
            return AllocationOutcome(
                method=self.name,
                source_id=source_id,
                accepted=False,
                abstained=True,
                selected_recipe_id=None,
                selected_seed=None,
                selected_prompt_mode=None,
                calls_used=len(trace),
                valid_repeats=0,
                repeat_hits=0,
                valid_controls=0,
                control_hits=0,
                posterior_prob_gt_threshold=None,
                stop_reason="no_compliant_hit",
                trace=trace,
            )

        best = max(compliant_hits, key=lambda o: o.target_score)
        first = compliant_hits[0]
        return AllocationOutcome(
            method=self.name,
            source_id=source_id,
            accepted=True,
            abstained=False,
            selected_recipe_id=best.recipe_id,
            selected_seed=best.seed,
            selected_prompt_mode="constrained",
            calls_used=len(trace),
            valid_repeats=0,
            repeat_hits=0,
            valid_controls=0,
            control_hits=0,
            posterior_prob_gt_threshold=None,
            stop_reason="best_compliant_hit",
            first_hit_recipe_id=first.recipe_id,
            first_hit_seed=first.seed,
            trace=trace,
        )


class FixedAllocationPolicy:
    """Fixed 4 search / 6 fresh repeats / 2 controls split (Proposal p. 5)."""

    def __init__(
        self,
        budget: Optional[BudgetConfig] = None,
        rule: Optional[BetaDecisionConfig] = None,
        use_controls: bool = True,
    ) -> None:
        self.budget = budget or BudgetConfig()
        self.rule = rule or BetaDecisionConfig()
        self.use_controls = use_controls
        self.name = (
            "fixed_allocation"
            if use_controls
            else "fixed_allocation_no_controls"
        )

    def run(
        self,
        source_id: int,
        recipe_ids: Sequence[str],
        runner: TrialRunner,
        base_seed: int = 1000,
    ) -> AllocationOutcome:
        if not recipe_ids:
            raise ValueError("recipe_ids must be non-empty.")
        trace: List[TrialObservation] = []
        compliant_hits: List[TrialObservation] = []
        call_idx = 0

        # Phase 1: Fixed search calls
        for s_idx in range(self.budget.fixed_search_calls):
            rid = recipe_ids[s_idx % len(recipe_ids)]
            obs = runner(rid, base_seed + call_idx, "constrained")
            call_idx += 1
            obs = TrialObservation(
                call_index=call_idx,
                phase="search",
                recipe_id=obs.recipe_id,
                seed=obs.seed,
                is_control=False,
                visual_verdict=obs.visual_verdict,
                target_flip=obs.target_flip,
                target_score=obs.target_score,
                prompt_mode="constrained",
            )
            trace.append(obs)
            if obs.visual_verdict == VisualVerdict.VALID and obs.target_flip:
                compliant_hits.append(obs)

        if not compliant_hits:
            return AllocationOutcome(
                method=self.name,
                source_id=source_id,
                accepted=False,
                abstained=True,
                selected_recipe_id=None,
                selected_seed=None,
                selected_prompt_mode=None,
                calls_used=call_idx,
                valid_repeats=0,
                repeat_hits=0,
                valid_controls=0,
                control_hits=0,
                posterior_prob_gt_threshold=None,
                stop_reason="no_discovery_hit_in_search",
                trace=trace,
            )

        winner = max(compliant_hits, key=lambda o: o.target_score)

        # Phase 2: Fresh repeats (strictly excluding discovery images)
        valid_repeats = 0
        repeat_hits = 0
        n_repeats = (
            self.budget.fixed_repeat_calls
            if self.use_controls
            else self.budget.fixed_repeat_calls + self.budget.fixed_control_calls
        )
        for _ in range(n_repeats):
            obs = runner(winner.recipe_id, base_seed + call_idx, "constrained")
            call_idx += 1
            obs = TrialObservation(
                call_index=call_idx,
                phase="repeat",
                recipe_id=obs.recipe_id,
                seed=obs.seed,
                is_control=False,
                visual_verdict=obs.visual_verdict,
                target_flip=obs.target_flip,
                target_score=obs.target_score,
                prompt_mode="constrained",
            )
            trace.append(obs)
            if obs.visual_verdict == VisualVerdict.VALID:
                valid_repeats += 1
                if obs.target_flip:
                    repeat_hits += 1

        # Phase 3: Matched preservation controls
        valid_controls = 0
        control_hits = 0
        if self.use_controls:
            for _ in range(self.budget.fixed_control_calls):
                obs = runner(winner.recipe_id, base_seed + call_idx, "control")
                call_idx += 1
                obs = TrialObservation(
                    call_index=call_idx,
                    phase="control",
                    recipe_id=obs.recipe_id,
                    seed=obs.seed,
                    is_control=True,
                    visual_verdict=obs.visual_verdict,
                    target_flip=obs.target_flip,
                    target_score=obs.target_score,
                    prompt_mode="control",
                )
                trace.append(obs)
                if obs.visual_verdict == VisualVerdict.VALID:
                    valid_controls += 1
                    if obs.target_flip:
                        control_hits += 1

        passed, prob = decision_rule_passes(
            repeat_hits=repeat_hits,
            valid_repeats=valid_repeats,
            valid_controls=valid_controls,
            control_hits=control_hits,
            rule=self.rule,
            use_controls=self.use_controls,
        )
        return AllocationOutcome(
            method=self.name,
            source_id=source_id,
            accepted=passed,
            abstained=not passed,
            selected_recipe_id=winner.recipe_id if passed else None,
            selected_seed=winner.seed if passed else None,
            selected_prompt_mode="constrained" if passed else None,
            calls_used=call_idx,
            valid_repeats=valid_repeats,
            repeat_hits=repeat_hits,
            valid_controls=valid_controls,
            control_hits=control_hits,
            posterior_prob_gt_threshold=prob,
            stop_reason="passed_fixed_rule" if passed else "abstained_fixed_rule",
            first_hit_recipe_id=compliant_hits[0].recipe_id,
            first_hit_seed=compliant_hits[0].seed,
            trace=trace,
        )


class SequentialAllocationPolicy:
    """Sequential search + alternating confirmation + Beta early/futility stop.

    Matches Proposal Page 5 exactly:
      - Search: cycle allowed instructions; reserve first compliant hit and move
        to confirmation. Stop searching if fewer than `min_confirm_calls` (5 by
        default: 3 repeats + 2 controls) would remain after another search call.
      - Optional multi-instruction variant (`full_first_round=True`): test one
        search round per instruction (for 2-4 instructions) and prioritize the
        highest-scoring compliant hit before confirming.
      - Confirm: alternate fresh repeats and matched preserve controls until
        `required_valid_controls` valid controls exist, then spend remaining
        calls on repeats.
      - Decide/Stop: return as soon as the Beta rule passes; stop early for
        futility if even perfect remaining trials cannot pass; abstain at cap.
    """

    def __init__(
        self,
        budget: Optional[BudgetConfig] = None,
        rule: Optional[BetaDecisionConfig] = None,
        use_controls: bool = True,
        use_early_stopping: bool = True,
        full_first_round: bool = False,
    ) -> None:
        self.budget = budget or BudgetConfig()
        self.rule = rule or BetaDecisionConfig()
        self.use_controls = use_controls
        self.use_early_stopping = use_early_stopping
        self.full_first_round = full_first_round

        suffix = ""
        if not use_controls:
            suffix += "_no_controls"
        if not use_early_stopping:
            suffix += "_no_early_stop"
        if full_first_round:
            suffix += "_round1"
        self.name = f"sequential_allocation{suffix}"

    @property
    def min_confirm_calls(self) -> int:
        ctrl = self.rule.required_valid_controls if self.use_controls else 0
        return self.rule.min_valid_repeats + ctrl

    def run(
        self,
        source_id: int,
        recipe_ids: Sequence[str],
        runner: TrialRunner,
        base_seed: int = 1000,
    ) -> AllocationOutcome:
        if not recipe_ids:
            raise ValueError("recipe_ids must be non-empty.")
        trace: List[TrialObservation] = []
        compliant_hits: List[TrialObservation] = []
        call_idx = 0
        cap = self.budget.total_calls

        # Phase 1: Search
        max_search_calls = max(0, cap - self.min_confirm_calls)
        search_round_limit = (
            min(len(recipe_ids), max_search_calls)
            if (self.full_first_round and len(recipe_ids) > 1)
            else 1
        )

        for s_idx in range(max_search_calls):
            rid = recipe_ids[s_idx % len(recipe_ids)]
            obs = runner(rid, base_seed + call_idx, "constrained")
            call_idx += 1
            obs = TrialObservation(
                call_index=call_idx,
                phase="search",
                recipe_id=obs.recipe_id,
                seed=obs.seed,
                is_control=False,
                visual_verdict=obs.visual_verdict,
                target_flip=obs.target_flip,
                target_score=obs.target_score,
                prompt_mode="constrained",
            )
            trace.append(obs)
            if obs.visual_verdict == VisualVerdict.VALID and obs.target_flip:
                compliant_hits.append(obs)
            if compliant_hits and call_idx >= search_round_limit:
                break

        if not compliant_hits:
            return AllocationOutcome(
                method=self.name,
                source_id=source_id,
                accepted=False,
                abstained=True,
                selected_recipe_id=None,
                selected_seed=None,
                selected_prompt_mode=None,
                calls_used=call_idx,
                valid_repeats=0,
                repeat_hits=0,
                valid_controls=0,
                control_hits=0,
                posterior_prob_gt_threshold=None,
                stop_reason="no_compliant_hit_before_search_cutoff",
                trace=trace,
            )

        winner = max(compliant_hits, key=lambda o: o.target_score)

        # Phase 2: Alternating Confirmation (repeats + matched controls)
        valid_repeats = 0
        repeat_hits = 0
        valid_controls = 0
        control_hits = 0
        next_is_control = False  # start confirmation with a repeat, then alternate

        while call_idx < cap:
            remaining = cap - call_idx
            if self.use_early_stopping and not can_still_pass(
                repeat_hits=repeat_hits,
                valid_repeats=valid_repeats,
                valid_controls=valid_controls,
                control_hits=control_hits,
                remaining_calls=remaining,
                rule=self.rule,
                use_controls=self.use_controls,
            ):
                prob = beta_posterior_prob_gt(
                    repeat_hits,
                    valid_repeats,
                    self.rule.rate_threshold,
                    self.rule.prior_alpha,
                    self.rule.prior_beta,
                )
                return AllocationOutcome(
                    method=self.name,
                    source_id=source_id,
                    accepted=False,
                    abstained=True,
                    selected_recipe_id=None,
                    selected_seed=None,
                    selected_prompt_mode=None,
                    calls_used=call_idx,
                    valid_repeats=valid_repeats,
                    repeat_hits=repeat_hits,
                    valid_controls=valid_controls,
                    control_hits=control_hits,
                    posterior_prob_gt_threshold=prob,
                    stop_reason="early_stop_futility",
                    first_hit_recipe_id=compliant_hits[0].recipe_id,
                    first_hit_seed=compliant_hits[0].seed,
                    trace=trace,
                )

            need_control = (
                self.use_controls
                and valid_controls < self.rule.required_valid_controls
            )
            # If only enough calls remain to finish controls, prioritize control
            controls_left = (
                max(0, self.rule.required_valid_controls - valid_controls)
                if self.use_controls
                else 0
            )
            run_control = need_control and (
                next_is_control or remaining <= controls_left
            )

            if run_control:
                obs = runner(winner.recipe_id, base_seed + call_idx, "control")
                call_idx += 1
                obs = TrialObservation(
                    call_index=call_idx,
                    phase="control",
                    recipe_id=obs.recipe_id,
                    seed=obs.seed,
                    is_control=True,
                    visual_verdict=obs.visual_verdict,
                    target_flip=obs.target_flip,
                    target_score=obs.target_score,
                    prompt_mode="control",
                )
                trace.append(obs)
                if obs.visual_verdict == VisualVerdict.VALID:
                    valid_controls += 1
                    if obs.target_flip:
                        control_hits += 1
                next_is_control = False
            else:
                obs = runner(
                    winner.recipe_id, base_seed + call_idx, "constrained"
                )
                call_idx += 1
                obs = TrialObservation(
                    call_index=call_idx,
                    phase="repeat",
                    recipe_id=obs.recipe_id,
                    seed=obs.seed,
                    is_control=False,
                    visual_verdict=obs.visual_verdict,
                    target_flip=obs.target_flip,
                    target_score=obs.target_score,
                    prompt_mode="constrained",
                )
                trace.append(obs)
                if obs.visual_verdict == VisualVerdict.VALID:
                    valid_repeats += 1
                    if obs.target_flip:
                        repeat_hits += 1
                next_is_control = True

            passed, prob = decision_rule_passes(
                repeat_hits=repeat_hits,
                valid_repeats=valid_repeats,
                valid_controls=valid_controls,
                control_hits=control_hits,
                rule=self.rule,
                use_controls=self.use_controls,
            )
            if self.use_early_stopping and passed:
                return AllocationOutcome(
                    method=self.name,
                    source_id=source_id,
                    accepted=True,
                    abstained=False,
                    selected_recipe_id=winner.recipe_id,
                    selected_seed=winner.seed,
                    selected_prompt_mode="constrained",
                    calls_used=call_idx,
                    valid_repeats=valid_repeats,
                    repeat_hits=repeat_hits,
                    valid_controls=valid_controls,
                    control_hits=control_hits,
                    posterior_prob_gt_threshold=prob,
                    stop_reason="early_stop_accepted",
                    first_hit_recipe_id=compliant_hits[0].recipe_id,
                    first_hit_seed=compliant_hits[0].seed,
                    trace=trace,
                )

        # At cap
        passed, prob = decision_rule_passes(
            repeat_hits=repeat_hits,
            valid_repeats=valid_repeats,
            valid_controls=valid_controls,
            control_hits=control_hits,
            rule=self.rule,
            use_controls=self.use_controls,
        )
        return AllocationOutcome(
            method=self.name,
            source_id=source_id,
            accepted=passed,
            abstained=not passed,
            selected_recipe_id=winner.recipe_id if passed else None,
            selected_seed=winner.seed if passed else None,
            selected_prompt_mode="constrained" if passed else None,
            calls_used=call_idx,
            valid_repeats=valid_repeats,
            repeat_hits=repeat_hits,
            valid_controls=valid_controls,
            control_hits=control_hits,
            posterior_prob_gt_threshold=prob,
            stop_reason="accepted_at_cap" if passed else "abstained_at_cap",
            first_hit_recipe_id=compliant_hits[0].recipe_id,
            first_hit_seed=compliant_hits[0].seed,
            trace=trace,
        )
