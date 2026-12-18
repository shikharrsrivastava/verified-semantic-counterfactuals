#!/usr/bin/env python3
"""Inspect exact Beta posterior decision thresholds & simulate equal-budget policies.

Runs offline on CPU. Useful for checking Proposal Page 5 math (93.75% vs 68.75%)
and verifying how Base, Constrained, Visual-Selection, Fixed (4/6/2), and
Sequential policies behave under identical B=12 operational budgets + held-out
8-target / 4-control audits.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vscfe.config import AuditConfig, BetaDecisionConfig, BudgetConfig
from vscfe.decision_rules import (
    AllocationOutcome,
    BaseEditorPolicy,
    ConstrainedEditorPolicy,
    FixedAllocationPolicy,
    SequentialAllocationPolicy,
    TrialObservation,
    VisualSelectionPolicy,
    beta_posterior_prob_gt,
)
from vscfe.evaluation import aggregate_method_metrics, run_shared_audit
from vscfe.verification import VisualVerdict


def print_beta_table() -> None:
    print("=" * 72)
    print("EXACT BETA(1+s, 1+v-s) POSTERIOR PROBABILITY P(q > 0.50 | data)")
    print("Pilot rule (Proposal p. 5): v >= 3, P(q > 0.50) > 0.80, 0/2 control hits")
    print("=" * 72)
    print(f"{'v (valid)':>10} {'s (hits)':>10} {'P(q > 0.50)':>14} {'Clears 0.80?':>14}")
    print("-" * 52)
    for v in range(1, 8):
        for s in range(v + 1):
            p = beta_posterior_prob_gt(s, v, threshold=0.50)
            if v >= 3 and s >= v - 2:
                clears = "PASS" if (v >= 3 and p > 0.80) else "no"
                print(f"{v:10d} {s:10d} {100.0 * p:13.2f}% {clears:>14}")


def run_synthetic_protocol_check(n_sources: int = 80, seed: int = 7) -> None:
    """Dry-run the full Page 5-6 equal-budget & shared-audit pipeline (no GPU).

    NOTE: Synthetic simulation for software/protocol verification ONLY — not
    empirical CUB-200-2011 evidence.
    """
    source_profiles: Dict[int, Dict[str, float]] = {}
    for src in range(n_sources):
        regime = src % 4
        if regime == 0:
            source_profiles[src] = {
                "pv_direct": 0.45,
                "pv_const": 0.75,
                "pf_given_v": 0.85,
                "pf_given_inv": 0.30,
                "pv_ctrl": 0.90,
                "pf_ctrl": 0.02,
            }
        elif regime == 1:
            source_profiles[src] = {
                "pv_direct": 0.40,
                "pv_const": 0.70,
                "pf_given_v": 0.18,
                "pf_given_inv": 0.35,
                "pv_ctrl": 0.90,
                "pf_ctrl": 0.03,
            }
        elif regime == 2:
            source_profiles[src] = {
                "pv_direct": 0.50,
                "pv_const": 0.75,
                "pf_given_v": 0.80,
                "pf_given_inv": 0.50,
                "pv_ctrl": 0.90,
                "pf_ctrl": 0.70,
            }
        else:
            source_profiles[src] = {
                "pv_direct": 0.10,
                "pv_const": 0.25,
                "pf_given_v": 0.55,
                "pf_given_inv": 0.25,
                "pv_ctrl": 0.85,
                "pf_ctrl": 0.05,
            }

    mode_offsets = {"direct": 11, "constrained": 29, "control": 53}

    def simulate_trial(
        src_id: int, recipe_id: str, trial_seed: int, prompt_mode: str
    ) -> TrialObservation:
        prof = source_profiles[src_id]
        local_rng = np.random.default_rng(
            (src_id + 1) * 1_000_003
            + trial_seed * 97
            + mode_offsets.get(prompt_mode, 7)
            + seed
        )
        is_ctrl = prompt_mode == "control"
        if is_ctrl:
            valid = local_rng.random() < prof["pv_ctrl"]
            flip = local_rng.random() < prof["pf_ctrl"]
        else:
            pv = prof["pv_direct"] if prompt_mode == "direct" else prof["pv_const"]
            valid = local_rng.random() < pv
            pf = prof["pf_given_v"] if valid else prof["pf_given_inv"]
            flip = local_rng.random() < pf
        score = float(
            local_rng.uniform(4.0, 8.0) if flip else local_rng.uniform(-2.0, 3.0)
        )
        return TrialObservation(
            call_index=0,
            phase="audit",
            recipe_id=recipe_id,
            seed=trial_seed,
            is_control=is_ctrl,
            visual_verdict=VisualVerdict.VALID if valid else VisualVerdict.INVALID,
            target_flip=bool(flip),
            target_score=score,
            prompt_mode=prompt_mode,
        )

    budget = BudgetConfig(
        total_calls=12,
        fixed_search_calls=4,
        fixed_repeat_calls=6,
        fixed_control_calls=2,
    )
    rule = BetaDecisionConfig()
    policies = [
        BaseEditorPolicy(budget),
        ConstrainedEditorPolicy(budget),
        VisualSelectionPolicy(budget),
        FixedAllocationPolicy(budget, rule, use_controls=True),
        SequentialAllocationPolicy(
            budget, rule, use_controls=True, use_early_stopping=True
        ),
        SequentialAllocationPolicy(
            budget, rule, use_controls=False, use_early_stopping=True
        ),
    ]

    frozen: Dict[str, List[AllocationOutcome]] = {p.name: [] for p in policies}
    for src_id in range(n_sources):
        for pol in policies:
            out = pol.run(
                source_id=src_id,
                recipe_ids=["breast_red"],
                runner=lambda rid, sd, mode, s=src_id: simulate_trial(
                    s, rid, sd, mode
                ),
                base_seed=1000,
            )
            frozen[pol.name].append(out)

    audit_cache = run_shared_audit(
        frozen, simulate_trial, AuditConfig(target_trials=8, control_trials=4)
    )

    print("\n" + "=" * 96)
    print(
        f"SYNTHETIC PROTOCOL DRY-RUN ({n_sources} synthetic sources, B=12, Audit=8 target + 4 control)"
    )
    print("NOTE: Software verification only — NOT real CUB-200-2011 results.")
    print("=" * 96)
    print(
        f"{'Method':<34} {'Cov':>6} {'Calls':>6} {'V/N':>7} {'S/V':>7} "
        f"{'S/N':>7} {'SpecGap':>8} {'95% CI (S/V)':>16}"
    )
    print("-" * 96)
    for pol in policies:
        s = aggregate_method_metrics(pol.name, frozen[pol.name], audit_cache)
        fmt = lambda x: f"{100.0 * x:6.1f}%" if x is not None else "    n/a"
        ci = (
            f"[{100*s.repeatability_ci95[0]:.1f}%, {100*s.repeatability_ci95[1]:.1f}%]"
            if s.repeatability_ci95[0] is not None
            else "n/a"
        )
        print(
            f"{s.method:<34} {100*s.coverage:5.1f}% {s.mean_calls_used:6.2f} "
            f"{fmt(s.mean_visual_validity):>7} {fmt(s.mean_repeatability):>7} "
            f"{fmt(s.mean_verified_success):>7} {fmt(s.mean_specificity_gap):>8} {ci:>16}"
        )


if __name__ == "__main__":
    print_beta_table()
    run_synthetic_protocol_check()
