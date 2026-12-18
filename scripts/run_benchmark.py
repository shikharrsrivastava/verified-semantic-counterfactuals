#!/usr/bin/env python3
"""Equal-budget comparison & independent held-out audit runner (Proposal pp. 5-7).

Evaluates all five methods under identical operational budgets (B=12) on GPU,
caches every generated image/trial by (source_id, recipe_id, seed, prompt_mode)
so identical seeds are never recomputed, freezes all decisions, and runs the
shared independent audit (8 fresh target trials + 4 fresh controls).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vscfe.classifier import FrozenCUBClassifier, standardize_square_frame
from vscfe.config import AuditConfig, BetaDecisionConfig, BudgetConfig, ModelConfig
from vscfe.cub import load_binary_mask
from vscfe.decision_rules import (
    AllocationOutcome,
    BaseEditorPolicy,
    ConstrainedEditorPolicy,
    FixedAllocationPolicy,
    SequentialAllocationPolicy,
    TrialObservation,
    VisualSelectionPolicy,
)
from vscfe.editor import EditRecipe, StableDiffusionInpaintEditor
from vscfe.evaluation import aggregate_method_metrics, run_shared_audit
from vscfe.verification import HeuristicVisualVerifier, export_blinded_review_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run equal-budget benchmark & shared held-out audit."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "runs/benchmark"
    )
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--audit-targets", type=int, default=8)
    parser.add_argument("--audit-controls", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as fh:
        tasks: List[Dict[str, Any]] = json.load(fh)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.output_dir / "images"
    img_dir.mkdir(exist_ok=True)

    model_cfg = ModelConfig()
    clf = FrozenCUBClassifier(config=model_cfg, device=args.device)
    editor = StableDiffusionInpaintEditor(config=model_cfg, device=args.device)
    verifier = HeuristicVisualVerifier()

    budget_cfg = BudgetConfig(
        total_calls=args.budget,
        fixed_search_calls=4,
        fixed_repeat_calls=max(1, args.budget - 6),
        fixed_control_calls=2,
    )
    rule_cfg = BetaDecisionConfig()
    policies = [
        BaseEditorPolicy(budget_cfg),
        ConstrainedEditorPolicy(budget_cfg),
        VisualSelectionPolicy(budget_cfg),
        FixedAllocationPolicy(budget_cfg, rule_cfg, use_controls=True),
        SequentialAllocationPolicy(budget_cfg, rule_cfg, use_controls=True, use_early_stopping=True),
        SequentialAllocationPolicy(budget_cfg, rule_cfg, use_controls=False, use_early_stopping=True),
        SequentialAllocationPolicy(budget_cfg, rule_cfg, use_controls=True, use_early_stopping=False),
    ]

    # Preload tasks & recipes
    task_map: Dict[int, Dict[str, Any]] = {}
    for t in tasks:
        sid = int(t["source_id"])
        orig_pil = standardize_square_frame(
            Image.open(t["image_path"]), model_cfg.square_frame_size
        )
        orig_arr = np.asarray(orig_pil)
        orig_saved = img_dir / f"src{sid}_original.png"
        orig_pil.save(orig_saved)
        mask_arr = load_binary_mask(
            t["mask_path"],
            (model_cfg.square_frame_size, model_cfg.square_frame_size),
        )
        recipes = {}
        for r in t.get("recipes", [t]):
            rec = EditRecipe(
                recipe_id=str(r["recipe_id"]),
                part_name=str(r["part_name"]),
                source_colour=str(r["source_colour"]),
                target_colour=str(r["target_colour"]),
                protected_pattern=str(r.get("protected_pattern", "solid")),
            )
            recipes[rec.recipe_id] = rec
        task_map[sid] = {
            "raw": t,
            "orig_saved_path": str(orig_saved),
            "orig": orig_arr,
            "mask": mask_arr,
            "source_idx": int(t["source_class_idx"]),
            "target_idx": int(t["target_class_idx"]),
            "recipes": recipes,
        }

    # Cache trials by (source_id, recipe_id, seed, prompt_mode)
    trial_cache: Dict[Tuple[int, str, int, str], TrialObservation] = {}
    review_records: List[Dict[str, object]] = []

    def run_cached_trial(
        src_id: int, recipe_id: str, seed: int, prompt_mode: str
    ) -> TrialObservation:
        key = (src_id, recipe_id, seed, prompt_mode)
        if key in trial_cache:
            return trial_cache[key]

        entry = task_map[src_id]
        rec: EditRecipe = entry["recipes"][recipe_id]
        is_ctrl = prompt_mode == "control"
        if prompt_mode == "direct":
            prompt = rec.direct_prompt
        elif prompt_mode == "control":
            prompt = rec.control_prompt
        else:
            prompt = rec.constrained_prompt

        cand = editor.generate(
            original=entry["orig"],
            mask=entry["mask"],
            prompt=prompt,
            seed=seed,
            recipe_id=recipe_id,
            is_control=is_ctrl,
        )
        c_res = clf.classify(cand.image, entry["source_idx"], entry["target_idx"])
        v_res = verifier.verify(
            entry["orig"],
            cand.image,
            entry["mask"],
            source_colour=rec.source_colour,
            target_colour=rec.target_colour,
            is_control=is_ctrl,
        )
        img_path = img_dir / f"src{src_id}_{recipe_id}_{prompt_mode}_s{seed}.png"
        Image.fromarray(cand.image).save(img_path)

        obs = TrialObservation(
            call_index=0,
            phase="cached",
            recipe_id=recipe_id,
            seed=seed,
            is_control=is_ctrl,
            visual_verdict=v_res.verdict,
            target_flip=c_res.is_target_flip,
            target_score=c_res.target_logit,
            prompt_mode=prompt_mode,
        )
        trial_cache[key] = obs
        review_records.append(
            {
                "source_image_path": entry["orig_saved_path"],
                "edited_image_path": str(img_path),
                "requested_edit_text": f"Change {rec.part_name} from {rec.source_colour} to {rec.target_colour} (preserve {rec.protected_pattern})",
                "source_id": src_id,
                "method": "pooled",
                "recipe_id": recipe_id,
                "seed": seed,
                "is_control": is_ctrl,
                "target_flip": c_res.is_target_flip,
                "operational_verdict": v_res.verdict.value,
            }
        )
        return obs

    # Stage 1: Run all methods and freeze decisions
    frozen_outcomes: Dict[str, List[AllocationOutcome]] = {
        p.name: [] for p in policies
    }
    for sid, entry in task_map.items():
        rids = list(entry["recipes"].keys())
        for pol in policies:
            out = pol.run(
                source_id=sid,
                recipe_ids=rids,
                runner=lambda rid, sd, mode, s=sid: run_cached_trial(
                    s, rid, sd, mode
                ),
                base_seed=1000,
            )
            frozen_outcomes[pol.name].append(out)

    # Stage 2: Shared independent audit on fresh seeds strictly after freeze
    audit_cfg = AuditConfig(
        target_trials=args.audit_targets, control_trials=args.audit_controls
    )
    audit_cache = run_shared_audit(frozen_outcomes, run_cached_trial, audit_cfg)

    summaries = [
        aggregate_method_metrics(p.name, frozen_outcomes[p.name], audit_cache).__dict__
        for p in policies
    ]
    summary_path = args.output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    blind_csv, key_csv = export_blinded_review_manifest(
        review_records, args.output_dir / "blinded_human_review.csv"
    )
    print(f"Benchmark summary saved to: {summary_path}")
    print(f"Blinded human review sheet: {blind_csv} (private key: {key_csv})")


if __name__ == "__main__":
    main()
