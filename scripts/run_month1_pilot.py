#!/usr/bin/env python3
"""Month 1 feasibility baseline runner (Proposal Page 7).

Protocol:
  - 12 development birds (disjoint from final evaluation sources).
  - 6 target edits + 2 preservation controls per bird (up to 96 diffusion calls).
  - Logs raw flips, visually compliant flips, GPU latency, and evaluates the
    Month 1 decision gate (< 3 birds with a compliant hit -> review scope).

Run on Colab / Kaggle GPU with a local CUB_200_2011 directory and a JSON task
manifest specifying source IDs, target class indices, masks, and recipes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vscfe.classifier import FrozenCUBClassifier, standardize_square_frame
from vscfe.config import ModelConfig, PilotConfig
from vscfe.cub import load_binary_mask
from vscfe.editor import EditRecipe, StableDiffusionInpaintEditor
from vscfe.verification import HeuristicVisualVerifier, VisualVerdict


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError("Task manifest must be a non-empty JSON list.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Month 1 12-bird feasibility pilot on GPU (Proposal p. 7)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSON list of development bird tasks (see configs/example_manifest.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "runs/month1_pilot",
    )
    parser.add_argument("--base-seed", type=int, default=100)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    pilot_cfg = PilotConfig()
    model_cfg = ModelConfig()
    tasks = load_manifest(args.manifest)[: pilot_cfg.num_dev_birds]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.output_dir / "images"
    img_dir.mkdir(exist_ok=True)

    clf = FrozenCUBClassifier(config=model_cfg, device=args.device)
    editor = StableDiffusionInpaintEditor(config=model_cfg, device=args.device)
    verifier = HeuristicVisualVerifier()

    bird_summaries = []
    birds_with_compliant_hit = 0

    for task in tasks:
        src_id = int(task["source_id"])
        src_idx = int(task["source_class_idx"])
        tgt_idx = int(task["target_class_idx"])

        orig_pil = standardize_square_frame(
            Image.open(task["image_path"]), model_cfg.square_frame_size
        )
        orig_arr = np.asarray(orig_pil)
        mask_arr = load_binary_mask(
            task["mask_path"],
            (model_cfg.square_frame_size, model_cfg.square_frame_size),
        )

        recipe = EditRecipe(
            recipe_id=str(task["recipe_id"]),
            part_name=str(task["part_name"]),
            source_colour=str(task["source_colour"]),
            target_colour=str(task["target_colour"]),
            protected_pattern=str(task.get("protected_pattern", "solid")),
        )

        orig_res = clf.classify(orig_arr, src_idx, tgt_idx)
        target_records = []
        control_records = []

        # 6 target edit attempts
        for k in range(pilot_cfg.target_attempts_per_bird):
            seed = args.base_seed + k
            cand = editor.generate(
                original=orig_arr,
                mask=mask_arr,
                prompt=recipe.constrained_prompt,
                seed=seed,
                recipe_id=recipe.recipe_id,
                is_control=False,
            )
            c_res = clf.classify(cand.image, src_idx, tgt_idx)
            v_res = verifier.verify(
                orig_arr,
                cand.image,
                mask_arr,
                source_colour=recipe.source_colour,
                target_colour=recipe.target_colour,
                is_control=False,
            )
            out_path = img_dir / f"src{src_id}_{recipe.recipe_id}_target_s{seed}.png"
            Image.fromarray(cand.image).save(out_path)
            target_records.append(
                {
                    "seed": seed,
                    "image_path": str(out_path),
                    "verdict": v_res.verdict.value,
                    "verdict_reason": v_res.reason,
                    "target_flip": c_res.is_target_flip,
                    "target_rank": c_res.target_rank,
                    "target_prob": round(c_res.target_prob, 5),
                    "runtime_sec": round(cand.runtime_sec, 3),
                }
            )

        # 2 matched preservation controls
        for k in range(pilot_cfg.control_attempts_per_bird):
            seed = args.base_seed + 1000 + k
            cand = editor.generate(
                original=orig_arr,
                mask=mask_arr,
                prompt=recipe.control_prompt,
                seed=seed,
                recipe_id=recipe.recipe_id,
                is_control=True,
            )
            c_res = clf.classify(cand.image, src_idx, tgt_idx)
            v_res = verifier.verify(
                orig_arr,
                cand.image,
                mask_arr,
                source_colour=recipe.source_colour,
                target_colour=recipe.target_colour,
                is_control=True,
            )
            out_path = img_dir / f"src{src_id}_{recipe.recipe_id}_ctrl_s{seed}.png"
            Image.fromarray(cand.image).save(out_path)
            control_records.append(
                {
                    "seed": seed,
                    "image_path": str(out_path),
                    "verdict": v_res.verdict.value,
                    "target_flip": c_res.is_target_flip,
                    "target_rank": c_res.target_rank,
                    "runtime_sec": round(cand.runtime_sec, 3),
                }
            )

        compliant_hits = sum(
            1
            for r in target_records
            if r["verdict"] == VisualVerdict.VALID.value and r["target_flip"]
        )
        raw_hits = sum(1 for r in target_records if r["target_flip"])
        if compliant_hits > 0:
            birds_with_compliant_hit += 1

        bird_summaries.append(
            {
                "source_id": src_id,
                "recipe_id": recipe.recipe_id,
                "original_top1_correct": orig_res.top1_idx == src_idx,
                "original_target_rank": orig_res.target_rank,
                "raw_hits": raw_hits,
                "compliant_hits": compliant_hits,
                "target_records": target_records,
                "control_records": control_records,
            }
        )

    gate_passed = birds_with_compliant_hit >= pilot_cfg.min_compliant_hit_birds
    report = {
        "num_birds_evaluated": len(tasks),
        "birds_with_compliant_hit": birds_with_compliant_hit,
        "month1_gate_threshold": pilot_cfg.min_compliant_hit_birds,
        "month1_gate_passed": gate_passed,
        "total_diffusion_calls": editor.generation_calls,
        "total_classifier_queries": clf.query_count,
        "total_verifier_queries": verifier.query_count,
        "birds": bird_summaries,
    }
    report_path = args.output_dir / "month1_pilot_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Month 1 pilot report to {report_path}")
    print(
        f"Compliant-hit birds: {birds_with_compliant_hit}/{len(tasks)} "
        f"(gate >= {pilot_cfg.min_compliant_hit_birds} -> "
        f"{'PROCEED' if gate_passed else 'REVIEW SCOPE WITH SUPERVISORS'})"
    )


if __name__ == "__main__":
    main()
