#!/usr/bin/env python3
"""Reproduce all preliminary results exhibited in Research-Proposal.pdf (Page 3).

Runs offline on CPU in < 2 seconds using the authentic extracted artifacts in
`artifacts/preliminary/`. Optionally pass `--recheck-classifier` or `--cub-root`
to verify against the pinned ResNet-50 checkpoint and raw CUB-200-2011 files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vscfe.classifier import analyze_logits
from vscfe.cub import (
    build_image605_breast_mask,
    pick_eligible_species_representatives,
    read_cub_breast_table,
    read_cub_image_paths,
    screen_runner_up_pairs,
    summarize_breast_annotations,
)
from vscfe.verification import (
    colour_fraction_hsv,
    masked_gray_ssim,
    outside_rgb_drift,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce preliminary CUB-200-2011 results from Proposal Page 3."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/preliminary",
    )
    parser.add_argument(
        "--cub-root",
        type=Path,
        default=None,
        help="Optional local path to CUB_200_2011 to verify metadata rebuild.",
    )
    parser.add_argument(
        "--recheck-classifier",
        action="store_true",
        help="Download pinned ResNet-50 (92 MB) and verify saved logits on CPU.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save reproduced metrics as JSON.",
    )
    args = parser.parse_args()

    art = args.artifacts_dir
    data = np.load(art / "preliminary_arrays.npz")
    table = data["cub_train_breast_table"]
    scores73 = data["screen73_logits"]
    pilot_logits = data["pilot605_logits"]
    seeds = [int(s) for s in data["seeds"]]
    src_idx = int(data["source_class_idx"])
    tgt_idx = int(data["target_class_idx"])

    with open(art / "cub_class_names.json", "r", encoding="utf-8") as fh:
        class_names = json.load(fh)

    original = np.asarray(Image.open(art / "image605_original.png").convert("RGB"))
    mask = np.asarray(Image.open(art / "image605_mask.png").convert("L")) > 0
    edits = [
        np.asarray(Image.open(art / f"image605_seed_{s}.png").convert("RGB"))
        for s in seeds
    ]
    panel_images = [original] + edits
    tags = ["Original"] + [f"Seed {s}" for s in seeds]

    print("=" * 78)
    print("1. PRELIMINARY DIFFUSION RUN — CUB IMAGE 605 (Proposal Page 3)")
    print(f"   Source: {class_names[src_idx]} (idx={src_idx})")
    print(f"   Target: {class_names[tgt_idx]} (idx={tgt_idx})")
    print(f"   Mask pixels: {int(mask.sum())} ({100.0 * mask.mean():.2f}% of 384x384)")
    print("=" * 78)
    header = (
        f"{'Image':<10} {'Red %':>7} {'SSIM':>7} {'Out %':>7} "
        f"{'A logit':>8} {'B logit':>8} {'B prob':>8} {'B rank':>7}  {'Top-1 Label'}"
    )
    print(header)
    print("-" * len(header))

    pilot_rows = []
    for tag, img, logits in zip(tags, panel_images, pilot_logits):
        res = analyze_logits(logits, source_idx=src_idx, target_idx=tgt_idx)
        red_pct = 100.0 * colour_fraction_hsv(img, mask, "red")
        ssim_val = masked_gray_ssim(original, img, mask)
        out_pct = 100.0 * outside_rgb_drift(original, img, mask)
        print(
            f"{tag:<10} {red_pct:7.2f} {ssim_val:7.3f} {out_pct:7.2f} "
            f"{res.source_logit:8.3f} {res.target_logit:8.3f} "
            f"{100.0 * res.target_prob:7.2f}% {res.target_rank:7d}  "
            f"{class_names[res.top1_idx]}"
        )
        pilot_rows.append(
            {
                "image": tag,
                "red_pct": round(red_pct, 2),
                "gray_ssim": round(ssim_val, 3),
                "outside_drift_pct": round(out_pct, 2),
                "source_logit": round(res.source_logit, 3),
                "target_logit": round(res.target_logit, 3),
                "target_prob_pct": round(100.0 * res.target_prob, 2),
                "target_rank": res.target_rank,
                "top1_label": class_names[res.top1_idx],
                "target_flip": res.is_target_flip,
            }
        )

    flips = sum(1 for r in pilot_rows[1:] if r["target_flip"])
    print(f"\nTarget top-1 flips: {flips} of {len(edits)}")

    print("\n" + "=" * 78)
    print("2. CUB-200-2011 TRAINING BREAST ANNOTATION COUNTS (Certainty >= 3 & 4)")
    print("=" * 78)
    summaries = {}
    for cutoff in (3, 4):
        s = summarize_breast_annotations(table, min_certainty=cutoff)
        summaries[f"certainty_{cutoff}"] = s
        print(
            f"Cutoff >= {cutoff} | Training photos: {s['meta']['total_training_photos']} "
            f"| Visible breast: {s['meta']['visible_breast_point']}"
        )
        print(
            f"  Yellow: total={s['yellow']['total']:3d}, solid={s['yellow']['solid']:3d}, "
            f"striped={s['yellow']['striped']:2d}, spotted={s['yellow']['spotted']:2d}, "
            f"multi={s['yellow']['multi_coloured']:3d}"
        )
        print(
            f"  Red   : total={s['red']['total']:3d}, solid={s['red']['solid']:3d}, "
            f"striped={s['red']['striped']:2d}, spotted={s['red']['spotted']:2d}, "
            f"multi={s['red']['multi_coloured']:3d}"
        )

    print("\n" + "=" * 78)
    print("3. 73-IMAGE CLASSIFIER RUNNER-UP SCREEN (Proposal Page 3)")
    print("=" * 78)
    ids73 = pick_eligible_species_representatives(table)
    assert len(ids73) == len(scores73) == 73
    screen_results = {}
    for top_k in (2, 5):
        correct, pairs = screen_runner_up_pairs(
            table, ids73, scores73, class_names, support=3, top_k=top_k
        )
        screen_results[f"top_{top_k}"] = [p.__dict__ for p in pairs]
        print(
            f"\nMax rank {top_k}: {len(ids73)} images, {correct} matched source top-1, "
            f"{len(pairs)} candidate pairs:"
        )
        for p in pairs[:6]:
            print(
                f"  gap={p.score_gap:6.3f} | id={p.image_id:5d} | "
                f"{p.source_name} -> {p.target_name} (rank {p.target_rank}, n={p.supporting_images})"
            )

    row8855 = table[table[:, 0] == 8855][0]
    print(
        f"\nLabel audit note — CUB Image 8855: red code={int(row8855[4])}, "
        f"solid code={int(row8855[5])} (see artifacts/preliminary/image8855_label_check.jpg)"
    )

    if args.cub_root is not None:
        print("\nVerifying metadata rebuild against raw CUB_200_2011 directory...")
        rebuilt = read_cub_breast_table(args.cub_root)
        np.testing.assert_array_equal(rebuilt, table)
        img_paths = read_cub_image_paths(args.cub_root)
        src_im = Image.open(args.cub_root / "images" / img_paths[605]).convert("RGB")
        rebuilt_mask = build_image605_breast_mask(src_im.size)
        assert np.array_equal(rebuilt_mask, mask)
        print("  Exact match: 5,994-row table and 2,501-pixel mask verified.")

    if args.recheck_classifier:
        print("\nRechecking saved logits with pinned ResNet-50 checkpoint...")
        from vscfe.classifier import FrozenCUBClassifier

        clf = FrozenCUBClassifier(device="cpu", auto_download=True)
        rerun = clf.predict_logits(panel_images)
        max_diff = float(np.abs(pilot_logits - rerun).max())
        labels_match = bool(np.array_equal(rerun.argmax(1), pilot_logits.argmax(1)))
        print(f"  Max abs logit diff: {max_diff:.2e} | Top-1 labels match: {labels_match}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pilot_image_605": pilot_rows,
            "cub_breast_summaries": summaries,
            "runner_up_screen_73": screen_results,
        }
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report to {args.output_json}")


if __name__ == "__main__":
    main()
