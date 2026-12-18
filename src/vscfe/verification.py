"""Visual compliance metrics, operational verifiers, and blinded audit helpers."""

from __future__ import annotations

import csv
import enum
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image


class VisualVerdict(str, enum.Enum):
    """Tri-state visual verdict (Proposal p. 6: unclear cases tracked separately)."""

    VALID = "valid"
    INVALID = "invalid"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class VisualMeasurements:
    """Low-level measurements computed independently of classifier logits."""

    target_colour_fraction: float
    inside_gray_ssim: float
    outside_rgb_drift: float
    outside_gray_ssim: float
    outside_lpips: Optional[float] = None


@dataclass(frozen=True)
class VisualVerificationResult:
    """Operational visual verifier output (independent of classifier f)."""

    verdict: VisualVerdict
    measurements: VisualMeasurements
    reason: str = ""


def colour_fraction_hsv(
    img: np.ndarray, mask: np.ndarray, colour: str = "red"
) -> float:
    """Fraction of masked pixels falling in a coarse Pillow HSV band.

    For `colour="red"`, matches the exact preliminary diagnostic formula:
        ((h <= 11) | (h >= 245)) & (s >= 76) & (v >= 51)
    """
    hsv = np.asarray(Image.fromarray(img).convert("HSV"))
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    colour = colour.lower()
    if colour == "red":
        hits = ((h <= 11) | (h >= 245)) & (s >= 76) & (v >= 51)
    elif colour == "yellow":
        hits = (h >= 22) & (h <= 48) & (s >= 76) & (v >= 51)
    elif colour == "orange":
        hits = (h >= 12) & (h <= 25) & (s >= 76) & (v >= 51)
    elif colour == "blue":
        hits = (h >= 135) & (h <= 185) & (s >= 60) & (v >= 45)
    elif colour == "black":
        hits = v <= 55
    elif colour == "white":
        hits = (s <= 45) & (v >= 190)
    else:
        raise ValueError(f"Unsupported colour band: {colour}")
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        return float("nan")
    return float(hits[mask_bool].mean())


def masked_gray_ssim(
    img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray, window: int = 7
) -> float:
    """Mean grayscale SSIM over window x window patches entirely inside `mask`."""
    mask_bool = np.asarray(mask, dtype=bool)
    if (
        mask_bool.ndim != 2
        or mask_bool.shape[0] < window
        or mask_bool.shape[1] < window
    ):
        return float("nan")
    win_mask = np.lib.stride_tricks.sliding_window_view(
        mask_bool, (window, window)
    )
    use = win_mask.all(axis=(-1, -2))
    if not np.any(use):
        return float("nan")

    def _patches(img: np.ndarray) -> np.ndarray:
        gray = np.asarray(Image.fromarray(img).convert("L"))
        wins = np.lib.stride_tricks.sliding_window_view(gray, (window, window))
        return wins[use].reshape(-1, window * window).astype(np.float64)

    x, y = _patches(img_a), _patches(img_b)
    u, v = x.mean(axis=1), y.mean(axis=1)
    denom = float(window * window - 1)
    cov = ((x - u[:, None]) * (y - v[:, None])).sum(axis=1) / denom
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    val = (2.0 * u * v + c1) * (2.0 * cov + c2) / (
        (u * u + v * v + c1) * (x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1) + c2)
    )
    return float(val.mean())


def outside_rgb_drift(
    original: np.ndarray, edited: np.ndarray, mask: np.ndarray
) -> float:
    """Mean absolute RGB difference outside `mask`, normalized to [0, 1]."""
    inv = ~np.asarray(mask, dtype=bool)
    if not np.any(inv):
        return float("nan")
    diff = np.abs(edited.astype(np.float64) - original.astype(np.float64))
    return float(diff[inv].mean() / 255.0)


def compute_visual_measurements(
    original: np.ndarray,
    edited: np.ndarray,
    mask: np.ndarray,
    target_colour: str = "red",
    lpips_fn=None,
) -> VisualMeasurements:
    """Compute all low-level visual preservation and colour metrics."""
    inv_mask = ~np.asarray(mask, dtype=bool)
    lpips_val = None
    if lpips_fn is not None:
        lpips_val = float(lpips_fn(original, edited, inv_mask))
    return VisualMeasurements(
        target_colour_fraction=colour_fraction_hsv(edited, mask, target_colour),
        inside_gray_ssim=masked_gray_ssim(original, edited, mask),
        outside_rgb_drift=outside_rgb_drift(original, edited, mask),
        outside_gray_ssim=masked_gray_ssim(original, edited, inv_mask),
        outside_lpips=lpips_val,
    )


class HeuristicVisualVerifier:
    """Preliminary heuristic operational verifier (Proposal p. 4).

    Uses coarse HSV colour-band thresholds, inside/outside grayscale SSIM, and
    outside RGB drift as an initial operational check. It does NOT yet include
    trained crop attribute classifiers, pattern-preservation verification (e.g.,
    solid vs. striped), masked LPIPS, or the separate frozen VLM audit.
    Thresholds should be calibrated strictly on development images before
    freezing for Month 3 held-out testing.
    """

    def __init__(
        self,
        min_target_colour_frac: float = 0.25,
        unclear_colour_band: Tuple[float, float] = (0.15, 0.25),
        min_inside_ssim: float = 0.35,
        max_outside_drift: float = 0.04,
        min_outside_ssim: float = 0.90,
        min_control_ssim: float = 0.65,
    ) -> None:
        lo, hi = unclear_colour_band
        if not (0.0 <= lo <= hi <= min_target_colour_frac <= 1.0):
            raise ValueError(
                "Expected 0 <= unclear_colour_band[0] <= unclear_colour_band[1] "
                "<= min_target_colour_frac <= 1."
            )
        self.min_target_colour_frac = min_target_colour_frac
        self.unclear_colour_band = unclear_colour_band
        self.min_inside_ssim = min_inside_ssim
        self.max_outside_drift = max_outside_drift
        self.min_outside_ssim = min_outside_ssim
        self.min_control_ssim = min_control_ssim
        self.query_count = 0

    def verify(
        self,
        original: np.ndarray,
        edited: np.ndarray,
        mask: np.ndarray,
        source_colour: str,
        target_colour: str,
        is_control: bool = False,
    ) -> VisualVerificationResult:
        self.query_count += 1
        check_colour = source_colour if is_control else target_colour
        m = compute_visual_measurements(
            original, edited, mask, target_colour=check_colour
        )

        # Outside preservation check
        if m.outside_rgb_drift > self.max_outside_drift or (
            not np.isnan(m.outside_gray_ssim)
            and m.outside_gray_ssim < self.min_outside_ssim
        ):
            return VisualVerificationResult(
                verdict=VisualVerdict.INVALID,
                measurements=m,
                reason="outside_region_drift",
            )

        if is_control:
            if m.inside_gray_ssim < self.min_control_ssim:
                return VisualVerificationResult(
                    verdict=VisualVerdict.INVALID,
                    measurements=m,
                    reason="control_failed_to_preserve_region",
                )
            return VisualVerificationResult(
                verdict=VisualVerdict.VALID,
                measurements=m,
                reason="control_preserved",
            )

        # Target edit checks
        if m.inside_gray_ssim < self.min_inside_ssim:
            return VisualVerificationResult(
                verdict=VisualVerdict.INVALID,
                measurements=m,
                reason="inside_structure_degraded",
            )

        lo, hi = self.unclear_colour_band
        if m.target_colour_fraction >= self.min_target_colour_frac:
            return VisualVerificationResult(
                verdict=VisualVerdict.VALID,
                measurements=m,
                reason="target_edit_compliant",
            )
        if lo <= m.target_colour_fraction < hi:
            return VisualVerificationResult(
                verdict=VisualVerdict.UNCLEAR,
                measurements=m,
                reason="borderline_colour_shift",
            )
        return VisualVerificationResult(
            verdict=VisualVerdict.INVALID,
            measurements=m,
            reason="insufficient_target_colour",
        )


def export_blinded_review_manifest(
    records: Sequence[Dict[str, object]],
    output_csv: Path | str,
    seed: int = 42,
    max_pairs: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Export blinded human-review CSV + private unblinding key (Proposal pp. 4, 6).

    Hides method name, seed, control flag, and classifier predictions from raters.
    """
    output_csv = Path(output_csv)
    key_csv = output_csv.with_name(output_csv.stem + "_PRIVATE_KEY.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    if max_pairs is not None:
        if max_pairs < 0:
            raise ValueError("max_pairs must be non-negative.")
        order = order[:max_pairs]

    blind_fields = [
        "review_id",
        "source_image_path",
        "edited_image_path",
        "requested_edit_text",
        "rater_target_achieved",      # yes / no / unclear
        "rater_pattern_preserved",    # yes / no / unclear
        "rater_outside_preserved",    # yes / no / unclear
        "rater_realism_1_to_5",
        "rater_notes",
    ]
    key_fields = [
        "review_id",
        "source_id",
        "method",
        "recipe_id",
        "seed",
        "is_control",
        "target_flip",
        "operational_verdict",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as fb, open(
        key_csv, "w", newline="", encoding="utf-8"
    ) as fk:
        wb = csv.DictWriter(fb, fieldnames=blind_fields)
        wk = csv.DictWriter(fk, fieldnames=key_fields)
        wb.writeheader()
        wk.writeheader()

        for rank, idx in enumerate(order, start=1):
            rec = records[int(idx)]
            rid = f"REV-{rank:04d}"
            wb.writerow(
                {
                    "review_id": rid,
                    "source_image_path": rec.get("source_image_path", ""),
                    "edited_image_path": rec.get("edited_image_path", ""),
                    "requested_edit_text": rec.get("requested_edit_text", ""),
                    "rater_target_achieved": "",
                    "rater_pattern_preserved": "",
                    "rater_outside_preserved": "",
                    "rater_realism_1_to_5": "",
                    "rater_notes": "",
                }
            )
            wk.writerow(
                {
                    "review_id": rid,
                    "source_id": rec.get("source_id", ""),
                    "method": rec.get("method", ""),
                    "recipe_id": rec.get("recipe_id", ""),
                    "seed": rec.get("seed", ""),
                    "is_control": rec.get("is_control", False),
                    "target_flip": rec.get("target_flip", False),
                    "operational_verdict": rec.get("operational_verdict", ""),
                }
            )

    return output_csv, key_csv
