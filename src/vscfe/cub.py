"""CUB-200-2011 metadata parsing, split hygiene, and species-pair screening."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .config import (
    CUB_BREAST_ATTR_IDS,
    CUB_BREAST_PART_ID,
    IMAGE605_BREAST_POLYGON,
)


@dataclass(frozen=True)
class CandidatePair:
    """Screened source-target species pair for counterfactual editing."""

    score_gap: float
    image_id: int
    source_class_idx: int
    target_class_idx: int
    source_name: str
    target_name: str
    target_rank: int
    supporting_images: int


def read_cub_breast_table(cub_root: Path) -> np.ndarray:
    """Rebuild the 5,994-row CUB training breast-attribute table from disk.

    Columns:
        0: image_id
        1: class_id (1-indexed CUB species ID)
        2: breast_part_visible (0 or 1, part ID 4)
        3: yellow breast certainty (signed; positive=present, negative=absent)
        4: red breast certainty (signed)
        5: solid breast pattern certainty (signed)
        6: striped breast pattern certainty (signed)
        7: spotted breast pattern certainty (signed)
        8: multi-colored breast pattern certainty (signed)
    """
    cub_root = Path(cub_root)

    def _keyed(rel_file: str) -> Dict[int, int]:
        out: Dict[int, int] = {}
        with open(cub_root / rel_file, "r", encoding="utf-8") as fh:
            for row in fh:
                k, v = row.split()
                out[int(k)] = int(v)
        return out

    train_split = _keyed("train_test_split.txt")
    class_labels = _keyed("image_class_labels.txt")

    visible = set()
    with open(cub_root / "parts/part_locs.txt", "r", encoding="utf-8") as fh:
        for row in fh:
            i, p, _x, _y, v = row.split()
            if int(p) == CUB_BREAST_PART_ID and int(v) == 1:
                visible.add(int(i))

    train_ids = sorted(i for i, is_train in train_split.items() if is_train)
    attr_strs = {str(a) for a in CUB_BREAST_ATTR_IDS}
    values: Dict[int, Dict[int, int]] = {i: {} for i in train_ids}

    with open(
        cub_root / "attributes/image_attribute_labels.txt", "r", encoding="utf-8"
    ) as fh:
        for row in fh:
            parts = row.split()
            if len(parts) < 4 or parts[1] not in attr_strs:
                continue
            img_id, attr_id, present, certainty = map(int, parts[:4])
            if img_id in values:
                values[img_id][attr_id] = certainty if present else -certainty

    if len(train_ids) != 5994 or not all(
        len(r) == len(CUB_BREAST_ATTR_IDS) for r in values.values()
    ):
        raise ValueError("Incomplete CUB-200-2011 training attribute metadata.")

    rows = [
        [i, class_labels[i], int(i in visible)]
        + [values[i][a] for a in CUB_BREAST_ATTR_IDS]
        for i in train_ids
    ]
    return np.array(rows, dtype="<i2")


def read_cub_image_paths(cub_root: Path) -> Dict[int, str]:
    """Map CUB image_id -> relative path under images/."""
    cub_root = Path(cub_root)
    mapping: Dict[int, str] = {}
    with open(cub_root / "images.txt", "r", encoding="utf-8") as fh:
        for row in fh:
            idx, rel_path = row.split()
            mapping[int(idx)] = rel_path
    return mapping


def read_cub_split_ids(cub_root: Path) -> Tuple[List[int], List[int]]:
    """Return official disjoint (train_ids, test_ids) from CUB-200-2011."""
    cub_root = Path(cub_root)
    train_ids, test_ids = [], []
    with open(cub_root / "train_test_split.txt", "r", encoding="utf-8") as fh:
        for row in fh:
            img_id, is_train = map(int, row.split())
            if is_train:
                train_ids.append(img_id)
            else:
                test_ids.append(img_id)
    return sorted(train_ids), sorted(test_ids)


def partition_dev_and_eval_sources(
    test_ids: Sequence[int],
    dev_fraction: float = 0.25,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Create strictly disjoint development and held-out source ID lists.

    All generated seeds are grouped by source image ID to prevent leakage
    between calibration (Month 1-2) and final evaluation (Month 3).
    """
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must lie strictly in (0, 1).")
    rng = np.random.default_rng(seed)
    arr = np.array(sorted(set(test_ids)), dtype=np.int64)
    rng.shuffle(arr)
    n_dev = max(1, int(round(len(arr) * dev_fraction)))
    dev_ids = sorted(int(x) for x in arr[:n_dev])
    eval_ids = sorted(int(x) for x in arr[n_dev:])
    assert set(dev_ids).isdisjoint(eval_ids)
    return dev_ids, eval_ids


def summarize_breast_annotations(
    table: np.ndarray, min_certainty: int = 3
) -> Dict[str, Dict[str, int]]:
    """Compute CUB breast colour x pattern summary at certainty threshold 3 or 4."""
    visible = table[table[:, 2] == 1]
    summary: Dict[str, Dict[str, int]] = {
        "meta": {
            "total_training_photos": int(len(table)),
            "visible_breast_point": int(len(visible)),
            "min_certainty": int(min_certainty),
        }
    }
    pattern_names = ["solid", "striped", "spotted", "multi_coloured"]
    for col_idx, colour in [(3, "yellow"), (4, "red")]:
        selected = visible[visible[:, col_idx] >= min_certainty]
        counts = (selected[:, 5:] >= min_certainty).sum(axis=0)
        summary[colour] = {"total": int(len(selected))}
        for name, c in zip(pattern_names, counts):
            summary[colour][name] = int(c)
    return summary


def pick_eligible_species_representatives(table: np.ndarray) -> List[int]:
    """Select lowest image ID per eligible species (cutoff=3, solid, yellow XOR red)."""
    selected: Dict[int, int] = {}
    for row in table:
        img_id, cls_id, vis, y, r, solid, striped, spot, multi = [int(v) for v in row]
        if (
            vis
            and ((y >= 3) != (r >= 3))
            and solid >= 3
            and max(striped, spot, multi) < 3
        ):
            selected.setdefault(cls_id, img_id)
    return list(selected.values())


def screen_runner_up_pairs(
    table: np.ndarray,
    ids: Sequence[int],
    scores: np.ndarray,
    class_names: Sequence[str],
    support: int = 3,
    top_k: int = 2,
) -> Tuple[int, List[CandidatePair]]:
    """Screen source-target species pairs from classifier logits (Proposal p. 3)."""
    ok = (table[:, 2] == 1) & (table[:, 5] >= 3) & (table[:, 6:].max(axis=1) < 3)
    good = table[ok & ((table[:, 3] >= 3) != (table[:, 4] >= 3))]

    rows: List[CandidatePair] = []
    correct = 0
    for img_id, logits in zip(ids, scores):
        matching = good[good[:, 0] == img_id]
        if len(matching) == 0:
            raise ValueError(f"Image ID {img_id} is not in the eligible breast-attribute table.")
        src = matching[0]
        order = np.argsort(-logits)
        if int(order[0]) + 1 != int(src[1]):
            continue
        correct += 1
        opposite_col = 4 if src[3] >= 3 else 3
        for pos in range(1, top_k):
            target_idx = int(order[pos])
            count = int(
                ((good[:, 1] == target_idx + 1) & (good[:, opposite_col] >= 3)).sum()
            )
            if count >= support:
                src_idx = int(order[0])
                rows.append(
                    CandidatePair(
                        score_gap=float(logits[src_idx] - logits[target_idx]),
                        image_id=int(img_id),
                        source_class_idx=src_idx,
                        target_class_idx=target_idx,
                        source_name=str(class_names[src_idx]),
                        target_name=str(class_names[target_idx]),
                        target_rank=pos + 1,
                        supporting_images=count,
                    )
                )
                break
    rows.sort(key=lambda r: r.score_gap)
    return correct, rows


def build_image605_breast_mask(
    source_size: Tuple[int, int],
    target_size: Tuple[int, int] = (384, 384),
) -> np.ndarray:
    """Reconstruct the hand-drawn binary breast mask used for CUB image 605."""
    raw = Image.new("L", source_size, 0)
    ImageDraw.Draw(raw).polygon(IMAGE605_BREAST_POLYGON, fill=255)
    fitted = ImageOps.fit(raw, target_size, method=Image.Resampling.NEAREST)
    return np.asarray(fitted) > 0


def load_binary_mask(
    mask_path: Path | str,
    target_size: Tuple[int, int] = (384, 384),
) -> np.ndarray:
    """Load a binary edit mask using the same square-fit framing as source images."""
    raw = Image.open(mask_path).convert("L")
    fitted = ImageOps.fit(raw, target_size, method=Image.Resampling.NEAREST)
    return np.asarray(fitted) > 0
