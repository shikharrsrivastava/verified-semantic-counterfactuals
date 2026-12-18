"""Frozen CUB-200-2011 ResNet-50 classifier with fixed preprocessing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence
from urllib.request import urlretrieve
import numpy as np
from PIL import Image, ImageOps

from .config import ModelConfig


@dataclass(frozen=True)
class ClassificationResult:
    """Detailed classifier readout for one image."""

    logits: np.ndarray
    probs: np.ndarray
    top1_idx: int
    top1_prob: float
    source_idx: int
    target_idx: int
    source_logit: float
    target_logit: float
    source_prob: float
    target_prob: float
    target_rank: int

    @property
    def is_target_flip(self) -> bool:
        """Only a first-place target among all 200 classes counts as a flip."""
        return self.top1_idx == self.target_idx


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def analyze_logits(
    logits: np.ndarray, source_idx: int, target_idx: int
) -> ClassificationResult:
    """Compute probabilities, target rank, and top-1 flip status."""
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax(logits)
    top1_idx = int(np.argmax(logits))
    target_rank = int(1 + np.sum(logits > logits[target_idx]))
    return ClassificationResult(
        logits=logits,
        probs=probs,
        top1_idx=top1_idx,
        top1_prob=float(probs[top1_idx]),
        source_idx=int(source_idx),
        target_idx=int(target_idx),
        source_logit=float(logits[source_idx]),
        target_logit=float(logits[target_idx]),
        source_prob=float(probs[source_idx]),
        target_prob=float(probs[target_idx]),
        target_rank=target_rank,
    )


def standardize_square_frame(
    img: Image.Image, size: int = 384
) -> Image.Image:
    """Standardize any source photo onto the fixed 384x384 square frame."""
    return ImageOps.fit(
        img.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC
    )


def preprocess_for_resnet(
    img: Image.Image | np.ndarray, input_size: int = 288
) -> np.ndarray:
    """Fixed 288x288 bicubic crop + ImageNet normalization (CHW float32)."""
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img).convert("RGB")
    else:
        pil = img.convert("RGB")
    crop = ImageOps.fit(
        pil, (input_size, input_size), method=Image.Resampling.BICUBIC
    )
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = (arr - mean) / std
    return normed.transpose(2, 0, 1).astype(np.float32)


class FrozenCUBClassifier:
    """Frozen 200-class CUB ResNet-50 with SHA-256 checkpoint verification."""

    def __init__(
        self,
        checkpoint_path: Path | str = "checkpoints/cubresnet.bin",
        config: Optional[ModelConfig] = None,
        device: Optional[str] = None,
        auto_download: bool = True,
    ) -> None:
        import torch
        import torchvision

        self.config = config or ModelConfig()
        self.checkpoint_path = Path(checkpoint_path)
        self.query_count = 0

        if not self.checkpoint_path.exists():
            if not auto_download:
                raise FileNotFoundError(
                    f"Checkpoint not found at {self.checkpoint_path}."
                )
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.checkpoint_path.with_suffix(
                self.checkpoint_path.suffix + ".tmp"
            )
            try:
                urlretrieve(self.config.classifier_url, tmp_path)
                digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
                if digest != self.config.classifier_sha256:
                    raise ValueError(
                        f"SHA-256 mismatch for downloaded checkpoint: got {digest}"
                    )
                tmp_path.replace(self.checkpoint_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

        digest = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        if digest != self.config.classifier_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {self.checkpoint_path}: got {digest}"
            )

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self.model = torchvision.models.resnet50(
            num_classes=self.config.num_classes
        )
        state = torch.load(
            self.checkpoint_path, weights_only=True, map_location="cpu"
        )
        self.model.load_state_dict(state)
        self.model.eval().requires_grad_(False).to(self.device)

    def predict_logits(
        self, images: Sequence[Image.Image | np.ndarray], batch_size: int = 8
    ) -> np.ndarray:
        """Run frozen forward pass and return (N, 200) float32 logits."""
        import torch

        outputs: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                tensors = [
                    torch.from_numpy(
                        preprocess_for_resnet(
                            im, self.config.classifier_input_size
                        )
                    )
                    for im in batch
                ]
                x = torch.stack(tensors).to(self.device)
                logits = self.model(x).cpu().numpy()
                outputs.append(logits)
                self.query_count += len(batch)
        return (
            np.vstack(outputs)
            if outputs
            else np.empty((0, self.config.num_classes), dtype=np.float32)
        )

    def classify(
        self,
        image: Image.Image | np.ndarray,
        source_idx: int,
        target_idx: int,
    ) -> ClassificationResult:
        """Classify a single image and return full readout."""
        logits = self.predict_logits([image])[0]
        return analyze_logits(logits, source_idx=source_idx, target_idx=target_idx)
