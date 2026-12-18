"""Pinned configurations, model revisions, and pilot decision parameters."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModelConfig:
    """Pinned classifier and diffusion editor checkpoints (Proposal p. 7)."""

    classifier_repo: str = "anonauthors/cub200-timm-resnet50"
    classifier_revision: str = "6909b5e9b835e1709809805a1a82382d746de404"
    classifier_filename: str = "pytorch_model.bin"
    classifier_sha256: str = (
        "10424e9ad9862de8f96c5e5020774e9b97f72aecdc084b26bd13c4dbee9234d3"
    )
    num_classes: int = 200
    square_frame_size: int = 384
    classifier_input_size: int = 288

    editor_repo: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    editor_revision: str = "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
    editor_steps: int = 18
    editor_guidance_scale: float = 7.5
    editor_height: int = 384
    editor_width: int = 384

    @property
    def classifier_url(self) -> str:
        return (
            f"https://huggingface.co/{self.classifier_repo}/resolve/"
            f"{self.classifier_revision}/{self.classifier_filename}"
        )


@dataclass(frozen=True)
class BetaDecisionConfig:
    """Bayesian confirmation rule parameters (Proposal p. 5)."""

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    min_valid_repeats: int = 3
    rate_threshold: float = 0.50
    posterior_prob_threshold: float = 0.80
    required_valid_controls: int = 2
    max_control_target_hits: int = 0


@dataclass(frozen=True)
class BudgetConfig:
    """Shared operational budget per source request (Proposal p. 5)."""

    total_calls: int = 12
    fixed_search_calls: int = 4
    fixed_repeat_calls: int = 6
    fixed_control_calls: int = 2

    def __post_init__(self) -> None:
        if (
            self.fixed_search_calls
            + self.fixed_repeat_calls
            + self.fixed_control_calls
            != self.total_calls
        ):
            raise ValueError(
                "Fixed split calls must sum to total_calls "
                f"({self.total_calls})."
            )


@dataclass(frozen=True)
class AuditConfig:
    """Independent post-selection audit budget (Proposal p. 6)."""

    target_trials: int = 8
    control_trials: int = 4
    human_review_pairs: int = 50
    audit_seed_offset: int = 100_000


@dataclass(frozen=True)
class PilotConfig:
    """Month 1 feasibility checkpoint settings (Proposal p. 7)."""

    num_dev_birds: int = 12
    target_attempts_per_bird: int = 6
    control_attempts_per_bird: int = 2
    min_compliant_hit_birds: int = 3


# CUB-200-2011 attribute and part IDs used in preliminary screening
CUB_BREAST_PART_ID: int = 4
CUB_BREAST_ATTR_IDS: Tuple[int, ...] = (112, 119, 55, 57, 56, 58)
CUB_BREAST_ATTR_NAMES: Dict[int, str] = {
    112: "has_breast_color::yellow",
    119: "has_breast_color::red",
    55: "has_breast_pattern::solid",
    57: "has_breast_pattern::striped",
    56: "has_breast_pattern::spotted",
    58: "has_breast_pattern::multi-colored",
}

IMAGE605_BREAST_POLYGON: List[Tuple[int, int]] = [
    (331, 152),
    (347, 156),
    (362, 155),
    (377, 153),
    (387, 161),
    (388, 179),
    (381, 185),
    (371, 190),
    (367, 211),
    (353, 220),
    (342, 215),
    (338, 197),
    (338, 172),
]
