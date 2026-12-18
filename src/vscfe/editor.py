"""Pretrained diffusion inpainting editor and structured edit recipes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from PIL import Image

from .config import ModelConfig


@dataclass(frozen=True)
class EditRecipe:
    """Frozen semantic edit instruction + matched preserve control."""

    recipe_id: str
    part_name: str
    source_colour: str
    target_colour: str
    protected_pattern: str = "solid"
    direct_prompt: str = ""
    constrained_prompt: str = ""
    control_prompt: str = ""

    def __post_init__(self) -> None:
        if not self.direct_prompt:
            object.__setattr__(
                self,
                "direct_prompt",
                f"wildlife photograph of a perched bird with a bright {self.target_colour} "
                f"feathered {self.part_name}, realistic detailed {self.target_colour} feathers",
            )
        if not self.constrained_prompt:
            object.__setattr__(
                self,
                "constrained_prompt",
                f"wildlife photograph of the exact same bird with a {self.protected_pattern} "
                f"{self.target_colour} feathered {self.part_name}, preserving original feather "
                f"pattern, wings, pose, lighting, and background",
            )
        if not self.control_prompt:
            object.__setattr__(
                self,
                "control_prompt",
                f"wildlife photograph of the exact same bird preserving its original "
                f"{self.protected_pattern} {self.source_colour} feathered {self.part_name}, "
                f"wings, pose, lighting, and background",
            )


@dataclass
class GeneratedCandidate:
    """Single diffusion call output (always generated from the original source)."""

    image: np.ndarray
    seed: int
    recipe_id: str
    prompt: str
    is_control: bool
    nsfw_flagged: bool = False
    runtime_sec: float = 0.0


class StableDiffusionInpaintEditor:
    """Pinned Stable Diffusion v1.5 Inpainting editor (Proposal p. 7)."""

    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline

        self.config = config or ModelConfig()
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.generation_calls = 0

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.config.editor_repo,
            revision=self.config.editor_revision,
            use_safetensors=True,
            variant="fp16",
            torch_dtype=dtype,
        ).to(self.device)
        self.pipe.scheduler = DDIMScheduler.from_config(
            self.pipe.scheduler.config
        )
        if self.device == "cpu":
            self.pipe.unet.to(memory_format=torch.channels_last)
            self.pipe.vae.to(memory_format=torch.channels_last)

    def generate(
        self,
        original: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        seed: int,
        recipe_id: str,
        is_control: bool = False,
    ) -> GeneratedCandidate:
        """Run one diffusion inpainting call starting strictly from `original`."""
        import time
        import torch

        t0 = time.perf_counter()
        orig_arr = np.asarray(Image.fromarray(original).convert("RGB"))
        mask_arr = np.asarray(mask, dtype=bool)
        expected_hw = (self.config.editor_height, self.config.editor_width)
        if orig_arr.shape[:2] != expected_hw:
            raise ValueError(
                f"Expected original image shape {expected_hw}, got {orig_arr.shape[:2]}."
            )
        if mask_arr.shape[:2] != orig_arr.shape[:2]:
            raise ValueError(
                f"Mask shape {mask_arr.shape[:2]} does not match image shape {orig_arr.shape[:2]}."
            )
        mask_img = Image.fromarray(mask_arr.astype(np.uint8) * 255)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        out = self.pipe(
            prompt=prompt,
            image=Image.fromarray(orig_arr),
            mask_image=mask_img,
            generator=gen,
            guidance_scale=self.config.editor_guidance_scale,
            num_inference_steps=self.config.editor_steps,
            height=self.config.editor_height,
            width=self.config.editor_width,
        )
        elapsed = time.perf_counter() - t0
        self.generation_calls += 1
        nsfw_flags = getattr(out, "nsfw_content_detected", None)
        nsfw = bool(nsfw_flags and nsfw_flags[0])
        return GeneratedCandidate(
            image=np.asarray(out.images[0].convert("RGB")),
            seed=int(seed),
            recipe_id=recipe_id,
            prompt=prompt,
            is_control=is_control,
            nsfw_flagged=nsfw,
            runtime_sec=elapsed,
        )
