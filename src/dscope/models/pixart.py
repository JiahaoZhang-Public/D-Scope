"""PixArt-family visual adapter, including the one-step AMD Nitro checkpoint.

Caption cleaning: ``PixArtSigmaPipeline`` cleans every prompt before the T5
encoder (``clean_caption=True`` is its default; the inference configs pass
``clean_caption`` through). The cleaning needs ``beautifulsoup4`` and ``ftfy``;
without them diffusers only logs a warning and falls back to
``prompt.lower().strip()``, which changes the text conditioning. The adapters
therefore check for both packages when they load (:func:`require_caption_cleaning`)
instead of letting generation fall back silently.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from dscope.hooks import ActivationCapture, HookSpec, transformer_block_hook_spec
from dscope.models._dtype import resolve_torch_dtype
from dscope.models.base import AdapterBatch, AdapterNotLoadedError

DEFAULT_PIXART_BASE = "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
DEFAULT_NITRO_WEIGHTS = "nitro-1-pixart.safetensors"

# (import name, distribution name) of the packages PixArt caption cleaning needs.
CAPTION_CLEANING_PACKAGES: tuple[tuple[str, str], ...] = (("bs4", "beautifulsoup4"), ("ftfy", "ftfy"))


def missing_caption_cleaning_packages() -> list[str]:
    """Return the distributions of :data:`CAPTION_CLEANING_PACKAGES` that are not available.

    Applies the availability rule of diffusers, which decides whether the
    pipeline cleans captions: the module can be found and its distribution
    metadata is installed.
    """
    missing: list[str] = []
    for module, distribution in CAPTION_CLEANING_PACKAGES:
        try:
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            available = False
        if available:
            try:
                importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                available = False
        if not available:
            missing.append(distribution)
    return missing


def require_caption_cleaning() -> None:
    """Raise ``ImportError`` when PixArt caption cleaning cannot run, instead of the silent fallback."""
    missing = missing_caption_cleaning_packages()
    if missing:
        raise ImportError(
            "PixArt-Sigma / Nitro-1-PixArt generation cleans prompts (diffusers `clean_caption=True`, the "
            f"pipeline default and the setting of the paper's Nitro-1-PixArt runs), which needs "
            f"{' and '.join(missing)}. Without them diffusers silently skips the cleaning and the text "
            "conditioning changes. Install them with `pip install beautifulsoup4 ftfy` (both are "
            "dependencies of d-scope)."
        )


def build_pixart_call_kwargs(
    config: Mapping[str, Any],
    prompts: Sequence[str],
    inference: Mapping[str, Any],
    *,
    latents: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Build ``PixArtSigmaPipeline.__call__`` kwargs for a visual forward."""
    call_kwargs: dict[str, Any] = {
        "prompt": list(prompts),
        "num_inference_steps": int(inference.get("num_inference_steps", 1)),
        "guidance_scale": float(inference.get("guidance_scale", 0.0)),
        "height": int(config.get("resolution", inference.get("height", 1024))),
        "width": int(config.get("resolution", inference.get("width", 1024))),
        "output_type": "latent",
        "return_dict": True,
        "use_resolution_binning": bool(inference.get("use_resolution_binning", False)),
    }
    if latents is not None:
        call_kwargs["latents"] = latents
    if generator is not None:
        call_kwargs["generator"] = generator
    for key in ("timesteps", "sigmas", "eta", "max_sequence_length", "clean_caption"):
        if key in inference:
            call_kwargs[key] = inference[key]
    return call_kwargs


class NitroPixArtAdapter:
    """Adapter for ``amd/Nitro-1-PixArt`` on a PixArt-Sigma base pipeline."""

    name = "nitro_pixart"

    def __init__(self) -> None:
        self.pipeline: Any | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config: dict[str, Any] = {}

    def load(self, config: Mapping[str, Any]) -> None:
        """Load the base PixArt pipeline and replace its transformer weights."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.config = dict(config)
        self.device = torch.device(self.config.get("device", self.device))
        self.pipeline = self._load_base_pipeline()

        checkpoint = str(self.config["checkpoint"])
        checkpoint_path = Path(checkpoint).expanduser()
        if checkpoint_path.is_file():
            weight_path = checkpoint_path
        else:
            download_kwargs: dict[str, Any] = {
                "repo_id": checkpoint,
                "filename": str(self.config.get("weight_file", DEFAULT_NITRO_WEIGHTS)),
                "local_files_only": bool(self.config.get("local_files_only", False)),
            }
            for key in ("cache_dir", "revision"):
                value = self.config.get(key)
                if value is not None:
                    download_kwargs[key] = value
            weight_path = Path(hf_hub_download(**download_kwargs))
        state_dict = load_file(str(weight_path), device="cpu")
        self.pipeline.transformer.load_state_dict(state_dict, strict=True)
        self._finish_pipeline_load()

    def _load_base_pipeline(self) -> Any:
        """Load the configured PixArt-Sigma pipeline without replacing weights.

        Both adapters' ``load`` start here, so the caption-cleaning check runs
        before any weights are read.
        """
        require_caption_cleaning()
        from diffusers import PixArtSigmaPipeline

        torch_dtype = resolve_torch_dtype(self.config.get("dtype"))
        base_checkpoint = str(self.config.get("base_checkpoint", DEFAULT_PIXART_BASE))
        load_kwargs: dict[str, Any] = {
            "local_files_only": bool(self.config.get("local_files_only", False)),
        }
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype
        if not bool(self.config.get("load_vae", True)):
            load_kwargs["vae"] = None
        for config_key, load_key in (
            ("cache_dir", "cache_dir"),
            ("base_revision", "revision"),
            ("variant", "variant"),
        ):
            value = self.config.get(config_key)
            if value is not None:
                load_kwargs[load_key] = value
        return PixArtSigmaPipeline.from_pretrained(  # type: ignore[no-untyped-call]
            base_checkpoint, **load_kwargs
        )

    def _finish_pipeline_load(self) -> None:
        """Move the loaded pipeline to its device and configure progress output."""
        pipeline = self._require_pipeline()
        pipeline.to(self.device)
        if "progress_bar" in self.config and hasattr(pipeline, "set_progress_bar_config"):
            pipeline.set_progress_bar_config(disable=not bool(self.config["progress_bar"]))

    def encode_prompts(self, prompts: Sequence[str]) -> AdapterBatch:
        """Encode prompts with the base PixArt T5 text encoder."""
        pipeline = self._require_pipeline()
        encoded = pipeline.encode_prompt(
            prompt=list(prompts),
            do_classifier_free_guidance=False,
            num_images_per_prompt=1,
            device=self.device,
            clean_caption=False,
        )
        return AdapterBatch(value=encoded, metadata={"model": self.name})

    def sample_latents(self, batch_size: int, seed: int | None = None) -> AdapterBatch:
        """Return a deterministic generator descriptor for pipeline sampling."""
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)
        return AdapterBatch(
            value=None,
            metadata={"batch_size": batch_size, "seed": seed, "generator": generator},
        )

    def get_timesteps(self, num_inference_steps: int) -> AdapterBatch:
        """Set and return scheduler timesteps for standard scheduler use."""
        pipeline = self._require_pipeline()
        pipeline.scheduler.set_timesteps(num_inference_steps, device=self.device)
        return AdapterBatch(
            value=getattr(pipeline.scheduler, "timesteps", None),
            metadata={"scheduler_config": dict(getattr(pipeline.scheduler, "config", {}))},
        )

    def forward_visual(
        self,
        latents: Any,
        timestep: Any,
        text_condition: Any,
        hooks: Any | None = None,
    ) -> AdapterBatch:
        """Run a one-step visual forward through the pipeline."""
        prompts = text_condition if isinstance(text_condition, Sequence) else [str(text_condition)]
        inference: dict[str, Any] = {"num_inference_steps": 1}
        if timestep is not None:
            inference["timesteps"] = [int(timestep)]
        return self.capture_visual_activations(prompts, hooks or [], inference, latents=latents)

    def forward_text(self, prompts: Sequence[str], hooks: Any | None = None) -> AdapterBatch:
        """Encode text prompts."""
        _ = hooks
        return self.encode_prompts(prompts)

    def decode_latents(self, latents: Any) -> AdapterBatch:
        """Decode PixArt latents through the VAE."""
        pipeline = self._require_pipeline()
        if pipeline.vae is None:
            raise RuntimeError("PixArt VAE was not loaded for this activation-only adapter")
        images = pipeline.vae.decode(latents)
        return AdapterBatch(value=images, metadata={"model": self.name})

    def visual_transformer(self) -> nn.Module:
        """Return the PixArt transformer used by declarative hook paths."""
        return cast(nn.Module, self._require_pipeline().transformer)

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        """Resolve a block output/update request for Nitro/PixArt."""
        return transformer_block_hook_spec(layer=layer, hook_mode=hook_mode)

    def _build_call_kwargs(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Apply the released Nitro-1 single-step timestep contract."""
        resolved = dict(inference)
        if "timesteps" not in resolved:
            steps = int(resolved.get("num_inference_steps", 1))
            if steps != 1:
                raise ValueError(
                    "Nitro-1-PixArt is a one-step checkpoint; non-single-step inference "
                    "requires an explicit validated timestep schedule or a matching distilled checkpoint"
                )
            resolved["timesteps"] = [400]
        return build_pixart_call_kwargs(
            self.config,
            prompts,
            resolved,
            latents=latents,
            generator=generator,
        )

    @torch.no_grad()
    def capture_visual_activations(
        self,
        prompts: Sequence[str],
        hook_specs: Sequence[HookSpec],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> AdapterBatch:
        """Run one-step Nitro inference and return visual block activations."""
        pipeline = self._require_pipeline()
        call_kwargs = self._build_call_kwargs(
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )
        with ActivationCapture(self.visual_transformer(), hook_specs) as capture:
            _ = pipeline(**call_kwargs)
            tensors = capture.tensors()
        return AdapterBatch(value=tensors, metadata=self._metadata(call_kwargs))

    @torch.no_grad()
    def generate_images(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "pil",
    ) -> AdapterBatch:
        """Generate images through the common visual-adapter contract."""
        pipeline = self._require_pipeline()
        call_kwargs = self._build_call_kwargs(
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )
        call_kwargs["output_type"] = output_type
        if output_type != "latent" and pipeline.vae is None:
            raise RuntimeError("PixArt VAE is required for decoded image output")
        output = pipeline(**call_kwargs)
        images = getattr(output, "images", output)
        return AdapterBatch(value=list(images), metadata=self._metadata(call_kwargs))

    @torch.no_grad()
    def generate_images_and_capture_visual_activations(
        self,
        prompts: Sequence[str],
        hook_specs: Sequence[HookSpec],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "pil",
    ) -> AdapterBatch:
        """Generate images and capture PixArt activations in the same forward."""
        pipeline = self._require_pipeline()
        call_kwargs = self._build_call_kwargs(
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )
        call_kwargs["output_type"] = output_type
        if output_type != "latent" and pipeline.vae is None:
            raise RuntimeError("PixArt VAE is required for decoded image output")
        with ActivationCapture(self.visual_transformer(), hook_specs) as capture:
            output = pipeline(**call_kwargs)
            tensors = capture.tensors()
        images = getattr(output, "images", output)
        return AdapterBatch(
            value={"images": list(images), "activations": tensors},
            metadata=self._metadata(call_kwargs),
        )

    def _metadata(self, call_kwargs: Mapping[str, Any]) -> dict[str, Any]:
        pipeline = self._require_pipeline()
        return {
            "model": self.name,
            "checkpoint": self.config.get("checkpoint"),
            "base_checkpoint": self.config.get("base_checkpoint", DEFAULT_PIXART_BASE),
            "num_inference_steps": call_kwargs["num_inference_steps"],
            "timesteps": getattr(pipeline.scheduler, "timesteps", None),
            "scheduler_config": dict(getattr(pipeline.scheduler, "config", {})),
        }

    def _require_pipeline(self) -> Any:
        if self.pipeline is None:
            raise AdapterNotLoadedError(f"{type(self).__name__}.load must be called first")
        return self.pipeline


class PixArtSigmaAdapter(NitroPixArtAdapter):
    """Base PixArt-Sigma adapter that preserves the checkpoint's teacher weights."""

    name = "pixart_sigma"

    def _build_call_kwargs(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Use the teacher scheduler without Nitro's distilled timestep."""
        return build_pixart_call_kwargs(
            self.config,
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )

    def load(self, config: Mapping[str, Any]) -> None:
        """Load a PixArt-Sigma pipeline without applying distilled Nitro weights."""
        self.config = dict(config)
        checkpoint = str(self.config.get("checkpoint", self.config.get("base_checkpoint", DEFAULT_PIXART_BASE)))
        self.config["checkpoint"] = checkpoint
        self.config["base_checkpoint"] = checkpoint
        if "base_revision" not in self.config and self.config.get("revision") is not None:
            self.config["base_revision"] = self.config["revision"]
        self.device = torch.device(self.config.get("device", self.device))
        self.pipeline = self._load_base_pipeline()
        self._finish_pipeline_load()
