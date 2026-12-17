"""SANA-Sprint adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch import nn

from dscope.hooks import ActivationCapture, HookSpec, transformer_block_hook_spec
from dscope.models._dtype import resolve_torch_dtype
from dscope.models.base import AdapterBatch, AdapterNotLoadedError


def build_sana_sprint_call_kwargs(
    config: Mapping[str, Any],
    prompts: Sequence[str],
    inference: Mapping[str, Any],
    *,
    latents: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Build `SanaSprintPipeline.__call__` kwargs for activation capture."""
    num_inference_steps = int(inference.get("num_inference_steps", 1))
    call_kwargs: dict[str, Any] = {
        "prompt": list(prompts),
        "num_inference_steps": num_inference_steps,
        "guidance_scale": float(inference.get("guidance_scale", 0.0)),
        "height": int(config.get("resolution", inference.get("height", 1024))),
        "width": int(config.get("resolution", inference.get("width", 1024))),
        "output_type": "latent",
        "return_dict": True,
    }
    if latents is not None:
        call_kwargs["latents"] = latents
    if generator is not None:
        call_kwargs["generator"] = generator
    if "intermediate_timesteps" in inference:
        if num_inference_steps != 2 and inference["intermediate_timesteps"] is not None:
            raise ValueError("SANA-Sprint intermediate_timesteps requires num_inference_steps=2")
        call_kwargs["intermediate_timesteps"] = inference["intermediate_timesteps"]
    elif num_inference_steps != 2:
        call_kwargs["intermediate_timesteps"] = None
    for key in ("max_timesteps", "timesteps"):
        if key in inference:
            call_kwargs[key] = inference[key]
    return call_kwargs


def build_sana_teacher_call_kwargs(
    config: Mapping[str, Any],
    prompts: Sequence[str],
    inference: Mapping[str, Any],
    *,
    latents: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Build standard ``SanaPipeline.__call__`` kwargs for teacher inference."""
    call_kwargs: dict[str, Any] = {
        "prompt": list(prompts),
        "num_inference_steps": int(inference.get("num_inference_steps", 20)),
        "guidance_scale": float(inference.get("guidance_scale", 4.5)),
        "height": int(config.get("resolution", inference.get("height", 1024))),
        "width": int(config.get("resolution", inference.get("width", 1024))),
        "output_type": "latent",
        "return_dict": True,
    }
    if latents is not None:
        call_kwargs["latents"] = latents
    if generator is not None:
        call_kwargs["generator"] = generator
    for key in ("timesteps", "sigmas", "eta", "max_sequence_length", "clean_caption"):
        if key in inference:
            call_kwargs[key] = inference[key]
    return call_kwargs


class SanaSprintAdapter:
    """Adapter for Diffusers `SanaSprintPipeline`."""

    name = "sana_sprint"

    def __init__(self) -> None:
        self.pipeline: Any | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config: dict[str, Any] = {}

    def load(self, config: Mapping[str, Any]) -> None:
        """Load SANA-Sprint from Diffusers."""
        from diffusers import SanaSprintPipeline

        self.config = dict(config)
        checkpoint = self.config["checkpoint"]
        torch_dtype = resolve_torch_dtype(self.config.get("dtype"))
        self.device = torch.device(self.config.get("device", self.device))
        kwargs: dict[str, Any] = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        variant = self.config.get("variant")
        if variant:
            kwargs["variant"] = variant
        if not bool(self.config.get("load_vae", True)):
            kwargs["vae"] = None
        for key in ("cache_dir", "revision", "local_files_only"):
            value = self.config.get(key)
            if value is not None:
                kwargs[key] = value
        self.pipeline = SanaSprintPipeline.from_pretrained(checkpoint, **kwargs)  # type: ignore[no-untyped-call]
        self.pipeline.to(self.device)
        if "progress_bar" in self.config and hasattr(self.pipeline, "set_progress_bar_config"):
            self.pipeline.set_progress_bar_config(disable=not bool(self.config["progress_bar"]))

    def encode_prompts(self, prompts: Sequence[str]) -> AdapterBatch:
        """Encode prompts using the pipeline text encoder."""
        pipeline = self._require_pipeline()
        if not hasattr(pipeline, "encode_prompt"):
            raise AttributeError("SanaSprintPipeline does not expose encode_prompt")
        encoded = pipeline.encode_prompt(
            prompt=list(prompts),
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        return AdapterBatch(value=encoded, metadata={"model": self.name})

    def _build_call_kwargs(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        return build_sana_sprint_call_kwargs(
            self.config,
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )

    def sample_latents(self, batch_size: int, seed: int | None = None) -> AdapterBatch:
        """Return a generator descriptor and let the pipeline prepare latents."""
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)
        return AdapterBatch(
            value=None,
            metadata={
                "batch_size": batch_size,
                "seed": seed,
                "generator": generator,
                "sampling": "pipeline_default",
            },
        )

    def get_timesteps(self, num_inference_steps: int) -> AdapterBatch:
        """Set and return scheduler timesteps."""
        pipeline = self._require_pipeline()
        kwargs: dict[str, Any] = {}
        if num_inference_steps != 2:
            kwargs["intermediate_timesteps"] = None
        pipeline.scheduler.set_timesteps(
            num_inference_steps,
            device=self.device,
            **kwargs,
        )
        timesteps = getattr(pipeline.scheduler, "timesteps", None)
        return AdapterBatch(
            value=timesteps,
            metadata={"scheduler_config": dict(getattr(pipeline.scheduler, "config", {}))},
        )

    def forward_visual(
        self,
        latents: Any,
        timestep: Any,
        text_condition: Any,
        hooks: Any | None = None,
    ) -> AdapterBatch:
        """Run visual inference and capture requested activations."""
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
        """Decode latents through the pipeline VAE."""
        pipeline = self._require_pipeline()
        if pipeline.vae is None:
            raise RuntimeError("SANA VAE was not loaded for this activation-only adapter")
        images = pipeline.vae.decode(latents)
        return AdapterBatch(value=images, metadata={"model": self.name})

    def visual_transformer(self) -> nn.Module:
        """Return the SANA transformer used by declarative hook paths."""
        return cast(nn.Module, self._require_pipeline().transformer)

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        """Resolve a block output/update request for SANA-Sprint."""
        return transformer_block_hook_spec(layer=layer, hook_mode=hook_mode)

    @torch.inference_mode()
    def generate_images(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        output_type: str = "pil",
    ) -> AdapterBatch:
        """Generate SANA images through the common visual-adapter contract."""
        pipeline = self._require_pipeline()
        call_kwargs = self._build_call_kwargs(
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )
        call_kwargs["output_type"] = output_type
        if output_type != "latent" and pipeline.vae is None:
            raise RuntimeError("SANA VAE is required for decoded image output")
        output = pipeline(**call_kwargs)
        images = getattr(output, "images", output)
        return AdapterBatch(
            value=list(images),
            metadata={
                "model": self.name,
                "checkpoint": self.config.get("checkpoint"),
                "num_inference_steps": call_kwargs["num_inference_steps"],
            },
        )

    @torch.inference_mode()
    def capture_visual_activations(
        self,
        prompts: Sequence[str],
        hook_specs: Sequence[HookSpec],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> AdapterBatch:
        """Run SANA-Sprint inference and return captured visual activations."""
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
        timesteps, scheduler_config = self._scheduler_metadata()
        return AdapterBatch(
            value=tensors,
            metadata={
                "model": self.name,
                "checkpoint": self.config.get("checkpoint"),
                "num_inference_steps": call_kwargs["num_inference_steps"],
                "timesteps": timesteps,
                "scheduler_config": scheduler_config,
            },
        )

    @torch.inference_mode()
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
        """Run visual inference, return generated images and captured activations."""
        pipeline = self._require_pipeline()
        call_kwargs = self._build_call_kwargs(
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )
        call_kwargs["output_type"] = output_type
        if output_type != "latent" and pipeline.vae is None:
            raise RuntimeError("SANA VAE is required for decoded image output")
        with ActivationCapture(self.visual_transformer(), hook_specs) as capture:
            output = pipeline(**call_kwargs)
            tensors = capture.tensors()
        timesteps, scheduler_config = self._scheduler_metadata()
        images = getattr(output, "images", output)
        return AdapterBatch(
            value={"images": list(images), "activations": tensors},
            metadata={
                "model": self.name,
                "checkpoint": self.config.get("checkpoint"),
                "num_inference_steps": call_kwargs["num_inference_steps"],
                "timesteps": timesteps,
                "scheduler_config": scheduler_config,
            },
        )

    def _require_pipeline(self) -> Any:
        if self.pipeline is None:
            raise AdapterNotLoadedError("SanaSprintAdapter.load must be called first")
        return self.pipeline

    def _scheduler_metadata(self) -> tuple[Any, dict[str, Any]]:
        pipeline = self._require_pipeline()
        return (
            getattr(pipeline.scheduler, "timesteps", None),
            dict(getattr(pipeline.scheduler, "config", {})),
        )


class SanaTeacherAdapter(SanaSprintAdapter):
    """Standard multi-step SANA teacher pipeline with shared visual hooks."""

    name = "sana_teacher"

    def load(self, config: Mapping[str, Any]) -> None:
        """Load a standard Diffusers ``SanaPipeline`` teacher checkpoint."""
        from diffusers import SanaPipeline

        self.config = dict(config)
        checkpoint = self.config["checkpoint"]
        torch_dtype = resolve_torch_dtype(self.config.get("dtype"))
        self.device = torch.device(self.config.get("device", self.device))
        kwargs: dict[str, Any] = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        if not bool(self.config.get("load_vae", True)):
            kwargs["vae"] = None
        for key in ("cache_dir", "revision", "local_files_only"):
            value = self.config.get(key)
            if value is not None:
                kwargs[key] = value
        self.pipeline = SanaPipeline.from_pretrained(checkpoint, **kwargs)  # type: ignore[no-untyped-call]
        self.pipeline.to(self.device)
        if "progress_bar" in self.config and hasattr(self.pipeline, "set_progress_bar_config"):
            self.pipeline.set_progress_bar_config(disable=not bool(self.config["progress_bar"]))

    def _build_call_kwargs(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        *,
        latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        return build_sana_teacher_call_kwargs(
            self.config,
            prompts,
            inference,
            latents=latents,
            generator=generator,
        )

    def get_timesteps(self, num_inference_steps: int) -> AdapterBatch:
        """Set standard teacher scheduler timesteps without Sprint-only kwargs."""
        pipeline = self._require_pipeline()
        pipeline.scheduler.set_timesteps(num_inference_steps, device=self.device)
        return AdapterBatch(
            value=getattr(pipeline.scheduler, "timesteps", None),
            metadata={"scheduler_config": dict(getattr(pipeline.scheduler, "config", {}))},
        )
