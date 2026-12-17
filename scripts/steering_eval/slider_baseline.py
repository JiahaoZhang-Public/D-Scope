"""Attribute Control text edits, prompt encoding and shared region scoring."""

from __future__ import annotations

import inspect
import itertools
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from dscope.bench.metrics.masks import bbox_with_margin, dilate
from dscope.bench.metrics.preservation import LpipsOutside
from dscope.bench.metrics.region_score import SiglipScorer, batched_region_deltas
from dscope.steering.calibration import seeded_generators
from dscope.steering.generation import adapter_images
from scripts.steering_eval.common import (
    SIGLIP,
    SIGLIP_REVISION,
    SOURCE,
)

BATCH = 16  # the benchmark's fixed generation batch
RHOS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)  # the paper's strength grid
# Fixed from the pilot (configs/steering_eval/slider_pilot.yaml, concepts outside the 200-case subset): the
# both-step edit saturates by alpha 4-6 (LPIPS-out and target gain flat beyond), so the grid spans weak to saturated.
ALPHAS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SCHEDULES = {"ac_all": (0, 1), "ac_late": (1,)}  # inference calls that receive the edited condition
PREFIXES = tuple(
    f"{a} {b}".strip() for a, b in itertools.product(("", "a photo of", "a picture of", "an image of"), ("a", "the"))
)
PERSON_WORDS = ("man", "woman", "person", "girl", "boy", "child")
SAM3_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
ALIASES = SOURCE / "configs/paper/steering_benchmark/segmentation_aliases.yaml"
OUTSIDE_DILATION_PX = 12


def word_spans(text: str, word: str) -> list[tuple[int, int]]:
    """Character spans of ``word`` in ``text`` as a whole word (``man`` does not match inside ``woman``)."""
    return [m.span() for m in re.finditer(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text)]


SUBJECT_ALIASES = {"bird": ("heron",)}  # the benchmark's bird prompts name the species


def subject_word(source_prompt: str, region: str) -> str:
    """The region word; else the prompt word containing it ("smartphone"); else an alias or the person noun."""
    text = source_prompt.lower().strip()
    if word_spans(text, region):
        return region
    for word in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text):
        if region in word:
            return word
    for word in (*SUBJECT_ALIASES.get(region, ()), *PERSON_WORDS):
        if word_spans(text, word):
            return word
    raise ValueError(f"no subject word for {region!r} in {source_prompt!r}")


def positive_phrase(target: str, subject: str, region: str | None = None) -> str:
    """The phrase ending in the subject: the target itself, the target with the region word renamed to the
    subject when the subject is another name for the region object, or "<subject> with <target>"."""
    if word_spans(target.lower(), subject):
        return target
    renamed = region is not None and (region in subject or subject in SUBJECT_ALIASES.get(region, ()))
    if renamed and word_spans(target.lower(), str(region)):
        pattern = rf"(?<![a-z0-9]){re.escape(str(region))}(?![a-z0-9])"
        return re.sub(pattern, subject, target.lower(), count=1)
    return f"{subject} with {target}"


def expand_braces(template: str) -> list[str]:
    """All combinations of ``{a,b}`` groups, as in Attribute Control's prompt configs."""
    parts = re.split(r"(\{[^}]*\})", template)
    options = [p[1:-1].split(",") if p.startswith("{") else [p] for p in parts]
    return [re.sub(r"\s+", " ", "".join(c)).strip() for c in itertools.product(*options)]


class PromptEncoder:
    """SANA-Sprint prompt embeddings, encoded as the pipeline does, and the positions of a word's tokens in them."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        call = inspect.signature(type(pipeline).__call__).parameters
        self.instruction = list(call["complex_human_instruction"].default)
        self.max_sequence_length = int(call["max_sequence_length"].default)
        assert call["clean_caption"].default is False
        self.prefix = "\n".join(self.instruction)
        self.length = len(pipeline.tokenizer.encode(self.prefix)) + self.max_sequence_length - 2
        self.select = [0, *range(self.length - self.max_sequence_length + 1, self.length)]

    @torch.inference_mode()
    def embed(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor]:
        embeds, mask = self.pipeline.encode_prompt(
            prompt=list(prompts),
            num_images_per_prompt=1,
            device=self.pipeline._execution_device,
            clean_caption=False,
            max_sequence_length=self.max_sequence_length,
            complex_human_instruction=self.instruction,
        )
        return embeds, mask

    def positions(self, prompt: str, word: str) -> list[int]:
        """Indices in the embedding window of every token of every occurrence of ``word``."""
        text = prompt.lower().strip()
        spans = word_spans(text, word)
        if not spans:
            raise ValueError(f"{word!r} not in {prompt!r}")
        offset = len(self.prefix)
        # The pipeline sets right padding only inside its own encode call; the tokenizer default is left padding.
        self.pipeline.tokenizer.padding_side = "right"
        encoded = self.pipeline.tokenizer(
            self.prefix + text,
            padding="max_length",
            max_length=self.length,
            truncation=True,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        found = []
        for position, (start, end) in enumerate(encoded["offset_mapping"]):
            chars = [
                i - offset for i in range(start, end) if 0 <= i - offset < len(text) and not text[i - offset].isspace()
            ]
            inside = [any(a <= c < b for a, b in spans) for c in chars]
            if any(inside):
                if not all(inside):
                    raise ValueError(f"a token straddles {word!r} in {prompt!r}")
                found.append(position)
        decoded = "".join(self.pipeline.tokenizer.decode([encoded["input_ids"][p]]) for p in found).replace(" ", "")
        assert decoded == word.replace(" ", "") * len(spans), (decoded, word, prompt)
        positions = [self.select.index(p) for p in found]
        # every edited position must be an attended token of the pipeline's own encoding of this prompt
        _, mask = self.embed([prompt])
        assert bool(mask[0, positions].all()), (positions, prompt)
        return positions

    def final_token(self, phrases: Sequence[str]) -> Tensor:
        """Float32 embedding of each phrase's final token."""
        embeds, mask = self.embed(phrases)
        last = mask.long().cumsum(1).argmax(1)  # last attended position (right padding)
        return embeds[torch.arange(len(phrases)), last].float()


def token_delta(encoder: PromptEncoder, pairs: Sequence[tuple[str, str]], prefixes: Sequence[str]) -> Tensor:
    """Eq. 2 of Attribute Control: mean over prompt pairs and prefixes of positive minus negative final token."""
    positive = [f"{p} {pos}".strip() for p in prefixes for pos, _ in pairs]
    negative = [f"{p} {neg}".strip() for p in prefixes for _, neg in pairs]
    rows = []
    for start in range(0, len(positive), 64):
        rows.append(
            encoder.final_token(positive[start : start + 64]) - encoder.final_token(negative[start : start + 64])
        )
    return torch.cat(rows).mean(0)


class TextEdit:
    """Transformer forward pre-hook adding ``alpha * delta`` on chosen tokens at chosen inference calls."""

    def __init__(self, delta: Tensor, token_mask: Tensor, alpha: Tensor, steps: Iterable[int]) -> None:
        self.add = (alpha[:, None, None] * token_mask[:, :, None] * delta[:, None, :]).float()
        self.steps = set(steps)
        self.calls = 0

    def __call__(self, module: Any, args: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]] | None:
        call, self.calls = self.calls, self.calls + 1
        if call not in self.steps:
            return None
        hidden = kwargs["encoder_hidden_states"]
        assert hidden.shape[:2] == self.add.shape[:2], (hidden.shape, self.add.shape)
        edited = (hidden.float() + self.add.to(hidden.device)).to(hidden.dtype)
        return args, {**kwargs, "encoder_hidden_states": edited}


def generate_text_edit(
    adapter: Any,
    environment: Any,
    *,
    prompts: Sequence[str],
    seeds: Sequence[int],
    delta: Tensor,
    token_mask: Tensor,
    alpha: Tensor,
    steps: Iterable[int],
) -> list[Any]:
    edit = TextEdit(delta, token_mask, alpha, steps)
    handle = adapter.visual_transformer().register_forward_pre_hook(edit, with_kwargs=True)
    try:
        output = adapter.generate_images(
            list(prompts), environment.inference, generator=seeded_generators(adapter.device, seeds), output_type="pil"
        )
    finally:
        handle.remove()
    assert edit.calls == int(environment.inference["num_inference_steps"]), edit.calls
    return adapter_images(output, len(prompts))


def pixel_metrics(
    source: np.ndarray[Any, Any], edited: np.ndarray[Any, Any], outside: np.ndarray[Any, Any]
) -> tuple[float, float]:
    error = (source.astype(np.float32) / 255 - edited.astype(np.float32) / 255) ** 2
    mse = float(error[outside].mean())
    return mse, float("inf") if mse == 0 else float(-10 * np.log10(mse))


class Scorer:
    """The benchmark metrics: region SigLIP 2 and CLIP-L gains in the 15%-margin box, LPIPS/MSE/PSNR outside."""

    def __init__(self) -> None:
        import open_clip  # scoring-only dependency

        self.siglip = SiglipScorer(SIGLIP, revision=SIGLIP_REVISION, local_files_only=False)
        self.lpips = LpipsOutside()
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", force_quick_gelu=True, device="cuda", precision="bf16"
        )
        self.clip.train(False)
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")

    def __call__(
        self, source: Image.Image, mask: np.ndarray[Any, Any], text: str, images: Sequence[Image.Image]
    ) -> list[dict[str, float]]:
        box = bbox_with_margin(mask, 0.15)
        outside = ~dilate(mask, OUTSIDE_DILATION_PX)
        n = len(images)
        deltas = batched_region_deltas(self.siglip, [source] * n, list(images), [box] * n, [text] * n, batch_size=64)
        preservation = self.lpips.outside_lpips_many([source] * n, list(images), [outside] * n, batch_size=16)
        crops = [im.crop(box) for im in [source, *images]]
        with torch.inference_mode():
            feats = self.clip.encode_image(
                torch.stack([self.preprocess(im) for im in crops]).cuda().to(torch.bfloat16), normalize=True
            ).float()
            text_feat = self.clip.encode_text(self.tokenizer([text]).cuda(), normalize=True).float()
            clip_delta = ((feats[1:] - feats[:1]) * text_feat).sum(-1).cpu().tolist()
        rows = []
        src = np.asarray(source)
        for image, d, c, p in zip(images, deltas, clip_delta, preservation, strict=True):
            mse, psnr = pixel_metrics(src, np.asarray(image), outside)
            rows.append(
                {
                    "region_delta": float(d),
                    "clip_delta": float(c),
                    "lpips_out": float(p),
                    "mse_out": mse,
                    "psnr_out": psnr,
                }
            )
        return rows


def name(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def padded(rows: list[Any]) -> list[Any]:
    return rows + [rows[-1]] * (BATCH - len(rows))
