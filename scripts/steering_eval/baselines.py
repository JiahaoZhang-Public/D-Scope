"""D-Scope against training-free baselines on SANA-Sprint, full benchmark (1,000 cases, seeds 0/1/2).

Every method sweeps a fixed 10-point strength grid on the same cases, seeds, cached source images and SAM 3 source
masks, and is scored with the benchmark metrics; strengths are then chosen by the common protocols (per-case best of
sweep; held-out strength per concept fold). Methods:

- ``dscope``: Mean-center TopK SAE, the case's contrastive top-1 feature of the benchmark run, applied inside the SAM 3
  mask at relative-L2 strength rho (paper protocol).
- ``ac_all`` / ``ac_late``: Attribute Control, learning-free token delta (``slider_baseline.py``), both steps / step 2.
- ``textsteer``: text-embedding steering (Ekin and Gandelsman 2026): the unit difference of means of the style-token
  embeddings of LLM-written contrastive sentence pairs (provided with ``--pairs``), added to the subject tokens of the
  source prompt at both steps (their local-edit token rule; constant schedule as in their code). Their elastic range
  search is replaced by the common strength grid and selection protocols.
- ``fluxspace`` / ``fluxspace_sam``: FluxSpace fine-grained editing (Dalva et al. 2025, official code) ported to
  SANA's cross-attention: in every block, the image-token cross-attention output a is edited as
  a + lambda * M * (a_e - proj_{a_null}(a_e)) per token and rescaled to the norm of a, with a_e and a_null the outputs
  for the edit concept and the empty prompt from the same queries; M is FluxSpace's attention mask (mean-over-heads
  attention of image queries to the edit-concept tokens, min-max normalised per image, sigmoid step at 0.5) or the
  SAM 3 source mask. Both inference steps; the coarse pooled-text edit has no SANA counterpart and is off.
- ``sega`` / ``sega_sam``: SEGA semantic guidance (Brack et al. 2023) on the transformer output: base + s * M *
  (v(edit concept) - v("")); M keeps the top 5% of |s * psi| per image and latent channel (the paper's setting for
  local edits) or is the SAM 3 source mask. Both steps (a 20% warm-up rounds to none at two steps); no momentum.

Stages: prepare, generate (sharded), merge, select, regenerate (selected outputs at full resolution with CLIP-H and
DFN), judge-jobs (blinded VLM inputs for ``pilot_api.py``). ``--illustrate`` runs prompts outside the benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import Tensor

from dscope.bench.environments import load_adapter
from dscope.bench.metrics.masks import bbox_with_margin, dilate
from dscope.bench.schema import load_cases
from dscope.models.environment import resolve_environment
from dscope.sae.checkpoint import load_checkpoint
from dscope.steering.calibration import load_residual_rms, seeded_generators
from dscope.steering.generation import adapter_images, generate_relative_l2_decoder_batch
from dscope.steering.masks import mask_image_to_token_mask
from scripts.steering_eval.common import BASE_UNIT, DATA, SOURCE, protocol, write_json, write_table
from scripts.steering_eval.slider_baseline import (
    ALPHAS,
    BATCH,
    OUTSIDE_DILATION_PX,
    PREFIXES,
    RHOS,
    PromptEncoder,
    Scorer,
    TextEdit,
    name,
    padded,
    positive_phrase,
    subject_word,
    token_delta,
)
from scripts.steering_eval.slider_summary import best_of_sweep, heldout

# Grids fixed from the pilot (configs/steering_eval/baselines_pilot.yaml: seven prompts outside the benchmark, seed 0,
# wide grids; FluxSpace re-piloted at 0.05-0.75 because lambda >= 1 already saturated) before any benchmark case was
# generated. Each spans no visible effect to saturation or collapse, as for Attribute Control.
FLUXSPACE_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0)
SEGA_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
GRIDS: dict[str, tuple[float, ...]] = {
    "dscope": RHOS,
    "ac_all": ALPHAS,
    "ac_late": ALPHAS,
    "textsteer": (2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0),
    "fluxspace": FLUXSPACE_GRID,
    "fluxspace_sam": FLUXSPACE_GRID,
    "sega": SEGA_GRID,
    "sega_sam": SEGA_GRID,
}
METHODS = tuple(GRIDS)
SEGA_QUANTILE = 0.95
FLUXSPACE_THRESHOLD = 0.5
THUMB = 256


# ----------------------------------------------------------------------------------------------- text steering
def style_terms(style: str) -> list[str]:
    return [part for part in re.split(r"[_\s]+", (style or "").strip()) if part]


def substring_spans(text: str, needles: Sequence[str]) -> list[tuple[int, int]]:
    """Case-insensitive substring spans of every needle, as in the authors' ``find_all_spans``."""
    spans, lowered = [], text.lower()
    for needle in needles:
        target, start = needle.lower(), 0
        while target and (index := lowered.find(target, start)) != -1:
            spans.append((index, index + len(target)))
            start = index + 1
    return spans


def span_positions(encoder: PromptEncoder, prompt: str, spans: Sequence[tuple[int, int]]) -> list[int]:
    """Window positions of every token overlapping a character span of the (lower-cased) prompt."""
    text = prompt.lower().strip()
    offset = len(encoder.prefix)
    encoder.pipeline.tokenizer.padding_side = "right"
    encoded = encoder.pipeline.tokenizer(
        encoder.prefix + text,
        padding="max_length",
        max_length=encoder.length,
        truncation=True,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    found = [
        p
        for p, (start, end) in enumerate(encoded["offset_mapping"])
        if end > start and any(start - offset < b and end - offset > a for a, b in spans)
    ]
    return [encoder.select.index(p) for p in found if p in encoder.select]


def steering_vector(encoder: PromptEncoder, pairs: Sequence[dict[str, str]]) -> tuple[Tensor, int]:
    """Unit difference of means of style-token mean-pooled embeddings (positive minus negative sentences)."""
    pos: list[Tensor | None] = []
    neg: list[Tensor | None] = []
    for start in range(0, len(pairs), 32):
        chunk = pairs[start : start + 32]
        for key, store in (("pos", pos), ("neg", neg)):
            sentences = [p[key] for p in chunk]
            embeds, _ = encoder.embed(sentences)
            for i, pair in enumerate(chunk):
                text = pair[key].lower().strip()
                positions = span_positions(encoder, text, substring_spans(text, style_terms(pair[f"{key}_style"])))
                store.append(embeds[i, positions].float().mean(0).cpu() if positions else None)
    kept = [(p, n) for p, n in zip(pos, neg, strict=True) if p is not None and n is not None]
    assert len(kept) >= 10, "too few usable contrastive pairs"
    difference = torch.stack([p for p, _ in kept]).mean(0) - torch.stack([n for _, n in kept]).mean(0)
    return difference / difference.norm(), len(kept)


# ------------------------------------------------------------------------------------------------- FluxSpace
class FluxSpaceEdit:
    """Per-block cross-attention edit; rows with zero strength keep the exact block output."""

    def __init__(
        self,
        transformer: Any,
        edit: tuple[Tensor, Tensor],
        null: tuple[Tensor, Tensor],
        keyword: Tensor,
        strength: Tensor,
        region: Tensor | None,
    ) -> None:
        self.transformer = transformer
        self.edit_raw, self.edit_mask = edit
        self.null_raw, self.null_mask = null
        self.keyword = keyword.float()  # [rows, text tokens] 1 on the edit concept's tokens
        self.strength = strength.float()
        self.region = region  # [rows, image tokens] or None for FluxSpace's own mask
        self.busy = False
        self.calls = 0
        self.handles: list[Any] = []

    def __enter__(self) -> FluxSpaceEdit:
        self.handles.append(self.transformer.register_forward_pre_hook(self.prepare, with_kwargs=True))
        for block in self.transformer.transformer_blocks:
            self.handles.append(block.attn2.register_forward_hook(self.edit_block, with_kwargs=True))
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self.handles:
            handle.remove()

    def prepare(self, module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        reference = kwargs["encoder_hidden_states"]
        rows, dtype, device = reference.shape[0], reference.dtype, reference.device
        inner = module.config.num_attention_heads * module.config.attention_head_dim

        def project(raw: Tensor) -> Tensor:
            projected = module.caption_projection(raw.to(device=device, dtype=dtype)).view(rows, -1, inner)
            return cast(Tensor, module.caption_norm(projected))

        def bias(mask: Tensor) -> Tensor:
            return ((1 - mask.to(device=device, dtype=dtype)) * -10000.0).unsqueeze(1)

        self.edit, self.null = project(self.edit_raw), project(self.null_raw)
        self.edit_bias, self.null_bias = bias(self.edit_mask), bias(self.null_mask)
        self.calls += 1

    def attention_mask(self, attn: Any, hidden: Tensor) -> Tensor:
        query, key = attn.to_q(hidden), attn.to_k(self.edit)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        rows, tokens, _ = query.shape
        heads = attn.heads
        dim = query.shape[-1] // heads
        query = query.view(rows, tokens, heads, dim).transpose(1, 2).float()
        key = key.view(rows, -1, heads, dim).transpose(1, 2).float()
        logits = query @ key.transpose(-1, -2) / dim**0.5 + self.edit_bias.float()[:, None]
        probs = logits.softmax(-1).mean(1)  # [rows, image tokens, text tokens]
        keyword = self.keyword.to(probs.device)
        response = (probs * keyword[:, None, :]).sum(-1) / keyword.sum(-1, keepdim=True)
        low, high = response.amin(1, keepdim=True), response.amax(1, keepdim=True)
        response = (response - low) / (high - low).clamp_min(1e-12)
        return (torch.sigmoid(10 * (response - 0.5)) >= FLUXSPACE_THRESHOLD).float()

    def edit_block(self, module: Any, args: Any, kwargs: dict[str, Any], output: Tensor) -> Tensor | None:
        if self.busy:
            return None
        hidden = args[0] if args else kwargs["hidden_states"]
        self.busy = True
        try:
            edited_out = module(hidden, encoder_hidden_states=self.edit, attention_mask=self.edit_bias)
            null_out = module(hidden, encoder_hidden_states=self.null, attention_mask=self.null_bias)
            mask = self.attention_mask(module, hidden) if self.region is None else self.region.to(hidden.device)
        finally:
            self.busy = False
        base, e, n = output.float(), edited_out.float(), null_out.float()
        direction = e - (e * n).sum(-1, keepdim=True) / (n.pow(2).sum(-1, keepdim=True) + 1e-10) * n
        strength = self.strength.to(base.device)[:, None, None]
        result = base + strength * mask.float()[..., None] * direction
        result = result * base.norm(dim=-1, keepdim=True) / result.norm(dim=-1, keepdim=True).clamp_min(1e-10)
        return torch.where(strength != 0, result, base).to(output.dtype)


# ------------------------------------------------------------------------------------------------------ SEGA
class SegaGuidance:
    """Wraps the transformer call: base, edit-concept and empty-prompt predictions in one batch."""

    def __init__(
        self,
        transformer: Any,
        edit: tuple[Tensor, Tensor],
        null: tuple[Tensor, Tensor],
        strength: Tensor,
        region: Tensor | None,
    ) -> None:
        self.transformer = transformer
        self.edit_raw, self.edit_mask = edit
        self.null_raw, self.null_mask = null
        self.strength = strength.float()
        self.region = region  # [rows, 1, h, w] or None for SEGA's own mask
        self.calls = 0

    def __enter__(self) -> SegaGuidance:
        self.original = self.transformer.forward
        self.transformer.forward = self.forward
        return self

    def __exit__(self, *exc: object) -> None:
        self.transformer.forward = self.original

    def forward(self, hidden_states: Tensor, *args: Any, **kwargs: Any) -> Any:
        assert not args, "SANA-Sprint passes everything but the latents by keyword"
        rows = hidden_states.shape[0]

        def triple(value: Any) -> Any:
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == rows:
                return torch.cat([value, value, value])
            return value

        text = kwargs["encoder_hidden_states"]
        mask = kwargs["encoder_attention_mask"]
        call = {k: triple(v) for k, v in kwargs.items() if k not in ("encoder_hidden_states", "encoder_attention_mask")}
        call["encoder_hidden_states"] = torch.cat(
            [text, self.edit_raw.to(text.device, text.dtype), self.null_raw.to(text.device, text.dtype)]
        )
        call["encoder_attention_mask"] = torch.cat(
            [mask, self.edit_mask.to(mask.device, mask.dtype), self.null_mask.to(mask.device, mask.dtype)]
        )
        return_dict = call.pop("return_dict", True)
        output = self.original(triple(hidden_states), return_dict=False, **call)[0]
        base, edit, null = output.float().chunk(3)
        strength = self.strength.to(base.device)[:, None, None, None]
        gamma = strength * (edit - null)
        if self.region is None:
            flat = gamma.abs().flatten(2)
            threshold = torch.quantile(flat, SEGA_QUANTILE, dim=2, keepdim=True)
            keep = (flat >= threshold).float().view_as(gamma)
        else:
            keep = self.region.to(base.device).float()
        result = torch.where(strength != 0, base + keep * gamma, base).to(output.dtype)
        self.calls += 1
        if return_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=result)
        return (result,)


# --------------------------------------------------------------------------------------------------- context
class Context:
    """Model, encoder, method inputs and references shared by all stages."""

    def __init__(self, root: Path, *, with_sae: bool = True) -> None:
        self.root = root
        cfg = protocol()
        self.environment = resolve_environment(
            cfg, "sana_student_default", device="cuda", cache_dir=None, local_files_only=False
        )
        assert not self.environment.uses_cfg
        self.adapter = load_adapter(self.environment)
        self.pipeline = cast(Any, self.adapter).pipeline
        self.transformer = self.adapter.visual_transformer()
        self.encoder = PromptEncoder(self.pipeline)
        self.spec = self.adapter.resolve_visual_hook(14, "block_output")
        self.scales = load_residual_rms(
            DATA / "calibration/residual-rms.json", environment=self.environment, layer=14, hook_mode="block_output"
        )
        if with_sae:
            self.bundle = load_checkpoint(DATA / "sae/units" / BASE_UNIT / "best.pt")
            assert self.bundle.metadata["unit_id"] == BASE_UNIT
            self.directions = self.bundle.sae.decoder_directions().float().cpu()
        self.refs: dict[tuple[str, int], tuple[Image.Image, np.ndarray[Any, Any], Tensor]] = {}
        self.text_cache: dict[str, tuple[Tensor, Tensor]] = {}

    def reference(self, case_id: str, seed: int) -> tuple[Image.Image, np.ndarray[Any, Any], Tensor]:
        key = (case_id, seed)
        if key not in self.refs:
            directory = DATA / f"references/seed-{seed}/references" / case_id / f"seed{seed}"
            with Image.open(directory / "source.png") as image:
                source = image.convert("RGB")
            with Image.open(directory / "mask_source.png") as image:
                tokens = mask_image_to_token_mask(image, token_count=1024, token_grid=(32, 32))
                mask = np.asarray(image.convert("L")) >= 128
            if len(self.refs) > 4096:
                self.refs.clear()
            self.refs[key] = (source, mask, tokens)
        return self.refs[key]

    def text(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor]:
        """Raw prompt embeddings and attention masks, cached per prompt."""
        missing = sorted({p for p in prompts if p not in self.text_cache})
        for start in range(0, len(missing), 32):
            chunk = missing[start : start + 32]
            embeds, masks = self.encoder.embed(chunk)
            for i, prompt in enumerate(chunk):
                self.text_cache[prompt] = (embeds[i].cpu(), masks[i].cpu())
        return (
            torch.stack([self.text_cache[p][0] for p in prompts]),
            torch.stack([self.text_cache[p][1] for p in prompts]),
        )

    def generate(self, prompts: Sequence[str], seeds: Sequence[int]) -> list[Any]:
        output = self.adapter.generate_images(
            list(prompts),
            self.environment.inference,
            generator=seeded_generators(self.adapter.device, seeds),
            output_type="pil",
        )
        return adapter_images(output, len(prompts))


# ------------------------------------------------------------------------------------------------------ inputs
def prepare_inputs(ctx: Context, cases: Sequence[Any], pairs_file: Path | None, out: Path) -> None:
    """Per-case method inputs: subject tokens, Attribute Control deltas, steering vectors, D-Scope features."""
    out.mkdir(parents=True, exist_ok=True)
    rows, deltas = [], {}
    for case in cases:
        subject = subject_word(case.source_prompt, case.region_concept)
        positive = positive_phrase(case.target_concept, subject, case.region_concept)
        negative = (
            positive_phrase(case.source_conflict_concept, subject, case.region_concept)
            if case.source_conflict_concept
            else subject
        )
        key = f"{positive} || {negative}"
        if key not in deltas:
            deltas[key] = token_delta(ctx.encoder, [(positive, negative)], PREFIXES).cpu()
        reference = case.source_conflict_concept or case.region_concept
        rows.append(
            {
                "case_id": case.case_id,
                "target_id": case.target_id,
                "subject": subject,
                "subject_positions": " ".join(map(str, ctx.encoder.positions(case.source_prompt, subject))),
                "ac_key": key,
                "edit_prompt": case.target_concept,
                "edit_positions": " ".join(map(str, ctx.encoder.positions(case.target_concept, case.target_concept))),
                "textsteer_concept": f"{case.target_concept} vs {reference}",
            }
        )
    vectors, counts = {}, {}
    if pairs_file is not None:
        latest: dict[str, dict[str, Any]] = {}
        for line in pairs_file.read_text().splitlines():
            record = json.loads(line)
            if len(record["pairs"]) >= len(latest.get(record["concept"], {"pairs": []})["pairs"]):
                latest[record["concept"]] = record
        for concept in sorted({r["textsteer_concept"] for r in rows} | set(latest)):
            if concept in latest:
                vectors[concept], counts[concept] = steering_vector(ctx.encoder, latest[concept]["pairs"])
    frame = pd.DataFrame(rows)
    frame["textsteer_pairs"] = frame["textsteer_concept"].map(counts)
    frame.to_parquet(out / "plan.parquet", index=False)
    save_file({k: v.contiguous() for k, v in deltas.items()}, str(out / "ac_deltas.safetensors"))
    if vectors:
        save_file({k: v.contiguous() for k, v in vectors.items()}, str(out / "textsteer.safetensors"))
    print(json.dumps({"cases": len(rows), "ac_deltas": len(deltas), "steering_vectors": len(vectors)}), flush=True)


class Inputs:
    def __init__(self, root: Path) -> None:
        self.plan = pd.read_parquet(root / "plan.parquet").set_index("case_id")
        self.ac = load_file(str(root / "ac_deltas.safetensors"))
        path = root / "textsteer.safetensors"
        self.textsteer = load_file(str(path)) if path.exists() else {}

    def subject_mask(self, case_id: str, length: int = 300) -> Tensor:
        mask = torch.zeros(length)
        mask[[int(p) for p in str(self.plan.loc[case_id, "subject_positions"]).split()]] = 1.0
        return mask

    def edit_keyword(self, case_id: str, length: int = 300) -> Tensor:
        mask = torch.zeros(length)
        mask[[int(p) for p in str(self.plan.loc[case_id, "edit_positions"]).split()]] = 1.0
        return mask


# -------------------------------------------------------------------------------------------------- generation
def generate_rows(
    ctx: Context,
    inputs: Inputs,
    method: str,
    rows: Sequence[tuple[str, int, float]],
    prompt_of: Callable[[str], str],
    region_of: Callable[[str, int], Tensor],
    features: dict[str, int] | None = None,
) -> list[Any]:
    """One fixed-size batch of (case, seed, strength) rows for one method."""
    prompts = [prompt_of(c) for c, _, _ in rows]
    seeds = [s for _, s, _ in rows]
    strength = torch.tensor([r for _, _, r in rows], dtype=torch.float32)
    if method == "dscope":
        assert features is not None
        images, reports = generate_relative_l2_decoder_batch(
            ctx.adapter,
            ctx.environment,
            ctx.spec,
            prompts=prompts,
            seeds=seeds,
            directions=ctx.directions[[features[c] for c, _, _ in rows]],
            normalizer=ctx.bundle.normalizer,
            token_masks=torch.stack([region_of(c, s) for c, s, _ in rows]),
            rho=strength,
            reference_l2=ctx.scales,
        )
        assert all(float(r["relative_l2_error_max"]) < 0.02 for r in reports)
        return images
    if method in ("ac_all", "ac_late", "textsteer"):
        if method == "textsteer":
            delta = torch.stack([inputs.textsteer[str(inputs.plan.loc[c, "textsteer_concept"])] for c, _, _ in rows])
        else:
            delta = torch.stack([inputs.ac[str(inputs.plan.loc[c, "ac_key"])] for c, _, _ in rows])
        edit = TextEdit(
            delta,
            torch.stack([inputs.subject_mask(c) for c, _, _ in rows]),
            strength,
            (1,) if method == "ac_late" else (0, 1),
        )
        handle = ctx.transformer.register_forward_pre_hook(edit, with_kwargs=True)
        try:
            images = ctx.generate(prompts, seeds)
        finally:
            handle.remove()
        assert edit.calls == 2
        return images
    edit_text = ctx.text([str(inputs.plan.loc[c, "edit_prompt"]) for c, _, _ in rows])
    null_text = ctx.text([""] * len(rows))
    use_sam = method.endswith("_sam")
    if method.startswith("fluxspace"):
        region = torch.stack([region_of(c, s) for c, s, _ in rows]) if use_sam else None
        keyword = torch.stack([inputs.edit_keyword(c) for c, _, _ in rows])
        with FluxSpaceEdit(ctx.transformer, edit_text, null_text, keyword, strength, region) as fluxspace:
            images = ctx.generate(prompts, seeds)
        assert fluxspace.calls == 2
        return images
    if method.startswith("sega"):
        region = torch.stack([region_of(c, s).view(1, 32, 32) for c, s, _ in rows]) if use_sam else None
        with SegaGuidance(ctx.transformer, edit_text, null_text, strength, region) as sega:
            images = ctx.generate(prompts, seeds)
        assert sega.calls == 2
        return images
    raise ValueError(method)


def jobs_for(
    method: str, case_ids: Iterable[str], seeds: Iterable[int], valid: Callable[[str, int], bool]
) -> list[tuple[str, str, int, float]]:
    return [(method, c, s, r) for c in case_ids for s in seeds if valid(c, s) for r in GRIDS[method]]


def stem(method: str, case_id: str, seed: int, strength: float) -> str:
    return f"{method}__{case_id}__s{seed}__{name(strength)}"


def run_generation(ctx: Context, inputs: Inputs, args: argparse.Namespace) -> None:
    root: Path = args.root
    cases = {case.case_id: case for case in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    order = sorted(cases)
    mine = [c for i, c in enumerate(order) if i % args.num_shards == args.shard]
    seeds = [int(s) for s in args.seeds]
    features_file = Path(__file__).parent / "data/top1_features.csv"
    per_case = pd.read_csv(features_file)
    chosen = per_case[(per_case.unit == BASE_UNIT) & (per_case.retrieval == "contrastive")]
    features = chosen.groupby("case_id")["feature_id"].agg(lambda s: int(s.iloc[0])).to_dict()

    def valid(case_id: str, seed: int) -> bool:
        _, mask, tokens = ctx.reference(case_id, seed)
        return bool(tokens.sum() >= 2 and (~dilate(mask, OUTSIDE_DILATION_PX)).any())

    scorer = Scorer()
    (root / "metrics").mkdir(parents=True, exist_ok=True)
    started, done = time.perf_counter(), 0
    for method in args.methods:
        todo = [j for j in jobs_for(method, mine, seeds, valid) if not (root / "metrics" / f"{stem(*j)}.json").exists()]
        print(f"{method}: {len(todo)} jobs on shard {args.shard}/{args.num_shards}", flush=True)
        for start in range(0, len(todo), BATCH):
            chunk = todo[start : start + BATCH]
            rows = [(c, s, r) for _, c, s, r in padded(list(chunk))]
            images = generate_rows(
                ctx,
                inputs,
                method,
                rows,
                lambda c: cases[c].source_prompt,
                lambda c, s: ctx.reference(c, s)[2],
                features,
            )[: len(chunk)]
            groups: dict[tuple[str, int], list[int]] = {}
            for i, (_, c, s, _) in enumerate(chunk):
                groups.setdefault((c, s), []).append(i)
            for (case_id, seed), index in groups.items():
                source, mask, _ = ctx.reference(case_id, seed)
                scores = scorer(source, mask, cases[case_id].target_concept, [images[i] for i in index])
                for i, metric in zip(index, scores, strict=True):
                    _, _, _, strength = chunk[i]
                    key = stem(method, case_id, seed, strength)
                    thumb = root / "thumbs" / method / case_id / f"s{seed}" / f"{name(strength)}.jpg"
                    thumb.parent.mkdir(parents=True, exist_ok=True)
                    images[i].resize((THUMB, THUMB), Image.Resampling.LANCZOS).save(thumb, quality=85)
                    row = {"method": method, "case_id": case_id, "seed": seed, "strength": strength, **metric}
                    row["feature_id"] = features[case_id] if method == "dscope" else -1
                    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
                    write_json(root / "metrics" / f"{key}.json", clean)
            done += len(chunk)
            if (start // BATCH) % 20 == 0:
                rate = done / (time.perf_counter() - started)
                print(f"{method}: {start + len(chunk)}/{len(todo)} ({rate:.2f} outputs/s)", flush=True)


def work(ctx: Context, inputs: Inputs, args: argparse.Namespace) -> None:
    """Claim shards one at a time through exclusive lock files on the shared volume, so workers can join later."""
    import os
    import socket

    claims = args.root / "claims"
    claims.mkdir(exist_ok=True)
    for shard in range(args.num_shards):
        claim = claims / f"generate-{shard}-of-{args.num_shards}"
        try:
            handle = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(handle, f"{socket.gethostname()} {time.time()}\n".encode())
        os.close(handle)
        args.shard = shard
        run_generation(ctx, inputs, args)
        (claims / f"done-{shard}-of-{args.num_shards}").write_text(socket.gethostname())


# --------------------------------------------------------------------------------------- merge / select / judge
def merge(root: Path) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor

    paths = sorted((root / "metrics").glob("*.json"))
    with ThreadPoolExecutor(64) as pool:  # many small files on a network volume
        rows = list(pool.map(lambda p: json.loads(p.read_text()), paths, chunksize=256))
    frame = pd.DataFrame(rows)
    frame["valid"] = True
    write_table(root / "metrics.parquet", frame)
    print(frame.groupby("method").size().to_string(), flush=True)
    return frame


def select(root: Path) -> pd.DataFrame:
    cases = {case.case_id: case for case in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    frame = pd.read_parquet(root / "metrics.parquet")
    frame["target_id"] = frame["case_id"].map(lambda c: cases[c].target_id)
    folds = json.loads((Path(__file__).parent / "data/folds.json").read_text())
    best = best_of_sweep(frame).assign(protocol="best_of_sweep")
    held, strengths = heldout(frame, folds)
    strengths.to_csv(root / "heldout_strengths.csv", index=False)
    chosen = pd.concat([best, held.assign(protocol="heldout")], ignore_index=True)
    chosen["key"] = [
        stem(m, c, int(s), float(r))
        for m, c, s, r in chosen[["method", "case_id", "seed", "strength"]].itertuples(index=False)
    ]
    write_table(root / "selection.parquet", chosen)
    print(json.dumps({"selected": len(chosen), "unique": int(chosen["key"].nunique())}), flush=True)
    return chosen


class HugeClip:
    """CLIP-H (LAION-2B) and DFN-5B ViT-H-14 target gains in the 15%-margin box of the source mask."""

    def __init__(self) -> None:
        import open_clip  # scoring-only dependency

        self.models = {}
        for column, tag in (("clip_h_delta", "laion2b_s32b_b79k"), ("dfn_delta", "dfn5b")):
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-H-14", pretrained=tag, force_quick_gelu=tag == "dfn5b", device="cuda", precision="bf16"
            )
            model.train(False)
            self.models[column] = (model, preprocess, open_clip.get_tokenizer("ViT-H-14"))

    def __call__(
        self, source: Image.Image, mask: np.ndarray[Any, Any], text: str, image: Image.Image
    ) -> dict[str, float]:
        box = bbox_with_margin(mask, 0.15)
        out = {}
        for column, (model, preprocess, tokenizer) in self.models.items():
            with torch.inference_mode():
                feats = model.encode_image(
                    torch.stack([preprocess(im.crop(box)) for im in (source, image)]).cuda().to(torch.bfloat16),
                    normalize=True,
                ).float()
                text_feat = model.encode_text(tokenizer([text]).cuda(), normalize=True).float()
            out[column] = float(((feats[1] - feats[0]) * text_feat[0]).sum())
        return out


def regenerate(ctx: Context, inputs: Inputs, args: argparse.Namespace) -> None:
    """Selected outputs at full resolution (JPEG q95), with CLIP-H and DFN and a parity rescoring."""
    root: Path = args.root
    cases = {case.case_id: case for case in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    selection = pd.read_parquet(root / "selection.parquet").drop_duplicates("key")
    selection = selection.sort_values(["method", "case_id", "seed", "strength"])
    keys = sorted(selection["key"])
    mine = set(k for i, k in enumerate(keys) if i % args.num_shards == args.shard)
    selection = selection[selection["key"].isin(mine)]
    out_dir = root / "metrics-selected"
    out_dir.mkdir(exist_ok=True)
    selection = selection[[not (out_dir / f"{k}.json").exists() for k in selection["key"]]]
    features_file = Path(__file__).parent / "data/top1_features.csv"
    per_case = pd.read_csv(features_file)
    chosen = per_case[(per_case.unit == BASE_UNIT) & (per_case.retrieval == "contrastive")]
    features = chosen.groupby("case_id")["feature_id"].agg(lambda s: int(s.iloc[0])).to_dict()
    scorer, huge = Scorer(), HugeClip()
    print(f"regenerate: {len(selection)} outputs on shard {args.shard}/{args.num_shards}", flush=True)
    for method, group in selection.groupby("method"):
        records = group.to_dict("records")
        for start in range(0, len(records), BATCH):
            chunk = records[start : start + BATCH]
            rows = [(r["case_id"], int(r["seed"]), float(r["strength"])) for r in padded(list(chunk))]
            images = generate_rows(
                ctx,
                inputs,
                str(method),
                rows,
                lambda c: cases[c].source_prompt,
                lambda c, s: ctx.reference(c, s)[2],
                features,
            )[: len(chunk)]
            for record, image in zip(chunk, images, strict=True):
                case_id, seed = record["case_id"], int(record["seed"])
                source, mask, _ = ctx.reference(case_id, seed)
                text = cases[case_id].target_concept
                metric = {**scorer(source, mask, text, [image])[0], **huge(source, mask, text, image)}
                target = (
                    root / "selected" / str(method) / case_id / f"s{seed}" / f"{name(float(record['strength']))}.jpg"
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                image.save(target, quality=95)
                row = {
                    "key": record["key"],
                    "method": method,
                    "case_id": case_id,
                    "seed": seed,
                    "strength": float(record["strength"]),
                    "image": str(target.relative_to(root)),
                    **metric,
                }
                clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
                write_json(out_dir / f"{record['key']}.json", clean)
            print(f"regenerate {method}: {min(start + BATCH, len(records))}/{len(records)}", flush=True)


def judge_jobs(root: Path) -> None:
    """Blinded judge inputs for pilot_api.py: source, edited output, aligned target mask; no method labels."""
    cases = {case.case_id: case for case in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    selected = pd.DataFrame([json.loads(p.read_text()) for p in sorted((root / "metrics-selected").glob("*.json"))])
    jobs, labels = [], []
    for row in selected.to_dict("records"):
        seed = int(row["seed"])
        reference = DATA / f"references/seed-{seed}/references" / row["case_id"] / f"seed{seed}"
        blind = hashlib.sha256(row["key"].encode()).hexdigest()[:16]
        jobs.append(
            {
                "id": f"judge-{blind}",
                "purpose": "judge",
                "query": cases[row["case_id"]].target_concept,
                "case_id": row["case_id"],
                "evaluation_id": blind,
                "images": [str(reference / "source.png"), str(root / row["image"]), str(reference / "mask_source.png")],
            }
        )
        labels.append(
            {
                "evaluation_id": blind,
                "key": row["key"],
                "method": row["method"],
                "case_id": row["case_id"],
                "seed": seed,
                "strength": row["strength"],
            }
        )
    folder = root / "judge-inputs"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261108)
    order = rng.permutation(len(jobs))
    (folder / "jobs.json").write_text(json.dumps([jobs[i] for i in order]))
    pd.DataFrame(labels).to_parquet(root / "judge-labels.parquet", index=False)
    print(json.dumps({"jobs": len(jobs)}), flush=True)


# ------------------------------------------------------------------------------------------------ illustrations
def illustrate(ctx: Context, args: argparse.Namespace) -> None:
    """Prompts outside the benchmark with existing sources and SAM 3 masks (slider_baseline.py --illustrate)."""
    from dscope.retrieval.text import SiglipTextEncoder
    from scripts.steering_eval.common import SIGLIP, SIGLIP_REVISION
    from scripts.steering_eval.retrieval_stage import retrieve

    spec = yaml.safe_load(Path(args.illustrate).read_text())
    out: Path = args.root
    previous: Path = Path(
        spec["sources"]
    )  # an illustrate root of slider_baseline.py (images/<id>/s<seed>/source_0.png)
    items = spec["cases"]
    seeds = [int(s) for s in spec["seeds"]]
    grids = {m: tuple(float(v) for v in spec.get("grids", {}).get(m, GRIDS[m])) for m in spec["methods"]}
    pairs_file = Path(spec["pairs"]) if spec.get("pairs") else None
    vectors = {}
    if pairs_file is not None:
        latest: dict[str, dict[str, Any]] = {}
        for line in pairs_file.read_text().splitlines():
            record = json.loads(line)
            latest[record["concept"]] = record
        for item in items:
            concept = item.get("textsteer_concept", f"{item['target']} vs {item.get('reference', item['region'])}")
            item["textsteer_concept"] = concept
            if concept in latest:
                vectors[concept], _ = steering_vector(ctx.encoder, latest[concept]["pairs"])
    plan: list[dict[str, Any]] = []
    deltas: dict[str, Tensor] = {}
    for item in items:
        subject = item.get("subject") or subject_word(item["prompt"], item["region"])
        plan.append(
            {
                "case_id": item["id"],
                "subject_positions": " ".join(map(str, ctx.encoder.positions(item["prompt"], subject))),
                "ac_key": "unused",
                "edit_prompt": item["target"],
                "edit_positions": " ".join(map(str, ctx.encoder.positions(item["target"], item["target"]))),
                "textsteer_concept": item.get("textsteer_concept", ""),
            }
        )
    inputs = Inputs.__new__(Inputs)
    inputs.plan = pd.DataFrame(plan).set_index("case_id")
    inputs.ac = deltas
    inputs.textsteer = vectors
    encoder = SiglipTextEncoder(model_id=SIGLIP, revision=SIGLIP_REVISION, device="cuda", local_files_only=False)
    queries = torch.stack([encoder(i["target"]) - encoder(i.get("reference", i["region"])) for i in items])
    found = retrieve(load_file(str(DATA / "indexes/units" / BASE_UNIT / "index.safetensors")), queries)
    features = {item["id"]: int(found["feature_id"][k]) for k, item in enumerate(items)}
    del encoder

    def region(case_id: str, seed: int) -> Tensor:
        with Image.open(previous / "masks" / case_id / f"s{seed}.png") as image:
            return mask_image_to_token_mask(image, token_count=1024, token_grid=(32, 32))

    prompts = {item["id"]: item["prompt"] for item in items}
    scorer = Scorer()
    metrics = []
    for method, grid in grids.items():
        todo = [(c, s, r) for c in prompts for s in seeds for r in grid]
        todo = [j for j in todo if not (out / "images" / j[0] / f"s{j[1]}" / f"{method}_{name(j[2])}.png").exists()]
        for start in range(0, len(todo), BATCH):
            chunk = todo[start : start + BATCH]
            images = generate_rows(ctx, inputs, method, padded(list(chunk)), lambda c: prompts[c], region, features)
            for (c, s, r), image in zip(chunk, images[: len(chunk)], strict=True):
                target = out / "images" / c / f"s{s}" / f"{method}_{name(r)}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                image.save(target)
        print(f"illustrate {method}: done", flush=True)
    for item in items:
        for s in seeds:
            with Image.open(previous / "images" / item["id"] / f"s{s}" / "source_0.png") as image:
                source = image.convert("RGB")
            with Image.open(previous / "masks" / item["id"] / f"s{s}.png") as image:
                mask = np.asarray(image.convert("L")) >= 128
            for method, grid in grids.items():
                outputs = []
                for r in grid:
                    with Image.open(out / "images" / item["id"] / f"s{s}" / f"{method}_{name(r)}.png") as image:
                        outputs.append(image.convert("RGB"))
                for r, metric in zip(grid, scorer(source, mask, item["target"], outputs), strict=True):
                    metrics.append({"case_id": item["id"], "seed": s, "method": method, "strength": r, **metric})
    write_table(out / "metrics.parquet", pd.DataFrame(metrics))
    write_json(out / "features.json", features)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=[
            "prepare",
            "generate",
            "work",
            "merge",
            "select",
            "regenerate",
            "judge-jobs",
            "illustrate",
        ],
        required=True,
    )
    parser.add_argument("--methods", nargs="*", default=["dscope", "ac_all", "ac_late", "fluxspace_sam"])
    parser.add_argument("--seeds", nargs="*", default=[0, 1, 2])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--pairs", type=Path, default=None, help="Optional contrastive text pairs (pairs.jsonl)")
    parser.add_argument("--illustrate", default=None)
    args = parser.parse_args()
    root: Path = args.root
    if args.stage == "merge":
        merge(root)
        return
    if args.stage == "select":
        select(root)
        return
    if args.stage == "judge-jobs":
        judge_jobs(root)
        return
    ctx = Context(root, with_sae=args.stage != "prepare")
    if args.stage == "prepare":
        cases = load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")
        prepare_inputs(ctx, cases, args.pairs, root / "inputs")
    elif args.stage == "illustrate":
        illustrate(ctx, args)
    else:
        inputs = Inputs(root / "inputs")
        if args.stage == "generate":
            run_generation(ctx, inputs, args)
        elif args.stage == "work":
            work(ctx, inputs, args)
        else:
            regenerate(ctx, inputs, args)


if __name__ == "__main__":
    main()
