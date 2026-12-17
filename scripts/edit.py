"""Run fixed SANA-Sprint edits from the cookbook without retrieval or scoring."""

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image

from dscope.bench.environments import load_adapter
from dscope.models.environment import resolve_environment
from dscope.sae.checkpoint import load_checkpoint
from dscope.steering.calibration import load_residual_rms
from dscope.steering.generation import generate_composed_batch
from dscope.steering.masks import mask_image_to_token_mask
from scripts.download import download
from scripts.steering_eval.common import BASE_UNIT, DATA, SOURCE, protocol


def edit_batch(
    edits: list[dict[str, Any]], mask_dir: Path, directions: torch.Tensor
) -> tuple[list[str], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Use the same seed for the source, each edit alone and the combined edit."""
    if len(edits) not in (1, 2):
        raise ValueError("A recipe takes one or two edits.")
    names = ["source", "edited"] if len(edits) == 1 else ["source", "first", "second", "both"]
    batch_size = len(names)
    hooks = []
    for i, edit in enumerate(edits):
        with Image.open(mask_dir / edit["mask"]) as mask:
            tokens = mask_image_to_token_mask(mask, token_count=1024, token_grid=(32, 32))
        direction = directions[edit["feature"]]
        rho = torch.zeros(batch_size)
        rho[i + 1] = rho[-1] = edit["rho"]
        hooks.append((direction.expand(batch_size, -1), tokens.expand(batch_size, -1), rho))
    return names, hooks


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/edits"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The edit recipes require a CUDA GPU.")

    environment = resolve_environment(
        protocol(), "sana_student_default", device="cuda", cache_dir=None, local_files_only=False
    )
    scales = load_residual_rms(
        SOURCE / "configs/steering_eval/sana_student_rms.json",
        environment=environment,
        layer=14,
        hook_mode="block_output",
    )
    path = DATA / "sae/units" / BASE_UNIT / "best.pt"
    if not path.exists():
        download(BASE_UNIT, DATA)
    bundle = load_checkpoint(path)
    if bundle.metadata.get("unit_id") != BASE_UNIT:
        raise ValueError(f"Expected {BASE_UNIT} at {path}")
    directions = bundle.sae.decoder_directions().float().cpu()
    adapter = load_adapter(environment)
    spec = adapter.resolve_visual_hook(14, "block_output")
    for config in args.recipes:
        recipe = yaml.safe_load(config.read_text())
        names, hooks = edit_batch(recipe["edits"], config.parent, directions)
        images = generate_composed_batch(
            adapter,
            environment,
            spec,
            prompts=[recipe["prompt"]] * len(names),
            seeds=[recipe["seed"]] * len(names),
            edits=hooks,
            normalizer=bundle.normalizer,
            reference_l2=scales,
        )
        out = args.out / config.stem
        out.mkdir(parents=True, exist_ok=True)
        for name, image in zip(names, images, strict=True):
            image.save(out / f"{name}.png")
        print(out)


if __name__ == "__main__":
    main()
