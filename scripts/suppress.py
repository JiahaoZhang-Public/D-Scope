"""Generate a matched style triplet and check it with the generator's trained classifier."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from dscope.applications.suppression import load_config, runner
from dscope.applications.suppression._io import load_generator, write_csv
from dscope.applications.suppression.prompts import UNLEARNCANVAS_CLASSIFIER_STYLES
from dscope.sae.checkpoint import load_checkpoint
from scripts.download import download

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIERS = {
    "sana": "jiahaozhang2003/D-Scope-StyleClassifier-SANA-Sprint",
    "nitro": "jiahaozhang2003/D-Scope-StyleClassifier-Nitro-1-PixArt",
}
CONDITIONS = ("baseline", *runner.CONDITIONS)


def generate(recipe: dict[str, Any], out: Path) -> None:
    config = load_config(ROOT / "configs/paper/style_suppression/common10.yaml")
    family, style, seed = recipe["model"], recipe["style"], recipe["seed"]
    unit = recipe["unit"]
    items = [
        item
        for item in runner.evaluation_items(config, family)
        if item.style == style and item.object_name == recipe["object"]
    ]
    if len(items) != 1:
        raise ValueError("Choose a style and object from common10.yaml.")
    rules = {name: runner.FeatureRule(**rule) for name, rule in recipe["rules"].items()}
    data = ROOT / "data" / f"{family}-layer14"
    checkpoint = data / "sae/units" / unit / "best.pt"
    if not checkpoint.exists():
        download(unit, data)
    bundle = load_checkpoint(checkpoint)
    if bundle.metadata["unit_id"] != unit:
        raise ValueError(f"Expected {unit} at {checkpoint}")
    adapter, inference, batch_size = load_generator(
        config, family, device="cuda", cache_dir=None, local_files_only=False
    )
    print(f"{items[0].prompt} Seed {seed}")
    # The benchmark skips existing images. Always regenerate the triplet after a recipe change.
    with TemporaryDirectory(dir=out) as directory:
        root = Path(directory)
        quality = config["outputs"]["jpeg_quality"]
        runner.generate_baseline(
            adapter, inference, batch_size, items, [seed], family=family, output_root=root, jpeg_quality=quality
        )
        runner.generate_interventions(
            adapter,
            inference,
            batch_size,
            items,
            [seed],
            bundle,
            rules,
            [style],
            runner.target_styles(config, family),
            family=family,
            unit_id=unit,
            output_root=root,
            jpeg_quality=quality,
            **config["experiment"],
        )
        runner.image_path(root, family, items[0], seed).replace(out / "baseline.jpg")
        for condition in runner.CONDITIONS:
            path = runner.image_path(
                root, family, items[0], seed, unit_id=unit, target_style=style, condition=condition
            )
            path.replace(out / f"{condition}.jpg")


def check_triplet(predictions: list[str], target: str) -> bool:
    baseline, targeted, mismatched = predictions
    return baseline == target and targeted != target and mismatched == target


@torch.inference_mode()
def evaluate(family: str, target: str, images: list[Path], device: str) -> list[dict[str, Any]]:
    import timm

    models = os.environ.get("STYLE_MODELS")
    checkpoint = (
        Path(models) / family / "model.pt" if models else Path(hf_hub_download(CLASSIFIERS[family], "model.pt"))
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    labels = payload["classes"]
    if labels != list(UNLEARNCANVAS_CLASSIFIER_STYLES):
        raise ValueError("Unexpected style classifier class order")
    model = timm.create_model(payload["architecture"], pretrained=False, num_classes=len(labels))
    model.load_state_dict(payload["model_state_dict"])
    model.eval().to(device)
    transform = runner._classifier_transform()
    batch = []
    for path in images:
        with Image.open(path) as image:
            batch.append(transform(image.convert("RGB")))
    probs = model(torch.stack(batch).to(device)).softmax(dim=-1).cpu()
    return [
        {
            "condition": name,
            "predicted_style": labels[int(row.argmax())],
            "target_probability": float(row[labels.index(target)]),
        }
        for name, row in zip(CONDITIONS, probs, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--paper", action="store_true", help="Score the three bundled images without generation.")
    parser.add_argument("--out", type=Path, default=Path("runs/style"))
    args = parser.parse_args()
    recipe = load_config(args.recipe)
    out = args.out / args.recipe.stem
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.paper:
        prefix = args.recipe.parent / recipe["paper_prefix"]
        images = [prefix.with_name(f"{prefix.name}-{c}.jpg") for c in CONDITIONS]
    else:
        if device != "cuda":
            parser.error("Generation requires a CUDA GPU. Use --paper to score the bundled images on CPU.")
        generate(recipe, out)
        images = [out / f"{c}.jpg" for c in CONDITIONS]
    target = recipe["style"]
    rows = evaluate(recipe["model"], target, images, device)
    scores = out / ("paper-scores.csv" if args.paper else "scores.csv")
    write_csv(scores, rows)
    for row in rows:
        print(f"{row['condition']:12} {row['predicted_style']:18} P({target}) = {row['target_probability']:.6f}")
    if not check_triplet([row["predicted_style"] for row in rows], target):
        raise SystemExit(f"FAIL: check the three predictions in {scores}")
    print(f"PASS: target label changed only under targeted suppression. See {scores}")


if __name__ == "__main__":
    main()
