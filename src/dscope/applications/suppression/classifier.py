"""Generator-specific UnlearnCanvas style classifiers (paper App. F.1, Tabs. 10-11).

The style evaluators of the style-suppression study, one per generator, behind
``dscope suppress classifier plan | generate | prepare | train | evaluate``:

- *Dataset.* 50 UnlearnCanvas styles plus the plain ``Seed_Images`` class x
  20 objects x the first 20 official anchor prompts of each object. Prompt
  indices 1-18 are the training split and 19-20 the validation split; the
  seed of a sample depends only on its object and prompt index
  (``seed_base + object_index * prompts_per_object + prompt_index - 1``), so
  every class of a content prompt shares its initial noise.
- *Classifier.* An ImageNet-21k ViT-L/16 fine-tuned as a 51-way classifier
  with Adam, cosine annealing, fixed seed; the checkpoint with the best
  validation top-1 accuracy is kept as ``best.pt``.
- *Evaluation.* ``evaluate`` scores any image index (``path``, ``kind``,
  ``expected_style``), for example the baseline screens of the suppression
  runner, which produced the paper's *External* columns.

``timm`` and ``torchvision`` come with the ``suppression`` extra; W&B logging
needs the ``wandb`` extra unless the mode is ``disabled``.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from dscope.applications.suppression._io import (
    batches,
    load_generator,
    read_csv,
    save_jpeg,
    valid_image,
    write_csv,
)
from dscope.applications.suppression.prompts import UNLEARNCANVAS_CLASSIFIER_STYLES, UNLEARNCANVAS_OBJECTS
from dscope.applications.suppression.resources import prompt_path
from dscope.steering.calibration import seeded_generators

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "GeneratedStyleDataset",
    "HubStyleDataset",
    "IndexedStyleDataset",
    "Sample",
    "Split",
    "build_samples",
    "dataset_counts",
    "evaluate_checkpoint",
    "evaluate_loader",
    "generate_dataset",
    "prepare_dataset",
    "train_classifier",
]

Split = Literal["train", "validation"]
WandbMode = Literal["online", "offline", "disabled", "shared"]
TRAIN_IMAGES = 18_360
VALIDATION_IMAGES = 2_040


@dataclass(frozen=True)
class Sample:
    """One generated classifier image: its class, prompt, seed and path under the dataset root."""

    model: str
    split: Split
    class_name: str
    class_index: int
    object_name: str
    prompt_index: int
    prompt: str
    seed: int
    relative_path: str


# ---------------------------------------------------------------------------
# Dataset plan.
# ---------------------------------------------------------------------------


def _prompt_lines(resource_root: str | Path, object_name: str, count: int) -> list[str]:
    path = prompt_path(resource_root, object_name)
    lines = [line.strip().removesuffix(".") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < count:
        raise ValueError(f"{path} has {len(lines)} prompts, expected at least {count}")
    return lines[:count]


def build_samples(config: Mapping[str, Any], resource_root: str | Path, model: str) -> tuple[Sample, ...]:
    """Every sample of the 51-class dataset of one generator, in class, object, prompt order."""
    dataset = cast(Mapping[str, Any], config["dataset"])
    prompt_count = int(dataset["prompts_per_object"])
    train_count = int(dataset["train_prompts_per_object"])
    if not 0 < train_count < prompt_count:
        raise ValueError("train_prompts_per_object must be between zero and prompts_per_object")
    style_template = str(dataset["style_prompt"])
    plain_template = str(dataset["plain_prompt"])
    seed_base = int(dataset["seed_base"])
    samples = []
    for class_index, class_name in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES):
        for object_index, object_name in enumerate(UNLEARNCANVAS_OBJECTS):
            for prompt_index, content in enumerate(_prompt_lines(resource_root, object_name, prompt_count), start=1):
                split: Split = "train" if prompt_index <= train_count else "validation"
                prompt = (
                    plain_template.format(content=content)
                    if class_name == "Seed_Images"
                    else style_template.format(content=content, style=class_name.replace("_", " "))
                )
                samples.append(
                    Sample(
                        model=model,
                        split=split,
                        class_name=class_name,
                        class_index=class_index,
                        object_name=object_name,
                        prompt_index=prompt_index,
                        prompt=prompt,
                        seed=seed_base + object_index * prompt_count + prompt_index - 1,
                        relative_path=str(
                            Path("images") / split / class_name / f"{object_name}_{prompt_index:02d}.jpg"
                        ),
                    )
                )
    paths = [sample.relative_path for sample in samples]
    if len(paths) != len(set(paths)):
        raise ValueError("dataset image paths must be unique")
    return tuple(samples)


def dataset_counts(config: Mapping[str, Any], resource_root: str | Path) -> dict[str, int]:
    """Class, object and image counts of the dataset (``dscope suppress classifier plan``)."""
    samples = build_samples(config, resource_root, "sana")
    return {
        "classes": len(UNLEARNCANVAS_CLASSIFIER_STYLES),
        "objects": len(UNLEARNCANVAS_OBJECTS),
        "images_per_model": len(samples),
        "train_images_per_model": sum(sample.split == "train" for sample in samples),
        "validation_images_per_model": sum(sample.split == "validation" for sample in samples),
        "images_two_models": 2 * len(samples),
    }


# ---------------------------------------------------------------------------
# Dataset generation and packaging.
# ---------------------------------------------------------------------------


def generate_dataset(
    config: Mapping[str, Any],
    resource_root: str | Path,
    *,
    model: str,
    output: str | Path,
    split: Literal["all", "train", "validation"] = "all",
    device: str = "cuda",
    cache_dir: str | None = None,
    local_files_only: bool = False,
    batch_size: int | None = None,
    limit: int | None = None,
) -> int:
    """Generate the missing images of ``output/datasets/<model>``; existing valid images are kept. Returns 0."""
    samples = list(build_samples(config, resource_root, model))
    if split != "all":
        samples = [sample for sample in samples if sample.split == split]
    if limit is not None:
        samples = samples[:limit]
    dataset_root = Path(output) / "datasets" / model
    missing = [sample for sample in samples if not valid_image(dataset_root / sample.relative_path)]
    adapter, inference, configured_batch_size = load_generator(
        config,
        model,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    resolved_batch_size = configured_batch_size if batch_size is None else batch_size
    if resolved_batch_size <= 0:
        raise ValueError("batch size must be positive")
    quality = int(cast(Mapping[str, Any], config["dataset"])["jpeg_quality"])
    generated = 0
    started = time.perf_counter()
    for batch in batches(missing, resolved_batch_size):
        result = adapter.generate_images(
            [sample.prompt for sample in batch],
            inference,
            generator=cast(Any, seeded_generators(adapter.device, [sample.seed for sample in batch])),
            output_type="pil",
        )
        images = cast(Sequence[Any], result.value)
        for sample, image in zip(batch, images, strict=True):
            save_jpeg(image, dataset_root / sample.relative_path, quality)
            generated += 1
        if generated % max(100, resolved_batch_size) == 0 or generated == len(missing):
            elapsed = time.perf_counter() - started
            print(
                json.dumps(
                    {
                        "model": model,
                        "generated": generated,
                        "remaining": len(missing) - generated,
                        "images_per_second": generated / elapsed,
                    }
                ),
                flush=True,
            )
    return 0


def prepare_dataset(
    config: Mapping[str, Any],
    resource_root: str | Path,
    *,
    model: str,
    output: str | Path,
    verify_images: bool = False,
) -> int:
    """Check every image and write ``samples.csv``, per-split ``metadata.csv``, ``summary.json`` and a card.

    Returns 0; raises ``FileNotFoundError`` for a missing or truncated image.
    """
    samples = build_samples(config, resource_root, model)
    dataset_root = Path(output) / "datasets" / model
    counts = {"train": 0, "validation": 0}
    for sample in samples:
        path = dataset_root / sample.relative_path
        if not valid_image(path):
            raise FileNotFoundError(path)
        if verify_images:
            with Image.open(path) as image:
                image.verify()
        counts[sample.split] += 1
    write_csv(dataset_root / "samples.csv", [asdict(sample) for sample in samples])
    for split in ("train", "validation"):
        split_rows = []
        for sample in samples:
            if sample.split != split:
                continue
            split_rows.append(
                {
                    "file_name": str(Path(sample.class_name) / f"{sample.object_name}_{sample.prompt_index:02d}.jpg"),
                    "label": sample.class_name,
                    "object": sample.object_name,
                    "prompt_index": sample.prompt_index,
                    "prompt": sample.prompt,
                    "seed": sample.seed,
                }
            )
        write_csv(dataset_root / "images" / split / "metadata.csv", split_rows)
    summary = {
        "model": model,
        "classes": len(UNLEARNCANVAS_CLASSIFIER_STYLES),
        "train_images": counts["train"],
        "validation_images": counts["validation"],
        "total_images": len(samples),
    }
    (dataset_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    model_config = cast(Mapping[str, Any], cast(Mapping[str, Any], config["models"])[model])
    model_label = "SANA-Sprint" if model == "sana" else "Nitro-1-PixArt"
    inference = "2 steps, guidance 4.5" if model == "sana" else "1 step, guidance 0, timestep 400"
    (dataset_root / "README.md").write_text(
        "\n".join(
            [
                "---",
                "license: apache-2.0",
                "task_categories:",
                "- image-classification",
                "language:",
                "- en",
                f"pretty_name: UnlearnCanvas generated by {model_label}",
                "configs:",
                "- config_name: default",
                "  data_files:",
                "  - split: train",
                "    path: train/**",
                "  - split: validation",
                "    path: validation/**",
                "---",
                "",
                f"# UnlearnCanvas generated by {model_label}",
                "",
                "A private, model-specific 51-way style-classification dataset:",
                "50 UnlearnCanvas styles plus `Seed_Images`.",
                "",
                f"- Generator: `{model_config['checkpoint']}`",
                f"- Inference: {inference}",
                "- Resolution: 1024x1024",
                "- Train/validation: 18,360 / 2,040 images",
                "- Metadata: prompt, seed, object, prompt index, and style label",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# Datasets for training and evaluation.
# ---------------------------------------------------------------------------


class GeneratedStyleDataset(Dataset[tuple[Tensor, int, str]]):
    """Images listed in ``samples.csv`` rows, read from the dataset root."""

    def __init__(self, dataset_root: str | Path, rows: Sequence[Mapping[str, str]], transform: Any) -> None:
        self.root = Path(dataset_root)
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        row = self.rows[index]
        path = self.root / row["relative_path"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["class_index"]), str(path)


class HubStyleDataset(Dataset[tuple[Tensor, int, str]]):
    """Rows of a Parquet (Hugging Face ``datasets``) export with ``image`` and ``label`` columns."""

    def __init__(self, dataset: Any, transform: Any, split: str) -> None:
        self.dataset = dataset
        self.transform = transform
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        row = self.dataset[index]
        image = cast(Image.Image, row["image"])
        tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["label"]), f"hf/{self.split}/{index}"


class IndexedStyleDataset(Dataset[tuple[Tensor, int, str]]):
    """Images of an index CSV (``path``, ``kind``, ``expected_style``); plain images are ``Seed_Images``."""

    def __init__(self, rows: Sequence[Mapping[str, str]], transform: Any) -> None:
        self.rows = list(rows)
        self.transform = transform
        self.class_index = {name: index for index, name in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        row = self.rows[index]
        path = Path(row["path"])
        class_name = "Seed_Images" if row["kind"] == "plain" else row["expected_style"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.class_index[class_name], str(path)


def _transform(classifier_config: Mapping[str, Any]) -> Any:
    from torchvision import transforms

    size = int(classifier_config["input_size"])
    mean = list(cast(Sequence[float], classifier_config["normalize_mean"]))
    std = list(cast(Sequence[float], classifier_config["normalize_std"]))
    return transforms.Compose(
        [
            transforms.Resize((size, size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_model(config: Mapping[str, Any], *, pretrained: bool, device: str) -> Any:
    try:
        import timm
    except ImportError as error:
        raise ImportError("the style classifier needs `timm`: pip install 'd-scope[suppression]'") from error

    classifier = cast(Mapping[str, Any], config["classifier"])
    model: Any = timm.create_model(str(classifier["architecture"]), pretrained=pretrained)
    model.reset_classifier(len(UNLEARNCANVAS_CLASSIFIER_STYLES))
    return model.to(device)


# ---------------------------------------------------------------------------
# Training and evaluation.
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_loader(model: Any, loader: DataLoader[Any], device: str, precision: str) -> dict[str, Any]:
    """Loss, top-1/top-5 and per-class accuracy of ``model`` on ``loader`` (every class must occur)."""
    model.train(False)
    loss_sum = 0.0
    correct_1 = 0
    correct_5 = 0
    total = 0
    targets: list[int] = []
    predictions: list[int] = []
    paths: list[str] = []
    per_class_correct = np.zeros(len(UNLEARNCANVAS_CLASSIFIER_STYLES), dtype=np.int64)
    per_class_total = np.zeros(len(UNLEARNCANVAS_CLASSIFIER_STYLES), dtype=np.int64)
    for images, labels, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=device.startswith("cuda") and precision == "bf16",
        ):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
        top5 = logits.topk(5, dim=1).indices
        predicted = top5[:, 0]
        batch_size = labels.shape[0]
        loss_sum += float(loss) * batch_size
        correct_1 += int((predicted == labels).sum())
        correct_5 += int((top5 == labels[:, None]).any(dim=1).sum())
        total += batch_size
        labels_cpu = labels.cpu().numpy()
        predicted_cpu = predicted.cpu().numpy()
        np.add.at(per_class_total, labels_cpu, 1)
        np.add.at(per_class_correct, labels_cpu, predicted_cpu == labels_cpu)
        targets.extend(labels_cpu.tolist())
        predictions.extend(predicted_cpu.tolist())
        paths.extend(str(path) for path in batch_paths)
    if (per_class_total == 0).any():
        raise ValueError("evaluation dataset must contain every style class")
    per_class = {
        name: float(per_class_correct[index] / per_class_total[index])
        for index, name in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES)
    }
    return {
        "loss": loss_sum / total,
        "top1_accuracy": correct_1 / total,
        "top5_accuracy": correct_5 / total,
        "per_class_accuracy": per_class,
        "targets": targets,
        "predictions": predictions,
        "paths": paths,
    }


def _checkpoint_payload(model: Any, config: Mapping[str, Any], epoch: int, accuracy: float) -> dict[str, Any]:
    classifier = cast(Mapping[str, Any], config["classifier"])
    return {
        "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "architecture": str(classifier["architecture"]),
        "classes": list(UNLEARNCANVAS_CLASSIFIER_STYLES),
        "epoch": epoch,
        "validation_accuracy": accuracy,
    }


class _DisabledRun:
    """Stand-in for a W&B run when the mode is ``disabled`` and ``wandb`` is not installed."""

    url: str | None = None

    def __init__(self) -> None:
        self.summary: dict[str, Any] = {}

    def log(self, _values: Mapping[str, Any], *, step: int | None = None) -> None:
        _ = step

    def finish(self) -> None:
        """No-op."""


def _init_run(
    wandb_config: Mapping[str, Any],
    *,
    mode: WandbMode,
    model: str,
    output_dir: Path,
    run_config: Mapping[str, Any],
) -> tuple[Any, Callable[..., Any] | None]:
    """Start the W&B run; returns the run and ``wandb.plot.confusion_matrix`` (None without ``wandb``)."""
    try:
        import wandb
    except ImportError as error:
        if mode == "disabled":
            return _DisabledRun(), None
        raise ImportError(
            f"W&B mode {mode!r} needs `wandb`: pip install 'd-scope[wandb]', or pass --wandb-mode disabled"
        ) from error
    run = wandb.init(
        project=str(wandb_config["project"]),
        group=str(wandb_config["group"]),
        job_type=str(wandb_config["job_type"]),
        name=f"{model}-vitl-style-classifier",
        mode=mode,
        dir=str(output_dir),
        config=dict(run_config),
    )
    return run, wandb.plot.confusion_matrix


def train_classifier(
    config: Mapping[str, Any],
    *,
    model: str,
    output: str | Path,
    device: str = "cuda",
    hf_dataset_dir: str | Path | None = None,
    wandb_mode: str | None = None,
    save_epochs: Sequence[int] = (),
) -> int:
    """Fine-tune the 51-way classifier of one generator into ``output/classifiers/<model>``. Returns 0.

    Reads ``output/datasets/<model>/samples.csv`` (written by
    :func:`prepare_dataset`), or the ``data/{train,validation}-*.parquet``
    shards under ``hf_dataset_dir``. Writes ``best.pt``, ``last.pt``, optional
    ``epoch-<N>.pt``, ``history.csv``, ``validation_per_class.csv``,
    ``validation_confusion.csv``, ``metrics.json`` and ``wandb_url.txt``.
    """
    classifier = cast(Mapping[str, Any], config["classifier"])
    wandb_config = cast(Mapping[str, Any], config["wandb"])
    seed = int(classifier["seed"])
    precision = str(classifier["precision"])
    if precision not in {"fp32", "bf16"}:
        raise ValueError(f"unsupported classifier precision: {precision}")
    _seed_everything(seed)
    torch.set_float32_matmul_precision("high")
    transform = _transform(classifier)
    if hf_dataset_dir:
        from datasets import load_dataset

        dataset_dir = Path(hf_dataset_dir)
        data_files = {
            split: [str(path) for path in sorted((dataset_dir / "data").glob(f"{split}-*.parquet"))]
            for split in ("train", "validation")
        }
        if not all(data_files.values()):
            raise FileNotFoundError(f"missing local HF Parquet shards under {dataset_dir}")
        splits = load_dataset("parquet", data_files=data_files)
        train_count = len(splits["train"])
        validation_count = len(splits["validation"])
        train_dataset: Dataset[tuple[Tensor, int, str]] = HubStyleDataset(splits["train"], transform, "train")
        validation_dataset: Dataset[tuple[Tensor, int, str]] = HubStyleDataset(
            splits["validation"], transform, "validation"
        )
    else:
        dataset_root = Path(output) / "datasets" / model
        rows = read_csv(dataset_root / "samples.csv")
        train_rows = [row for row in rows if row["split"] == "train"]
        validation_rows = [row for row in rows if row["split"] == "validation"]
        train_count = len(train_rows)
        validation_count = len(validation_rows)
        train_dataset = GeneratedStyleDataset(dataset_root, train_rows, transform)
        validation_dataset = GeneratedStyleDataset(dataset_root, validation_rows, transform)
    if train_count != TRAIN_IMAGES or validation_count != VALIDATION_IMAGES:
        raise ValueError(f"unexpected split sizes: train={train_count} validation={validation_count}")
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(classifier["batch_size"])
    num_workers = int(classifier["num_workers"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    network = _make_model(config, pretrained=bool(classifier["pretrained"]), device=device)
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=float(classifier["learning_rate"]),
        weight_decay=float(classifier["weight_decay"]),
    )
    if str(classifier["scheduler"]) != "cosine_annealing":
        raise ValueError(f"unsupported classifier scheduler: {classifier['scheduler']}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(classifier["epochs"]))
    output_dir = Path(output) / "classifiers" / model
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_accuracy = -1.0
    best_epoch = 0
    global_step = 0
    mode_value = str(wandb_mode or wandb_config["mode"])
    if mode_value not in {"online", "offline", "disabled", "shared"}:
        raise ValueError(f"invalid W&B mode: {mode_value}")
    run, confusion_matrix_plot = _init_run(
        wandb_config,
        mode=cast(WandbMode, mode_value),
        model=model,
        output_dir=output_dir,
        run_config={
            "model": model,
            "classes": len(UNLEARNCANVAS_CLASSIFIER_STYLES),
            "train_images": train_count,
            "validation_images": validation_count,
            **dict(classifier),
        },
    )
    try:
        for epoch in range(1, int(classifier["epochs"]) + 1):
            network.train()
            loss_sum = 0.0
            correct = 0
            seen = 0
            for batch_index, (images, labels, _paths) in enumerate(train_loader, start=1):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=device.startswith("cuda") and precision == "bf16",
                ):
                    logits = network(images)
                    loss = torch.nn.functional.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {batch_index}")
                torch.autograd.backward(loss)
                optimizer.step()
                batch_size_seen = labels.shape[0]
                loss_sum += float(loss.detach()) * batch_size_seen
                correct += int((logits.argmax(dim=1) == labels).sum())
                seen += batch_size_seen
                global_step += 1
                if batch_index % 20 == 0:
                    run.log(
                        {
                            "train/batch_loss": float(loss.detach()),
                            "train/learning_rate": optimizer.param_groups[0]["lr"],
                        },
                        step=global_step,
                    )
            validation = evaluate_loader(network, validation_loader, device, precision)
            epoch_row = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": loss_sum / seen,
                "train_accuracy": correct / seen,
                "validation_loss": validation["loss"],
                "validation_top1_accuracy": validation["top1_accuracy"],
                "validation_top5_accuracy": validation["top5_accuracy"],
            }
            history.append(epoch_row)
            write_csv(output_dir / "history.csv", history)
            log_values: dict[str, float] = {
                "epoch": float(epoch),
                "train/loss": float(epoch_row["train_loss"]),
                "train/accuracy": float(epoch_row["train_accuracy"]),
                "validation/loss": float(validation["loss"]),
                "validation/top1_accuracy": float(validation["top1_accuracy"]),
                "validation/top5_accuracy": float(validation["top5_accuracy"]),
            }
            log_values.update(
                {
                    f"validation/per_class/{name}": float(accuracy)
                    for name, accuracy in cast(Mapping[str, float], validation["per_class_accuracy"]).items()
                }
            )
            run.log(log_values, step=global_step)
            accuracy = float(validation["top1_accuracy"])
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_epoch = epoch
                torch.save(_checkpoint_payload(network, config, epoch, accuracy), output_dir / "best.pt")
            if epoch in save_epochs:
                torch.save(_checkpoint_payload(network, config, epoch, accuracy), output_dir / f"epoch-{epoch}.pt")
            print(json.dumps({"model": model, **epoch_row, "best_epoch": best_epoch}), flush=True)
            scheduler.step()

        final_epoch = evaluate_loader(network, validation_loader, device, precision)
        torch.save(
            _checkpoint_payload(network, config, int(classifier["epochs"]), float(final_epoch["top1_accuracy"])),
            output_dir / "last.pt",
        )
        best_payload = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
        network.load_state_dict(best_payload["model_state_dict"])
        best = evaluate_loader(network, validation_loader, device, precision)
        per_class_rows = [
            {"class_name": name, "accuracy": accuracy}
            for name, accuracy in cast(Mapping[str, float], best["per_class_accuracy"]).items()
        ]
        write_csv(output_dir / "validation_per_class.csv", per_class_rows)
        classes = len(UNLEARNCANVAS_CLASSIFIER_STYLES)
        confusion = np.zeros((classes, classes), dtype=np.int64)
        np.add.at(confusion, (best["targets"], best["predictions"]), 1)
        write_csv(
            output_dir / "validation_confusion.csv",
            [
                {
                    "true_class": name,
                    **{
                        predicted: int(confusion[index, j])
                        for j, predicted in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES)
                    },
                }
                for index, name in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES)
            ],
        )
        metrics = {
            "model": model,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "best_validation_loss": best["loss"],
            "best_validation_top1_accuracy": best["top1_accuracy"],
            "best_validation_top5_accuracy": best["top5_accuracy"],
            "final_epoch_validation_top1_accuracy": final_epoch["top1_accuracy"],
            "wandb_url": run.url,
        }
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        (output_dir / "wandb_url.txt").write_text(f"{run.url}\n", encoding="utf-8")
        if confusion_matrix_plot is not None:
            run.log(
                {
                    "validation/confusion_matrix": confusion_matrix_plot(
                        probs=None,
                        y_true=best["targets"],
                        preds=best["predictions"],
                        class_names=list(UNLEARNCANVAS_CLASSIFIER_STYLES),
                    )
                },
                step=global_step,
            )
        run.summary.update(metrics)
        print(json.dumps(metrics, sort_keys=True), flush=True)
    finally:
        run.finish()
    return 0


def evaluate_checkpoint(
    config: Mapping[str, Any],
    *,
    checkpoint: str | Path,
    input_index: str | Path,
    output: str | Path,
    model: str,
    device: str = "cuda",
) -> int:
    """Score the images of an index CSV with a classifier checkpoint; writes predictions, per-class and metrics.

    Returns 0; raises ``ValueError`` when the checkpoint's class order is not the 51-class order.
    """
    classifier = cast(Mapping[str, Any], config["classifier"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["classes"] != list(UNLEARNCANVAS_CLASSIFIER_STYLES):
        raise ValueError("checkpoint class order does not match the official 51-class order")
    rows = read_csv(input_index)
    dataset = IndexedStyleDataset(rows, _transform(classifier))
    loader = DataLoader(
        dataset,
        batch_size=int(classifier["batch_size"]),
        shuffle=False,
        num_workers=int(classifier["num_workers"]),
        pin_memory=True,
        persistent_workers=int(classifier["num_workers"]) > 0,
    )
    network = _make_model(config, pretrained=False, device=device)
    network.load_state_dict(payload["model_state_dict"])
    result = evaluate_loader(network, loader, device, str(classifier["precision"]))
    per_class = cast(Mapping[str, float], result["per_class_accuracy"])
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "predictions.csv",
        [
            {
                "path": path,
                "expected_class": UNLEARNCANVAS_CLASSIFIER_STYLES[target],
                "predicted_class": UNLEARNCANVAS_CLASSIFIER_STYLES[prediction],
                "correct": target == prediction,
            }
            for path, target, prediction in zip(result["paths"], result["targets"], result["predictions"], strict=True)
        ],
    )
    write_csv(
        output_dir / "per_class.csv",
        [{"class_name": name, "accuracy": accuracy} for name, accuracy in per_class.items()],
    )
    metrics = {
        "model": model,
        "checkpoint": str(checkpoint),
        "input_index": str(input_index),
        "images": len(rows),
        "loss": result["loss"],
        "top1_accuracy": result["top1_accuracy"],
        "top5_accuracy": result["top5_accuracy"],
        "macro_class_accuracy": float(np.mean(list(per_class.values()))),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))
    return 0
