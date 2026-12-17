"""Download a paper SAE, optionally with the corresponding layer-14 visual index."""

import argparse
import csv
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

CONFIG = Path(__file__).resolve().parents[1] / "configs/paper/steering_benchmark/units.yaml"


def paper_units() -> list[str]:
    with (CONFIG.parents[3] / "paper/data/dictionary_metrics.csv").open() as handle:
        return [row["unit_id"] for row in csv.DictReader(handle)]


def download(unit: str, root: Path, *, index: bool = False) -> None:
    config = yaml.safe_load(CONFIG.read_text())
    family = next((row["family"] for row in config["units"] if row["unit_id"] == unit), None)
    if index and family is None:
        raise ValueError("Visual indexes are available only for the 30 layer-14 paper units.")
    if family is None:
        if unit not in paper_units():
            raise ValueError(f"Unknown paper SAE {unit!r}. Run with --list to see all unit IDs.")
        family = "sana" if unit.startswith("sana_sprint_") else "nitro"
    repo = config["families"][family]
    print(
        hf_hub_download(
            repo["checkpoint_repository"],
            f"units/{unit}/best.pt",
            revision=repo["checkpoint_revision"],
            local_dir=root / "sae",
        )
    )
    if index:
        for name in ("manifest.json", "index.safetensors"):
            print(
                hf_hub_download(
                    repo["feature_catalog_repository"],
                    f"units/{unit}/{name}",
                    repo_type="dataset",
                    revision=repo["feature_catalog_revision"],
                    local_dir=root / "indexes",
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("units", nargs="*")
    parser.add_argument("--list", action="store_true", help="Print the 150 unit IDs and exit.")
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.list:
        print(*paper_units(), sep="\n")
        parser.exit()
    if not args.units:
        parser.error("Specify one or more SAE unit IDs, or use --list.")
    for unit in args.units:
        download(unit, args.out, index=args.index)
