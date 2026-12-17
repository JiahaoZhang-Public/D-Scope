"""Minimal end-to-end SAE training example.

Trains a tiny TopK SAE on the built-in synthetic activation stream. Runs on CPU
in a few seconds with no model download or dataset, so it is a good smoke check
that the install works end to end.

Usage:
    python examples/minimal_train.py
"""

from __future__ import annotations

from pathlib import Path

from dscope.config import load_config
from dscope.train.single import run_training


def main() -> None:
    """Run the minimal synthetic training job and print the final metrics."""
    config_path = Path(__file__).parent / "configs" / "minimal_train.yaml"
    config = load_config(config_path)
    metrics = run_training(config, output_dir="runs/minimal_train_example")
    print("steps completed:", metrics.get("step"))
    print("train MSE:      ", metrics.get("train_mse"))
    print("validation MSE: ", metrics.get("validation_mse"))
    print("checkpoint:     ", metrics.get("checkpoint_path"))


if __name__ == "__main__":
    main()
