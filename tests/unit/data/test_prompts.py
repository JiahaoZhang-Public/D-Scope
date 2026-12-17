from __future__ import annotations

import json

from dscope.data.prompts import load_prompt_jsonl, partition_prompts, split_prompts
from dscope.data.token_sampler import PromptBatchSampler


def test_load_prompt_jsonl_and_split(tmp_path) -> None:
    path = tmp_path / "prompts.jsonl"
    rows = [
        {"id": "0", "prompt": "a red car"},
        {"id": "1", "prompt": "a blue house"},
        {"id": "2", "prompt": "a small dog"},
        {"id": "3", "prompt": "a wide beach"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    dataset = load_prompt_jsonl(path)
    train_a, val_a = split_prompts(dataset, validation_fraction=0.25, seed=123)
    train_b, val_b = split_prompts(dataset, validation_fraction=0.25, seed=123)

    assert len(dataset) == 4
    assert len(train_a) == 3
    assert len(val_a) == 1
    assert [record.id for record in train_a] == [record.id for record in train_b]
    assert [record.id for record in val_a] == [record.id for record in val_b]


def test_prompt_batch_sampler_is_deterministic(tmp_path) -> None:
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(5)),
        encoding="utf-8",
    )
    dataset = load_prompt_jsonl(path)

    sampler_a = PromptBatchSampler(dataset, batch_size=2, seed=7, shuffle=True)
    sampler_b = PromptBatchSampler(dataset, batch_size=2, seed=7, shuffle=True)

    batches_a = [[record.id for record in batch] for batch in sampler_a]
    batches_b = [[record.id for record in batch] for batch in sampler_b]
    assert batches_a == batches_b
    assert len(batches_a) == 3


def test_partition_prompts_is_deterministic_disjoint_and_95_2p5_2p5(tmp_path) -> None:
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(200)),
        encoding="utf-8",
    )
    dataset = load_prompt_jsonl(path)

    train_a, validation_a, evaluation_a = partition_prompts(dataset, seed=0)
    train_b, validation_b, evaluation_b = partition_prompts(dataset, seed=0)

    assert (len(train_a), len(validation_a), len(evaluation_a)) == (190, 5, 5)
    assert [record.id for record in train_a] == [record.id for record in train_b]
    assert [record.id for record in validation_a] == [record.id for record in validation_b]
    assert [record.id for record in evaluation_a] == [record.id for record in evaluation_b]
    train_ids = {record.id for record in train_a}
    validation_ids = {record.id for record in validation_a}
    evaluation_ids = {record.id for record in evaluation_a}
    assert not train_ids & validation_ids
    assert not train_ids & evaluation_ids
    assert not validation_ids & evaluation_ids
    assert train_ids | validation_ids | evaluation_ids == {str(index) for index in range(200)}
