# Data configs

`laion_coco_prompts.yaml` describes a prompt corpus for generating training
activations: `laion/relaion-coco` at a pinned revision, materialized as a JSONL
file of `{"id", "prompt"}` rows at `prompt_path` (the default output of
`dscope data prepare-prompts`), and split in two with `validation_fraction`
and `seed` by `dscope.data.split_prompts`, the split `dscope train run` uses
when a config sets no `data.evaluation_fraction`.

It is not the configuration of the paper's corpus. The paper's 150 SAEs, the
dictionary evaluation and the visual-index cache use the released
500,000-prompt file of `jiahaozhang2003/D-Scope-TrainingPrompts-ReLAION-COCO`
(`data/laion_coco_prompts_500k.jsonl`) with the three-way 475,000 / 12,500 /
12,500 partition of `dscope.data.partition_prompts` (validation and
evaluation fractions 0.025, seed 0). Its record, including the file's SHA-256
and how it was materialized, is `prompt_dataset` in
[`../paper/dictionaries/protocol.yaml`](../paper/dictionaries/protocol.yaml).
