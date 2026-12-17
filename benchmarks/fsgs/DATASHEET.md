# Datasheet: FSGS-Bench (Fine-Grained Sparse Generation Steering)

**License** · [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

Following the structure of *Datasheets for Datasets* (Gebru et al.).

## Motivation

FSGS-Bench measures whether an internal intervention in a text-to-image
diffusion transformer can introduce or override one localized attribute of an
object while leaving the rest of the generation unchanged. It was built for
the D-Scope paper (Sec. 4.3, App. D) to compare single SAE-feature steering
with prompt and dense-activation references under a shared prompt, noise and
sampler.

## Composition

- 1,000 text-only cases (`benchmark.jsonl`): 5 topics (color, material,
  texture/pattern, local appearance, local state/geometry) x 20 target
  concepts x 10 contexts.
- Each target has five scenes; every scene yields a matched pair of cases:
  *under-specified* (the source prompt leaves the attribute unstated) and
  *explicit-conflict* (the source prompt states a competing attribute). The
  set is balanced: 500 cases of each difficulty, 200 per topic.
- Fields per case: `case_id`, `topic`, `target_id`, `difficulty`, `split`,
  `source_prompt`, `region_concept` (what to segment), `steering_instruction`,
  `target_concept` (the text query), `source_conflict_concept`
  (explicit-conflict only), `target_prompt` (the Oracle Prompt reference), and
  the frozen yes/no questions `vqa_target_question` / `vqa_source_question`
  of the full protocol (not used by the paper's metrics).
- The records contain no images, no personal data and no real people; scenes
  are generic descriptions such as "a woman wearing a dress walking on a busy
  city street".
- `specs/<topic>.yaml` are the authored target specifications the records are
  compiled from; `splits.json` lists the target IDs of each split.

## Splits

The first four authored targets of every topic are development targets
(20 targets, 200 cases); the remaining 80 targets (800 cases) are test. The
split was fixed before any image was generated. The paper's reported run uses
all 1,000 cases with per-case best-of-sweep strength selection, which is a
descriptive upper envelope rather than a development/test protocol; the
development cases are the population of the residual-RMS calibration.

## Collection and construction

Targets, scenes and questions were written as YAML specifications and
compiled deterministically with `dscope bench build` (default: these specs),
which validates every invariant (topic and difficulty balance, matched pairs,
question presence) and writes the records and split file.
`dscope bench validate-data` re-checks a compiled file. The SHA-256 digests of
`benchmark.jsonl` (`c3aa495b…`) and `splits.json` (`b8186b18…`) are pinned in
`configs/paper/steering_benchmark/` and tested. Region masks, generations and
scores are produced per model and seed by the benchmark commands and are not
part of the dataset.

## Intended use

- Comparing internal steering methods (SAE features, dense directions) on
  localized attribute edits of generated images, with the target prompt as a
  reference.
- Not intended for editing real photographs, for evaluating image-editing
  systems against each other, or as a measure of general image quality or
  safety.

## Known limitations

- English prompts with everyday objects and scenes; attributes are limited to
  the five topics.
- Target and source concepts are specified in text, so results depend on the
  segmentation model (SAM 3) and the image-text encoder (SigLIP 2) used by the
  metrics.
- The `state` topic changes object shape.

## Distribution and maintenance

- Distributed with this repository (packaged with `d-scope` and read by
  `dscope.bench.data`) and as the Hugging Face dataset
  `jiahaozhang2003/D-Scope-FSGS-Bench`.
- The case records, split definitions and source specifications are licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute FSGS-Bench to the
  D-Scope authors, link to the license and indicate any changes.
- Suggested attribution · [FSGS-Bench](https://huggingface.co/datasets/jiahaozhang2003/D-Scope-FSGS-Bench)
  by Xinyue Xu, Jiahao Zhang, Lijie Hu, Peter Hase and Hao Wang, CC BY 4.0.
- Changes to records or constants are benchmark version changes and must
  update the pinned digests.
