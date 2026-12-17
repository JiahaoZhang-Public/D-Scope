# GPU tests

Tests marked `gpu` run real models and skip without a CUDA device (fixture
`cuda_device`). Extra needs:

- `test_real_model_smoke.py`: `DSCOPE_REAL_MODEL_SMOKE=1`; SANA-Sprint and
  Nitro-1-PixArt in the local Hugging Face cache (`local_files_only`).
- `test_sam3_masker.py`: `DSCOPE_SAM3_SMOKE=1`; the `sam3` extra; access to the
  gated `facebook/sam3` (cache or token).
- `test_training_efficiency.py`: bfloat16 support.
