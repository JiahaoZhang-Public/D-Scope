# SAE configs

Default configurations for the SAE families in `dscope.sae`.

| File | Contents |
| --- | --- |
| `topk_default.yaml` | TopK defaults: expansion factor 16, K = 64, AuxK coefficient 1/32 |
| `activation_input_methods.yaml` | Reference presets pairing an input normalization (`none`, `mean_center`, `layernorm_sqrt_d`) with or without AuxK |
| `topk_lr_sweep.yaml` | Reference learning-rate grid and selection metric for TopK runs |

The reference files are not read by any command; copy their values into a
training config.
