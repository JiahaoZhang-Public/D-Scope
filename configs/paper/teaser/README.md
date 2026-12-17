# Teaser (Fig. 1)

`run.yaml` holds the generation settings of the qualitative Fig. 1
generations: layer 14 of SANA-Sprint (2 steps, embedded guidance 4.5) and
Nitro-1-PixArt (1 step), seed 42, one retrieved SAE feature per case at
relative-L2 strength rho = 0.1 on every inference step, with the paired
source/target references and the Oracle Dense baseline at the same strength.

Its environments name the one-step `model_environments` of
[`../steering_benchmark/protocol.yaml`](../steering_benchmark/protocol.yaml),
which is therefore the `--protocol` of the run. Per family (`sana`, `nitro`):

```bash
P=configs/paper/steering_benchmark/protocol.yaml
R=configs/paper/teaser/run.yaml
dscope bench generate --protocol $P --run-config $R --family sana --method references --run refs
dscope bench masks --run refs --seeds 42 --seg-revision 3c879f39826c281e95690f02c7821c4de09afae7 \
    --prompt-aliases configs/paper/steering_benchmark/segmentation_aliases.yaml
dscope bench calibrate --protocol $P --run-config $R --family sana --output rms/sana.json
dscope bench generate --protocol $P --run-config $R --family sana --method sae_single_feature \
    --units configs/paper/steering_benchmark/units.yaml --unit <unit_id> --sae <best.pt> \
    --feature-index <manifest.json> --residual-rms rms/sana.json --references-run refs --run run
```

The run's environment IDs are `run1_sana` and `run1_nitro`; they are recorded
in its residual-RMS calibration records. The protocol registers one retrieval
strategy, so the teaser's conditions are named `sae__<unit>__rho0p1`. The run
retrieved from the catalogs tagged `run1-catalog-v1` (`retrieval.catalogs`);
when an index of that tag differs from the benchmark's pin in `units.yaml`,
give its digest with `--feature-index-sha256`.
