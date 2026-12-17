# FSGS-Bench

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Datasheet and attribution](DATASHEET.md#distribution-and-maintenance)

The paper's fine-grained single-feature steering benchmark (Sec. 4.3, Fig. 4,
Tab. 1, App. D): 1,000 text-only cases, each a source prompt, the region to
edit, the target concept and the Oracle Prompt target prompt.

| File | Contents |
| --- | --- |
| `specs/<topic>.yaml` | Target specifications (5 topics x 20 targets x 5 scenes) |
| `benchmark.jsonl` | Compiled records (`dscope bench build`) |
| `splits.json` | Development and test target IDs |
| [`DATASHEET.md`](DATASHEET.md) | Datasheet |

The files ship in the `d-scope` wheel and are the defaults of every
`--benchmark` and `--specs` flag:

```python
from dscope.bench.data import load_benchmark

cases = load_benchmark()  # list[dscope.bench.schema.BenchmarkCase], file order
```

Code: `dscope.bench`. Paper-run configs:
[`configs/paper/steering_benchmark/`](../../configs/paper/steering_benchmark/).
