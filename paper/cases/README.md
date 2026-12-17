# Edit cookbook

Each recipe runs at the settings shown. Use the [installation instructions](../../README.md#quickstart)
and sign in with `hf auth login`. Each YAML fixes the feature IDs and the authors’ chosen
strengths. The masks are included. Small numerical differences can change individual pixels.

## One object, two attributes

![Source images, retrieved patches and edits for a striped dress, a plaid shirt and a rusty car](one-region.jpg)

| Recipe | Run from the project root |
| --- | --- |
| [Red striped dress](../../examples/edits/red-striped-dress.yaml) | `python -m scripts.edit examples/edits/red-striped-dress.yaml` |
| [Red plaid shirt](../../examples/edits/red-plaid-shirt.yaml) | `python -m scripts.edit examples/edits/red-plaid-shirt.yaml` |
| [Yellow rusty car](../../examples/edits/yellow-rusty-car.yaml) | `python -m scripts.edit examples/edits/yellow-rusty-car.yaml` |

## Two objects, two masks

![Source images, retrieved patches and edits for hair and dress, car and door, sofa and rug](two-regions.jpg)

| Recipe | Run from the project root |
| --- | --- |
| [Red dress and yellow hair](../../examples/edits/red-dress-yellow-hair.yaml) | `python -m scripts.edit examples/edits/red-dress-yellow-hair.yaml` |
| [Yellow car and blue door](../../examples/edits/yellow-car-blue-door.yaml) | `python -m scripts.edit examples/edits/yellow-car-blue-door.yaml` |
| [Green sofa and striped rug](../../examples/edits/green-sofa-striped-rug.yaml) | `python -m scripts.edit examples/edits/green-sofa-striped-rug.yaml` |

<details>
<summary>How a natural-language request becomes two edits</summary>

![Parsing the park request into a dress edit and a hair edit](intent.jpg)

The illustrated edits used hand-written commands. In a separate [parser experiment](../../scripts/README.md#multi-edit-and-intent-parsing),
Qwen3.5-0.8B with one worked example matched both commands for the dress and hair
and the sofa and rug. See [all six responses](intent.csv).

</details>

## What changed outside the door?

| Source | Oracle Prompt | Oracle Dense | D-Scope |
| --- | --- | --- | --- |
| ![Original house](door-source.png) | ![Regenerated house](door-oracle_prompt.png) | ![Dense edit](door-oracle_dense.png) | ![Single-feature edit](door-dscope.png) |
| LPIPS-out ↓ | 0.4557 | 0.0496 | 0.0624 |

[Retrieve and score the edit](../../examples/README.md#blue-front-door) from text, or
use the [fixed recipe](../../examples/edits/blue-front-door.yaml) below to generate the source and
D-Scope columns. The two reference methods use the target prompt.

```bash
python -m scripts.edit examples/edits/blue-front-door.yaml
```

## More comparisons

- [Three generators editing a wooden table](steering.jpg)
- [Training-free editors](training-free.jpg) and [scores for six prompts](training-free.csv)
- [Outside-region change maps](locality.jpg) and [scores for ten prompts](locality.csv)
- [Alignment versus preservation](tradeoffs.png)
- [Style suppression](style-overview.jpg) and [seven successes and five incomplete edits](style/README.md)

These examples illustrate individual edits. Use the [experiment guide](../../scripts/README.md) for comparisons over all seeds.
