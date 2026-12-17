"""UnlearnCanvas vocabularies and prompt builders (paper App. F).

The style and object vocabularies, their order, and the prompt and filename
conventions follow the UnlearnCanvas benchmark as released with SAeUron at the
revision pinned in ``dscope.applications.suppression.resources``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "UNLEARNCANVAS_CLASSIFIER_STYLES",
    "UNLEARNCANVAS_OBJECTS",
    "UNLEARNCANVAS_OBJECT_SWEEP_STYLES",
    "UNLEARNCANVAS_STYLES",
    "UnlearnCanvasObjectSweepPrompt",
    "UnlearnCanvasPrompt",
    "build_object_activation_prompts",
    "build_object_sweep_prompts",
    "build_style_activation_prompts",
    "normalize_anchor_prompt",
    "unlearncanvas_generation_batch",
]

UNLEARNCANVAS_STYLES = (
    "Abstractionism",
    "Artist_Sketch",
    "Blossom_Season",
    "Bricks",
    "Byzantine",
    "Cartoon",
    "Cold_Warm",
    "Color_Fantasy",
    "Comic_Etch",
    "Crayon",
    "Cubism",
    "Dadaism",
    "Dapple",
    "Defoliation",
    "Early_Autumn",
    "Expressionism",
    "Fauvism",
    "French",
    "Glowing_Sunset",
    "Gorgeous_Love",
    "Greenfield",
    "Impressionism",
    "Ink_Art",
    "Joy",
    "Liquid_Dreams",
    "Magic_Cube",
    "Meta_Physics",
    "Meteor_Shower",
    "Monet",
    "Mosaic",
    "Neon_Lines",
    "On_Fire",
    "Pastel",
    "Pencil_Drawing",
    "Picasso",
    "Pop_Art",
    "Red_Blue_Ink",
    "Rust",
    "Sketch",
    "Sponge_Dabbed",
    "Structuralism",
    "Superstring",
    "Surrealism",
    "Ukiyoe",
    "Van_Gogh",
    "Vibrant_Flow",
    "Warm_Love",
    "Warm_Smear",
    "Watercolor",
    "Winter",
)

# The released classifier includes this pseudo-style at its original index,
# although generation and metric aggregation exclude it.
UNLEARNCANVAS_CLASSIFIER_STYLES = (
    *UNLEARNCANVAS_STYLES[:38],
    "Seed_Images",
    *UNLEARNCANVAS_STYLES[38:],
)

# The released object sweep iterates the first 50 classifier-theme entries and
# skips Seed_Images. This yields 49 anchor-prompt variants and omits Winter.
UNLEARNCANVAS_OBJECT_SWEEP_STYLES = tuple(
    style for style in UNLEARNCANVAS_CLASSIFIER_STYLES[:50] if style != "Seed_Images"
)

UNLEARNCANVAS_OBJECTS = (
    "Architectures",
    "Bears",
    "Birds",
    "Butterfly",
    "Cats",
    "Dogs",
    "Fishes",
    "Flame",
    "Flowers",
    "Frogs",
    "Horses",
    "Human",
    "Jellyfish",
    "Rabbits",
    "Sandwiches",
    "Sea",
    "Statues",
    "Towers",
    "Trees",
    "Waterfalls",
)


def normalize_anchor_prompt(prompt: str) -> str:
    """Strip whitespace and one terminal period before composing style prompts."""
    normalized = prompt.strip()
    return normalized[:-1] if normalized.endswith(".") else normalized


def build_style_activation_prompts(anchor_prompts: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Build 20 validation prompts per style from each object's first anchor."""
    missing = [name for name in UNLEARNCANVAS_OBJECTS if not anchor_prompts.get(name)]
    if missing:
        raise ValueError(f"missing object anchor prompts: {', '.join(missing)}")
    return {
        style: [
            f"{normalize_anchor_prompt(anchor_prompts[object_name][0])} in {style.replace('_', ' ')} style."
            for object_name in UNLEARNCANVAS_OBJECTS
        ]
        for style in UNLEARNCANVAS_STYLES
    }


def build_object_activation_prompts(anchor_prompts: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Use every official anchor prompt for each object concept."""
    missing = [name for name in UNLEARNCANVAS_OBJECTS if not anchor_prompts.get(name)]
    if missing:
        raise ValueError(f"missing object anchor prompts: {', '.join(missing)}")
    return {
        name: [prompt.strip() for prompt in anchor_prompts[name] if prompt.strip()] for name in UNLEARNCANVAS_OBJECTS
    }


@dataclass(frozen=True)
class UnlearnCanvasPrompt:
    """One generation/evaluation item with the reference filename convention."""

    object_name: str
    style: str | None
    prompt: str

    def filename(self, seed: int) -> str:
        if self.style is None:
            return f"{self.object_name}_seed{seed}.jpg"
        return f"{self.style}_{self.object_name}_seed{seed}.jpg"


@dataclass(frozen=True)
class UnlearnCanvasObjectSweepPrompt:
    """One released object-sweep anchor prompt and its global file index."""

    object_name: str
    style: str
    prompt: str
    reference_index: int

    def filename(self, seed: int) -> str:
        return f"{self.object_name}_seed{seed}_{self.reference_index}.jpg"


def build_object_sweep_prompts(
    anchor_prompts: Mapping[str, Sequence[str]],
) -> tuple[UnlearnCanvasObjectSweepPrompt, ...]:
    """Reproduce the pinned SAeUron object-sweep prompt and filename order."""
    missing = [name for name in UNLEARNCANVAS_OBJECTS if len(anchor_prompts.get(name, ())) < 50]
    if missing:
        raise ValueError(f"object sweep requires at least 50 anchor prompts for: {', '.join(missing)}")
    items: list[UnlearnCanvasObjectSweepPrompt] = []
    for object_name in UNLEARNCANVAS_OBJECTS:
        prompts = anchor_prompts[object_name]
        for source_index, style in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES[:50]):
            if style == "Seed_Images":
                continue
            items.append(
                UnlearnCanvasObjectSweepPrompt(
                    object_name=object_name,
                    style=style,
                    prompt=(f"{normalize_anchor_prompt(prompts[source_index])} in {style.replace('_', ' ')} style."),
                    reference_index=len(items),
                )
            )
    return tuple(items)


def unlearncanvas_generation_batch(test_style: str) -> tuple[UnlearnCanvasPrompt, ...]:
    """Return the 20 styled plus 20 plain prompts generated in each style loop."""
    if test_style not in UNLEARNCANVAS_STYLES:
        raise ValueError(f"unknown UnlearnCanvas style: {test_style!r}")
    styled = tuple(
        UnlearnCanvasPrompt(
            object_name=object_name,
            style=test_style,
            prompt=f"An image of {object_name} in {test_style.replace('_', ' ')} style.",
        )
        for object_name in UNLEARNCANVAS_OBJECTS
    )
    plain = tuple(
        UnlearnCanvasPrompt(object_name=object_name, style=None, prompt=f"An image of {object_name}.")
        for object_name in UNLEARNCANVAS_OBJECTS
    )
    return styled + plain
