"""Feature steering (paper Sec. 3.3): decoder directions, relative-L2 strength and R(t) calibration.

Also steering hooks, SAM 3 region masks and latent scaling. The only
steering-strength definition is the relative-L2 rule rho * R(t).

- ``direction``: SAE decoder directions mapped into raw residual space.
- ``strength``: relative-L2 deltas ``||delta h_i|| = rho * R(t)`` and their hooks.
- ``calibration``: measuring, storing and loading the per-step ``R(t)``.
- ``hooks``: fixed-direction and token-delta hooks, hook invocation counting.
- ``masks``: token grids, pixel -> token masks, SAM 3 text-prompt masks.
- ``latent``: reconstruction-preserving latent ablation and gated latent scaling.
- ``generation``: one steered batch at ``rho * R(t)``, shared by ``dscope steer`` and the benchmark.
- ``run``: the runs behind ``dscope steer`` (paper mode ``rho * R(t)``; legacy fixed ``alpha``).

May import ``retrieval`` and every layer below it, plus ``dscope.hub``. Must
not import ``bench``, ``applications`` or ``cli``.
"""

from __future__ import annotations

from dscope.steering.calibration import (
    RESIDUAL_RMS_RECORD_SCHEMA,
    CalibrationBatch,
    GenerationEnvironment,
    ResidualRmsAccumulator,
    calibrate_residual_rms,
    check_calibration_population,
    conditional_rows,
    load_residual_rms,
    relative_l2_rows,
    seeded_generators,
    validate_relative_l2_schedule,
)
from dscope.steering.direction import decoder_direction_in_raw_space
from dscope.steering.hooks import (
    HookInvocationCounter,
    apply_decoder_direction_to_tensor,
    apply_token_delta_to_channel_first_tensor,
    apply_token_delta_to_tensor,
    capture_channel_first_input,
    channel_first_to_token_last,
    edit_hook_output_with_token_delta,
    register_channel_first_input_token_delta_hook,
    register_hook_invocation_counter,
    register_token_delta_hook,
    register_transport_direction_hook,
    steer_hook_output_with_mask,
    token_last_to_channel_first,
)
from dscope.steering.latent import (
    apply_gated_latent_scaling_to_tensor,
    apply_latent_ablation_to_tensor,
    pixel_mask_to_token_mask,
    register_gated_latent_scaling_hook,
    register_latent_ablation_hook,
)
from dscope.steering.masks import Sam3Masker, mask_image_to_token_mask, resolve_token_grid
from dscope.steering.strength import (
    RelativeL2ScaleReport,
    build_batched_relative_l2_decoder_delta,
    build_batched_relative_l2_raw_direction_delta,
    register_relative_l2_decoder_direction_hook,
    register_relative_l2_raw_direction_hook,
    residual_token_l2_rms,
)

__all__ = [
    "RESIDUAL_RMS_RECORD_SCHEMA",
    "CalibrationBatch",
    "GenerationEnvironment",
    "HookInvocationCounter",
    "RelativeL2ScaleReport",
    "ResidualRmsAccumulator",
    "Sam3Masker",
    "apply_decoder_direction_to_tensor",
    "apply_gated_latent_scaling_to_tensor",
    "apply_latent_ablation_to_tensor",
    "apply_token_delta_to_channel_first_tensor",
    "apply_token_delta_to_tensor",
    "build_batched_relative_l2_decoder_delta",
    "build_batched_relative_l2_raw_direction_delta",
    "calibrate_residual_rms",
    "capture_channel_first_input",
    "channel_first_to_token_last",
    "check_calibration_population",
    "conditional_rows",
    "decoder_direction_in_raw_space",
    "edit_hook_output_with_token_delta",
    "load_residual_rms",
    "mask_image_to_token_mask",
    "pixel_mask_to_token_mask",
    "register_channel_first_input_token_delta_hook",
    "register_gated_latent_scaling_hook",
    "register_hook_invocation_counter",
    "register_latent_ablation_hook",
    "register_relative_l2_decoder_direction_hook",
    "register_relative_l2_raw_direction_hook",
    "register_token_delta_hook",
    "register_transport_direction_hook",
    "relative_l2_rows",
    "residual_token_l2_rms",
    "resolve_token_grid",
    "seeded_generators",
    "steer_hook_output_with_mask",
    "token_last_to_channel_first",
    "validate_relative_l2_schedule",
]
