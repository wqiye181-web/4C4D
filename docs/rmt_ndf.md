# R-MT-NDF implementation notes

## Variant switches

| Variant | Configuration |
| --- | --- |
| V0 | `opacity_decay: False` |
| V1 | `motion_aware: True`, `use_rkd: False`, `use_uandf: False` |
| V2 | `motion_aware: True`, `use_rkd: True`, `use_uandf: False` |
| V3 | `motion_aware: True`, `use_rkd: False`, `use_uandf: True` |
| V4 | `motion_aware: True`, `use_rkd: True`, `use_uandf: True` |

V1 retains the existing `MotionAwareCoefficient.net` parameter layout and
produces bitwise-identical NDF outputs to the preserved MT-NDF implementation
when loaded with the same state dictionary.

## RKD

For each visible Gaussian, a voxel-local candidate set is rebuilt from the
current positions. No cross-step neighbor-index table is retained, so
densification and pruning cannot leave stale indices. Candidate distances are
computed in fixed-size query chunks; no full `N x N` distance matrix is formed.

The weighted rigid fit uses

```text
H_i = sum_j w_ij [r_ij]_x^T [r_ij]_x + lambda I
b_i = sum_j w_ij (r_ij x v_ij)
omega_i = solve(H_i, b_i)
u_i = v_bar_i + omega_i x (mu_i - mu_bar_i)
```

and the non-rigid residual is the square-root of the weighted squared ratio:

```text
D_i = sqrt(sum_j w_ij ||e_ij||^2 / (sum_j w_ij ||v_ij - v_bar_i||^2 + eps))
```

Neighbor positions, neighbor velocities, weights, and the rigid solve are
detached. The query's own current position and velocity remain differentiable,
so `D_i` and `||u_i||` propagate finite gradients to the query's temporal and
rotational covariance parameters without expanding the graph through all K
neighbors.

## UA-NDF

Confidence is computed from visibility support, historical velocity stability,
and a historical photometric residual EMA:

```text
s_vis  = visibility_floor + (1 - visibility_floor) * EMA(visible camera ratio)
s_stab = exp(-gamma_s * relu(std(v) / max(mean(v), floor) - deadzone))
s_photo = exp(-gamma_p * EMA(|I_render - I_gt|))
c = (s_vis * s_stab * s_photo)^(1/3)
```

The photometric residual used in the forward pass is always from the previous
updates. The current rendered residual only updates the EMA after the forward
pass and backward pass, so confidence does not depend on the output currently
being optimized and no additional render is required.

The shared MT-NDF trunk feeds a base head and a motion head. At initialization
the motion head's extra motion columns are zero and its remaining weights are
copied from the base head, making both paths reproduce MT-NDF. During UA warm-up
the effective confidence starts at zero, explicitly training the base path;
later steps interpolate with the motion path.

## State and checkpoint compatibility

Velocity EMA, squared velocity EMA, photometric EMA, visibility support, and an
initialization mask are maintained per Gaussian. They are copied on
split/clone, sliced on prune, and serialized only for UA-enabled checkpoints.
Legacy 21-element MT-NDF checkpoints remain loadable unchanged; UA checkpoints
append a 22nd per-Gaussian state dictionary.

## Deliberate deviations from the plan

- The plan's persistent 10-step KNN index cache is replaced by a cache-free
  voxel-local graph. This removes the stale-global-index failure mode rather
  than trying to patch it after split/prune.
- The shared trunk retains the current MT-NDF motion input so that V1 remains
  bitwise compatible. The base/motion distinction is implemented through two
  heads and confidence gating, not by removing motion from the trunk.
- Visibility support is computed analytically from training cameras sharing
  the current timestamp; it does not run extra rasterization.
