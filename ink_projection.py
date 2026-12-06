"""Project 3D ink scores near a traced sheet on an evenly spaced depth grid."""
import numpy as np
from scipy.ndimage import gaussian_filter


def coherent_projection(probability, support, *, context=12, width=5, ownership=True,
                        prior_radius=13, agreement_floor=0.15):
    """Estimate a smooth local writing depth, then score ink near that depth.

    Inputs are ZYX probability (0..1) and retained trilinear interpolation
    support (0..1), with the traced surface at the middle depth plane.
    The optional mesh support penalizes a competing turn when choosing the
    depth, but leaves an uncertainty allowance for geometry and model drift.
    """
    if probability.ndim != 3 or probability.shape != support.shape or probability.shape[0] % 2 != 1:
        raise ValueError("Expected equal ZYX stacks with an odd depth")
    if min(context, width, prior_radius) <= 0 or not 0 < agreement_floor <= 1:
        raise ValueError("Projection settings must be positive")
    valid = np.isfinite(probability)
    values = np.where(valid, probability, 0).astype(np.float32)
    center = np.arange(values.shape[0], dtype=np.float32)[:, None, None] - values.shape[0]//2
    core = np.exp(-0.5 * (center / 7.)**2)
    weight = np.maximum(np.nan_to_num(support, nan=0.), core) if ownership else 1.
    ink_mass = np.maximum(values - 0.22, 0.) * weight
    ink_mass = gaussian_filter(ink_mass, sigma=(1., context, context), mode="nearest")
    trace_prior = np.exp(-0.5 * (center / prior_radius)**2)
    # A small centred floor resolves low-evidence neighbourhoods without a hard threshold.
    depth = np.argmax((ink_mass + 0.004) * trace_prior, axis=0)
    depth = gaussian_filter(depth.astype(np.float32), sigma=context/2, mode="nearest")
    focus = np.arange(values.shape[0], dtype=np.float32)[:, None, None] - depth[None]
    taper = agreement_floor + (1-agreement_floor) * np.exp(-0.5 * (focus/width)**2)
    score = np.max(np.where(valid, values * taper, -np.inf), axis=0)
    return np.where(np.isfinite(score), score, np.nan), depth - values.shape[0]//2
