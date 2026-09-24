"""HSV colour utilities for probe/parameter colouring.

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring).
"""

import numpy as np
from .num import sum_of_scaled_gaussians


def hsv_to_rgb(hues, s=1.0, v=1.0):
    """Convert HSV to RGB (vectorized for performance)"""
    hues %= 360
    h = hues / 60.0
    c = v * s
    m = v - c
    x = c * (1 - np.abs(h % 2 - 1))
    z = 0
    sector = np.floor(h).astype(int) % 6
    choices = ([c, x, z, z, x, c], [x, c, c, x, z, z], [z, z, x, c, c, x])
    rgb = np.stack([np.choose(sector, ch) for ch in choices], axis=-1)
    rgb += m if isinstance(m, float) else m[:, None]
    rgb *= 255
    return np.clip(rgb, 0, 255).astype(np.uint8)


def colors_of_hue_range(n, exclude_range=[0, 0], s=1.0, v=1.0, weight=False, out_format="#rgb"):
    """
    Generate n vivid colors with with hue range exclusion
    :param n: Number of colors to generate
    :param exclude_range: [exclude_start, exclude_end]: Start and end of hue range to exclude (degrees).
    If `exclude_end < exclude_start` then excluded range wraps through 360, => we will just generate from exclude_end to exclude_start
    :param s: Saturation (0-1), default 1.0 for vivid colors
    :param v: Value (0-1), default 1.0 for vivid colors
    :param weight: if not Falsy, modulate perceptual density of output:
    - True: increase in green/yellow regions
    - callable: your weight function on hue
    :param out_format: "#rgb" / "list_hsv" / other for rgb_colors array
    """
    if n <= 0:
        return []

    total_range = 360
    exclude_start, exclude_end = [lim % total_range for lim in exclude_range]

    # hues avoiding exclusion zone
    n_generate = np.fmax(1000, n * 100) if weight else n
    b_wrap_out = exclude_start <= exclude_end
    if b_wrap_out:
        hues_lin = (
            np.linspace(exclude_end, exclude_start + total_range, n_generate, endpoint=False) % total_range
        )
    else:
        hues_lin = np.linspace(exclude_start, exclude_end, n_generate, endpoint=False)

    if weight:
        # Apply perceptual adjustment
        if weight is True:
            # Calculate perceptual weights with peaks at 60° and 120° (Yellow & Green)
            # (to denser sampling from  generated range in green/yellow regions):
            # using sum of 2 gaussian distribution exp(-0.5 * ((x - mu) / sigma)**2):
            def weight(h):  # peaks=[60, 120]
                return sum_of_scaled_gaussians(h, peaks=[50, 310], sigmas=[30, 20], scales=[1, 1, 1])

            # or (emphasizing 60°-120° range): Flattened peak around greens
            # weights = exp(-0.5 * ((hues_lin - 90) / 45) ** 4)

        weights = weight(hues_lin)
        # Select n hues
        cdf = np.cumsum(weights)
        sample_points = np.linspace(0, cdf[-1], n, endpoint=False)
        indices_selected = np.searchsorted(cdf, sample_points)
        hues = hues_lin[indices_selected]
    else:
        hues = hues_lin
    # Gradient in brightness for visual separation from 40% to 80%
    if callable(v):
        v = v(hues / total_range)

    # Convert to RGB using existing hsv_to_rgb
    rgb_colors = hsv_to_rgb(hues, v=v)
    if out_format == "#rgb":
        return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb_colors]
    elif out_format == "list_hsv":
        return [hues, 1, v]
    else:
        return rgb_colors
