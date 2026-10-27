"""Hue-range color generation with perceptual (OKLCH) darkening."""

import itertools
import logging

import numpy as np

log = logging.getLogger(__name__)

# Ottosson's OKLab (https://bottosson.github.io/posts/oklab/): linear sRGB →(M1) LMS →∛→(M2) Lab
_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_M1_INV, _M2_INV = np.linalg.inv(_M1), np.linalg.inv(_M2)


def _srgb_to_linear(c):
    """sRGB EOTF⁻¹: gamma-encoded [0, 1] → linear light (IEC 61966-2-1)."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    """sRGB OETF: linear light → gamma-encoded; |c| guards against NaN from out-of-gamut negatives."""
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.abs(c) ** (1 / 2.4) - 0.055)


def _linear_to_oklab(lin):
    return np.cbrt(lin @ _M1.T) @ _M2.T


def _oklab_to_linear(lab):
    return (lab @ _M2_INV.T) ** 3 @ _M1_INV.T  # `**` binds tighter than `@`


def _in_gamut(lin, *, eps=1e-6):
    return ((lin >= -eps) & (lin <= 1 + eps)).all(axis=-1)


def _scale_chroma(lab, t):
    """(L, a, b) → (L, t·a, t·b): hue and lightness untouched."""
    return lab * np.stack([np.ones_like(t), t, t], axis=-1)


def darken_oklch(rgb, *, darken=1.0, l_max=0.7, n_iter=16):
    """
    Pull OKLab lightness toward `l_max` at constant hue — perceptual alternative to scaling HSV `v`
    (`#ffff00`: V=1 but L≈0.97; `#0000ff`: V=1 but L≈0.45).

    L′ = L − darken·max(L − l_max, 0); then per-color chroma is shrunk by bisection (hue kept) until
    the color fits sRGB. Approximates `coloraide`: `convert("oklch")` → cap `l` → `fit("oklch-chroma")`.

    :param rgb: (…, 3) uint8/float RGB in 0..255
    :param darken: intensity ∈ [0, 1]; 0 = no-op, 1 = hard cap at `l_max`; colors with L ≤ `l_max` never change
    :param l_max: OKLab L ceiling (≈0.65–0.75 for lines on white; WCAG 3:1 ⇔ L ≲ 0.68, text ≲ 0.55)
    :param n_iter: bisection steps; chroma precision 2⁻ⁿ
    :return: (…, 3) uint8
    """
    lab = _linear_to_oklab(_srgb_to_linear(np.asarray(rgb) / 255))
    l_old = lab[..., 0].copy()
    lab[..., 0] -= darken * np.fmax(l_old - l_max, 0)  # cap only: already-dark colors untouched

    # largest chroma scale t ∈ [0, 1] that fits sRGB (t=0 is achromatic ⇒ always fits)
    def fits(t):
        return _in_gamut(_oklab_to_linear(_scale_chroma(lab, t)))

    t_lo, t_hi = np.zeros_like(l_old), np.ones_like(l_old)
    for _ in range(n_iter):  # bisection is inherently sequential
        t_mid = (t_lo + t_hi) / 2
        ok = fits(t_mid)
        t_lo, t_hi = np.where(ok, t_mid, t_lo), np.where(ok, t_hi, t_mid)
    t = np.where(fits(np.ones_like(l_old)), 1.0, t_lo)  # bisection never reaches t=1 exactly

    log.debug(
        "OKLCH darken=%.2f l_max=%.2f: L min/mean/max %.3f/%.3f/%.3f → %.3f/%.3f/%.3f, mean chroma kept %.2f",
        *(darken, l_max, l_old.min(), l_old.mean(), l_old.max()),
        *(lab[..., 0].min(), lab[..., 0].mean(), lab[..., 0].max(), t.mean()),
    )
    lin = _oklab_to_linear(_scale_chroma(lab, t))
    return np.rint(np.clip(_linear_to_srgb(lin), 0, 1) * 255).astype(np.uint8)


def sum_of_scaled_gaussians(x, peaks=(60, 120), sigmas=(30, 30), scales=(1, 1, 1)):
    """
    Σᵢ scaleᵢ·exp(−½((x−μᵢ)/σᵢ)²) normalized to Σy = 1 — weights over `x`.

    :param x: sample points
    :param peaks: μᵢ, bell centers
    :param sigmas: σᵢ, bell stds (plateau width ≈ 2σ)
    :param scales: amplitude per (μ, σ) pair; entries beyond `peaks` are constant base shifts
    :return: weights shaped like `x`

    Hue example of colors that are easier to distinguish in input data with period 360:
    peaks=(60, 120), σ=30, equal scales results in y ≈ 0 over more than half the range!
    """
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x) + sum(
        scale if mu is None else scale * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        for mu, sigma, scale in itertools.zip_longest(peaks, sigmas, scales)
    )
    return y / y.sum()


def hsv_to_rgb(hues, s=1.0, v=1.0):
    """
    HSV → RGB, vectorized.

    :param hues: (n,) degrees, any real (wrapped mod 360)
    :param s: saturation ∈ [0, 1], scalar or (n,)
    :param v: value ∈ [0, 1], scalar or (n,)
    :return: (n, 3) uint8
    """
    h = (np.asarray(hues, dtype=float) % 360) / 60  # sector coordinate ∈ [0, 6)
    c = v * s  # chroma
    m = v - c  # additive floor
    x = c * (1 - np.abs(h % 2 - 1))  # 2nd-largest component
    z = np.zeros_like(h)

    # per-sector (R, G, B) pick
    sector = h.astype(int) % 6
    choices = ([c, x, z, z, x, c], [x, c, c, x, z, z], [z, z, x, c, c, x])
    rgb = np.stack([np.choose(sector, ch) for ch in choices], axis=-1) + np.expand_dims(m, -1)
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def _hue_weight_default(h):
    """Denser sampling around 50° (yellow-orange) and 310° (magenta): 2 gaussians, σ = 30° / 20°."""
    return sum_of_scaled_gaussians(h, peaks=(50, 310), sigmas=(30, 20), scales=(1, 1, 1))


def colors_of_hue_range(
    n, exclude_range=(0, 0), s=1.0, v=1.0, weight=False, out_format="#rgb", *, darken=0.0, l_max=0.7
):
    """
    Generate `n` vivid colors over the hue circle minus an excluded arc.

    :param n: number of colors
    :param exclude_range: (start, end) degrees of excluded arc; end < start ⇒ arc wraps through 360°
        (colors then come from `end` up to `start`)
    :param s: saturation ∈ [0, 1]
    :param v: value ∈ [0, 1] or callable: hue/360 ∈ [0, 1) → v array (e.g. brightness gradient)
    :param weight: perceptual density of hues: falsy = uniform; True = `_hue_weight_default`;
        callable = custom hue(°) → weights
    :param out_format: "#rgb" hex strings | "list_hsv" [hues, s, v] | else (n, 3) uint8
    :param darken: OKLab lightness cap intensity ∈ [0, 1] (see `darken_oklch`); 0 = legacy output;
        not representable in HSV ⇒ incompatible with "list_hsv"
    :param l_max: OKLab L ceiling applied when `darken` > 0
    """
    if n <= 0:
        return []
    assert out_format != "list_hsv" or not darken, (
        "`darken` acts in OKLab-RGB; HSV output would silently ignore it"
    )

    # kept arc [lo, hi): non-wrapping exclusion (start ≤ end) ⇒ go end → start+360; wrapping ⇒ end → start
    start, end = (lim % 360 for lim in exclude_range)
    lo, hi = end, start + 360 * (start <= end)
    n_dense = max(1000, n * 100) if weight else n
    hues = np.linspace(lo, hi, n_dense, endpoint=False) % 360

    if weight:
        # inverse-CDF sampling: n equiprobable quantiles of the weight density
        weights = (_hue_weight_default if weight is True else weight)(hues)
        cdf = weights.cumsum()
        hues = hues[np.searchsorted(cdf, np.linspace(0, cdf[-1], n, endpoint=False))]

    if callable(v):
        v = v(hues / 360)

    rgb = hsv_to_rgb(hues, s=s, v=v)
    if darken:
        rgb = darken_oklch(rgb, darken=darken, l_max=l_max)

    match out_format:
        case "#rgb":
            return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]
        case "list_hsv":
            return [hues, s, v]
        case _:
            return rgb
