# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Target-contrast metrics. Their MATLAB references are in ../matlab_added/.

WLC(A, B, F, ir="A") = WLC.m  (Wang, Xie & Li, arXiv:2512.15211) — EXPERIMENTAL
"""
import numpy as np
from scipy.ndimage import binary_dilation

from ._checks import check_images
from ._matlab import as_double


def _prctile(x, p):
    """MATLAB / Octave prctile(x(:), p): piecewise linear through the points ((k - 0.5) / n, x_(k))."""
    x = np.sort(np.ravel(x))
    n = x.size
    pos = p / 100.0 * n + 0.5            # 1-based rank
    if pos <= 1:
        return float(x[0])
    if pos >= n:
        return float(x[-1])
    k = int(np.floor(pos))
    return float(x[k - 1] + (pos - k) * (x[k] - x[k - 1]))


def WLC(A, B, F, ir="A", eps=1e-6):
    """Weber-inspired local contrast around the hottest infrared targets (WLC.m). EXPERIMENTAL.

    Wang, Xie & Li, "WLC: Weber-Inspired Local Contrast Metric for Low-Altitude Image Fusion",
    arXiv:2512.15211, Eqs. 13-16. The target mask is the infrared source at or above its 98th
    percentile; the background is the ring a 5x5 dilation adds around it; the score is
    (mean F on targets - mean F on ring) / (mean F on ring + eps), with F on the 0..255 scale.

    The paper publishes no code, so the open choices are ours (see matlab_added/WLC.m): `ir`
    names the infrared source ("A" by default), MATLAB's prctile, a square 5x5 element,
    eps = 1e-6. Returns NaN when there is no background ring (a constant infrared image).
    Higher is better. The value is not bounded; it can be negative when targets come out darker
    than their surroundings."""
    if ir not in ("A", "B"):
        raise ValueError('ir must be "A" or "B"')
    check_images("WLC", **{ir: A if ir == "A" else B, "F": F})    # only the infrared source and F are used
    I = as_double(A if ir == "A" else B)
    F = as_double(F)
    obj = I >= _prctile(I, 98)
    bg = binary_dilation(obj, structure=np.ones((5, 5), bool)) & ~obj
    if not bg.any():
        return float("nan")
    mu_obj, mu_bg = F[obj].mean(), F[bg].mean()
    return float((mu_obj - mu_bg) / (mu_bg + eps))
