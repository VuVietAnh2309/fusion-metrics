# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Batched PyTorch versions of the eight metrics of the ``ivif`` preset, for validation loops.

    import torch
    from fusion_metrics.torch import evaluate

    scores = evaluate(A, B, F)            # A, B, F: (N, H, W) or (N, 1, H, W), grey levels 0..255
    scores["Q_ABF"]                       # tensor of shape (N,): one value per image triple

Each function computes, for every image of the batch, the same quantity as the NumPy function of
the same name (``fusion_metrics.Q_ABF`` ...), from the same MATLAB reference file, and runs on any
device (CPU, CUDA, MPS). In float64 (the default) the results agree with the NumPy port to
round-off (relative difference below 1e-10, checked in tests/test_torch.py); float32 is faster on a
GPU and agrees to about 1e-5. MPS has no float64: pass ``dtype=torch.float32`` there.

These are evaluation metrics, not losses: histograms (Q_En, Q_MI) and branch rules (Q_ABF) are not
differentiable, so everything runs under ``torch.no_grad()``.

PyTorch is optional: ``pip install fusion-metrics torch``. The rest of the package does not need it.
"""
import math

import numpy as np
import torch
import torch.nn.functional as tF

from ._matlab import EPS, fspecial_gaussian

__all__ = ["Q_En", "Q_CI", "SF", "Q_MI", "Q_SCD", "VIF_Sheikh", "Q_ABF", "MS_SSIM", "IVIF", "evaluate"]

IVIF = ["Q_En", "Q_CI", "SF", "Q_MI", "Q_SCD", "VIF_Sheikh", "Q_ABF", "MS_SSIM"]


# ---------------------------------------------------------------- input handling
def _batch(x, dtype=None):
    """(N, H, W) or (N, 1, H, W) or (H, W) -> (N, H, W) in a floating dtype (float64 by default)."""
    x = torch.as_tensor(x)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    elif x.dim() == 4:
        if x.shape[1] != 1:
            raise ValueError(f"expected grey images (N, 1, H, W), got {tuple(x.shape)}; convert RGB to grey first")
        x = x[:, 0]
    elif x.dim() != 3:
        raise ValueError(f"expected (N, H, W) or (N, 1, H, W), got {tuple(x.shape)}")
    if dtype is None:
        dtype = x.dtype if x.is_floating_point() and x.dtype == torch.float64 else torch.float64
        if x.device.type == "mps":
            dtype = torch.float32
    return x.to(dtype)


def _is_uint8(x):
    return torch.as_tensor(x).dtype == torch.uint8


def _unit_range(F, name):
    """Per image: values in [0, 1] are kept, values in [0, 255] are divided by 255 (as _unit_range)."""
    lo = F.amin(dim=(1, 2)); hi = F.amax(dim=(1, 2))
    if bool((lo < 0).any()) or bool((hi > 255).any()):
        raise ValueError(f"{name}: input image must have values in either [0,1] or [0,255].")
    scale = torch.where(hi <= 1, torch.ones_like(hi), torch.full_like(hi, 1 / 255))
    return F * scale[:, None, None]


def _sum(x):
    return x.sum(dim=(-2, -1))


def _corr_valid(x, k):
    """MATLAB filter2(k, x, 'valid') for a batch (N, H, W): correlation without padding. An image
    smaller than the kernel gives an empty result, as in MATLAB (scipy's correlate2d would instead
    swap the two arguments; see tests/test_torch.py::test_vif_small_images_follow_matlab)."""
    kh, kw = k.shape
    if x.shape[-2] < kh or x.shape[-1] < kw:
        return x.new_zeros((x.shape[0], max(x.shape[-2] - kh + 1, 0), max(x.shape[-1] - kw + 1, 0)))
    sep = _separable(k)
    if sep is not None:      # a Gaussian window: two 1-D passes (same values to round-off, far less memory)
        u, v = (torch.as_tensor(t, dtype=x.dtype, device=x.device) for t in sep)
        y = tF.conv2d(x[:, None], u.reshape(1, 1, -1, 1))
        return tF.conv2d(y, v.reshape(1, 1, 1, -1))[:, 0]
    w = torch.as_tensor(k, dtype=x.dtype, device=x.device)[None, None]
    return tF.conv2d(x[:, None], w)[:, 0]


def _separable(k):
    """(u, v) with outer(u, v) == k to round-off, or None. Cached per kernel size."""
    key = (k.shape, float(k.sum()), float(k[0, 0]))
    if key not in _SEP:
        u = k.sum(axis=1)
        v = k.sum(axis=0) / k.sum()
        _SEP[key] = (u, v) if np.allclose(np.outer(u, v), k, rtol=1e-12, atol=1e-15) else None
    return _SEP[key]


_SEP = {}


def _conv_same(x, k):
    """MATLAB conv2(x, k, 'same') for an odd kernel: true convolution with zero padding."""
    k = torch.as_tensor(k, dtype=x.dtype, device=x.device)
    w = torch.flip(k, dims=(0, 1))[None, None]
    return tF.conv2d(x[:, None], w, padding=(k.shape[0] // 2, k.shape[1] // 2))[:, 0]


def _entropy(counts):
    """Shannon entropy in bits of each row of a (N, bins) count matrix (zero bins skipped)."""
    p = counts / counts.sum(dim=1, keepdim=True)
    return -(torch.where(p > 0, p * torch.log2(torch.where(p > 0, p, torch.ones_like(p))), torch.zeros_like(p))).sum(dim=1)


def _hist(idx, bins):
    """Per-image histogram of integer levels 0..bins-1: (N, H, W) long -> (N, bins) float64."""
    n = idx.shape[0]
    flat = (idx.reshape(n, -1) + bins * torch.arange(n, device=idx.device)[:, None]).reshape(-1)
    counts = torch.bincount(flat, minlength=n * bins).reshape(n, bins)
    return counts.to(torch.float32 if idx.device.type == "mps" else torch.float64)   # MPS has no float64


# ---------------------------------------------------------------- statistics of F
@torch.no_grad()
def Q_En(F, dtype=None):
    """Shannon entropy in bits (Q_En.m: im2uint8 + 256-bin histogram)."""
    I = _unit_range(_batch(F, dtype), "Q_En")
    u = torch.clamp(torch.floor(I * 255 + 0.5), 0, 255).long()
    return _entropy(_hist(u, 256)).to(I.dtype)


@torch.no_grad()
def Q_CI(F, dtype=None):
    """Contrast index: population standard deviation on the [0, 1] scale (Q_CI.m, the 'SD' column)."""
    I = _unit_range(_batch(F, dtype), "Q_CI")
    return I.reshape(I.shape[0], -1).std(dim=1, unbiased=False)


@torch.no_grad()
def SF(F, dtype=None):
    """Four-directional spatial frequency of F (the SFf term of Q_SF.m)."""
    im = _batch(F, dtype)
    hw = im.shape[1] * im.shape[2]
    RF2 = _sum((im[:, :, :-1] - im[:, :, 1:]) ** 2) / hw
    CF2 = _sum((im[:, :-1, :] - im[:, 1:, :]) ** 2) / hw
    Wd = math.sqrt(2) / 2
    MDF2 = Wd * _sum((im[:, 1:, 1:] - im[:, :-1, :-1]) ** 2) / hw
    SDF2 = Wd * _sum((im[:, 1:, :-1] - im[:, :-1, 1:]) ** 2) / hw
    return torch.sqrt(RF2 + CF2 + MDF2 + SDF2)


# ---------------------------------------------------------------- similarity to the sources
def _cc_eps(X, Y):
    Xc = X - X.mean(dim=(1, 2), keepdim=True); Yc = Y - Y.mean(dim=(1, 2), keepdim=True)
    den = torch.sqrt(_sum(Xc * Xc) * _sum(Yc * Yc))
    return torch.where(den < EPS, torch.zeros_like(den), _sum(Xc * Yc) / torch.where(den < EPS, torch.ones_like(den), den))


@torch.no_grad()
def Q_SCD(A, B, F, dtype=None):
    """Sum of the correlations of differences (Q_SCD.m): corr(F-B, A) + corr(F-A, B)."""
    A, B, F = _batch(A, dtype), _batch(B, dtype), _batch(F, dtype)
    return _cc_eps(F - B, A) + _cc_eps(F - A, B)


def _levels(X, uint8_input):
    """Histogram index of Q_MI.m (see fusion_metrics.basic._levels)."""
    if uint8_input:
        return torch.clamp(X.long() + 1, max=255) - 1
    if bool((X != torch.floor(X)).any()) or bool((X < 0).any()) or bool((X > 255).any()):
        raise ValueError("Q_MI: grey levels must be integers in [0, 255]")
    return X.long()


@torch.no_grad()
def Q_MI(A, B, F, uint8_input=None, dtype=None):
    """MI(A,F) + MI(B,F) in bits (Q_MI.m, 256 grey levels).

    uint8_input as in fusion_metrics.Q_MI: None follows the dtype of each tensor (torch.uint8 input
    reproduces MATLAB's saturating ``grey_matrix + 1``)."""
    idx = {}
    for k, X in (("A", A), ("B", B), ("F", F)):
        u8 = _is_uint8(X) if uint8_input is None else uint8_input
        idx[k] = _levels(_batch(X, dtype), u8)
    H = {k: _entropy(_hist(v, 256)) for k, v in idx.items()}

    def Hj(X, Y):
        return _entropy(_hist(X * 256 + Y, 256 * 256))
    out = (H["A"] + H["F"] - Hj(idx["F"], idx["A"])) + (H["B"] + H["F"] - Hj(idx["F"], idx["B"]))
    return out.to(_batch(F, dtype).dtype)


@torch.no_grad()
def VIF_Sheikh(A, B, F, dtype=None):
    """Pixel-domain VIF of Sheikh & Bovik (VIF_Sheikh.m): vifp_mscale(A,F) + vifp_mscale(B,F)."""
    F = _batch(F, dtype)
    return _vifp(_batch(A, F.dtype), F) + _vifp(_batch(B, F.dtype), F)


def _vifp(ref, dist):
    sigma_nsq = 2.0
    num = torch.zeros(ref.shape[0], dtype=ref.dtype, device=ref.device)
    den = torch.zeros_like(num)
    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        win = fspecial_gaussian(N, N / 5)
        if scale > 1:
            ref = _corr_valid(ref, win)[:, ::2, ::2]
            dist = _corr_valid(dist, win)[:, ::2, ::2]
        mu1, mu2 = _corr_valid(ref, win), _corr_valid(dist, win)
        s1 = torch.clamp(_corr_valid(ref * ref, win) - mu1 * mu1, min=0)
        s2 = torch.clamp(_corr_valid(dist * dist, win) - mu2 * mu2, min=0)
        s12 = _corr_valid(ref * dist, win) - mu1 * mu2
        g = s12 / (s1 + 1e-10)
        sv = s2 - g * s12
        m = s1 < 1e-10
        g = torch.where(m, 0.0, g); sv = torch.where(m, s2, sv); s1 = torch.where(m, 0.0, s1)
        m = s2 < 1e-10
        g = torch.where(m, 0.0, g); sv = torch.where(m, 0.0, sv)
        m = g < 0
        sv = torch.where(m, s2, sv); g = torch.where(m, 0.0, g)
        sv = torch.where(sv <= 1e-10, 1e-10, sv)
        num = num + _sum(torch.log10(1 + g * g * s1 / (sv + sigma_nsq)))
        den = den + _sum(torch.log10(1 + s1 / sigma_nsq))
    return num / den


# ---------------------------------------------------------------- edges: Q_ABF.m
_H1 = [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]
_H3 = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]


def _sobel_ga(p):
    Sx, Sy = _conv_same(p, _H3), _conv_same(p, _H1)
    g = torch.sqrt(Sx * Sx + Sy * Sy)
    nz = Sx != 0
    a = torch.where(nz, torch.atan(Sy / torch.where(nz, Sx, torch.ones_like(Sx))), torch.full_like(Sx, math.pi / 2))
    return g, a


@torch.no_grad()
def Q_ABF(A, B, F, dtype=None):
    """Gradient-based fusion quality Q^{AB/F} (Q_ABF.m)."""
    Tg, kg, Dg = 0.9994, -15, 0.5
    Ta, ka, Da = 0.9879, -22, 0.8
    F = _batch(F, dtype)
    gA, aA = _sobel_ga(_batch(A, F.dtype))
    gB, aB = _sobel_ga(_batch(B, F.dtype))
    gF, aF = _sobel_ga(F)

    def q(gS, aS):
        one = torch.ones_like(gS)
        G = torch.where(gS > gF, gF / torch.where(gS > gF, gS, one),
                        torch.where(gS == gF, gF, gS / torch.where(gS < gF, gF, one)))
        Ag = 1 - torch.abs(aS - aF) / (math.pi / 2)
        return (Tg / (1 + torch.exp(kg * (G - Dg)))) * (Ta / (1 + torch.exp(ka * (Ag - Da))))
    deno = _sum(gA + gB)
    val = _sum(q(gA, aA) * gA + q(gB, aB) * gB) / torch.where(deno == 0, torch.ones_like(deno), deno)
    return torch.where(deno == 0, torch.zeros_like(val), val)


# ---------------------------------------------------------------- structure: MS_SSIM.m
def _ssim_mean(img1, img2):
    if img1.shape[-1] < 11 or img1.shape[-2] < 11:
        raise ValueError("SSIM-based metrics need images of at least 11x11")
    window = fspecial_gaussian(11, 1.5)
    window = window / window.sum()
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1, mu2 = _corr_valid(img1, window), _corr_valid(img2, window)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = _corr_valid(img1 * img1, window) - mu1_sq
    s2 = _corr_valid(img2 * img2, window) - mu2_sq
    s12 = _corr_valid(img1 * img2, window) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return ssim_map.mean(dim=(1, 2))


@torch.no_grad()
def MS_SSIM(A, B, F, dtype=None):
    """(ssim_index(A,F) + ssim_index(B,F)) / 2 (MS_SSIM.m; single-scale SSIM despite the name)."""
    F = _batch(F, dtype)
    return (_ssim_mean(_batch(A, F.dtype), F) + _ssim_mean(_batch(B, F.dtype), F)) / 2


# ---------------------------------------------------------------- all at once
_NEEDS_SOURCES = {"Q_En": False, "Q_CI": False, "SF": False, "Q_MI": True, "Q_SCD": True,
                  "VIF_Sheikh": True, "Q_ABF": True, "MS_SSIM": True}


@torch.no_grad()
def evaluate(A, B, F, names=None, dtype=None):
    """The requested metrics for a batch (default: the eight of the ``ivif`` preset).

    Returns {name: tensor of shape (N,)} on F's device. Q_MI keeps the dtype rule of
    fusion_metrics.Q_MI, so pass the original uint8 tensors when the images are 8-bit."""
    names = IVIF if names in (None, "ivif") else list(names)
    unknown = [n for n in names if n not in _NEEDS_SOURCES]
    if unknown:
        raise KeyError(f"not available in fusion_metrics.torch: {unknown}; available: {IVIF}")
    fn = globals()
    return {n: (fn[n](A, B, F, dtype=dtype) if _NEEDS_SOURCES[n] else fn[n](F, dtype=dtype)) for n in names}
