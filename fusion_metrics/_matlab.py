# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Small helpers that reproduce MATLAB built-ins exactly (as used by the .m metrics)."""
import cv2
import numpy as np
from scipy.signal import convolve2d, correlate2d

EPS = np.finfo(np.float64).eps          # MATLAB eps
RGB2GRAY = (0.298936021293775, 0.587043074451121, 0.114020904255103)  # MATLAB rgb2gray


def mround(x):
    """MATLAB round: halves away from zero (numpy rounds halves to even)."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def to_uint8(x):
    """MATLAB uint8(x): round half away from zero, saturate to [0, 255]."""
    return np.clip(mround(x), 0, 255).astype(np.uint8)


def rgb2gray(rgb):
    """MATLAB rgb2gray for a uint8 RGB array (H, W, 3) in R, G, B order -> uint8."""
    rgb = rgb.astype(np.float64)
    y = RGB2GRAY[0] * rgb[..., 0] + RGB2GRAY[1] * rgb[..., 1] + RGB2GRAY[2] * rgb[..., 2]
    return to_uint8(y)


def read_gray(path):
    """MATLAB imread + rgb2gray, the input convention of the reference .m implementations.

    A single-channel file is returned unchanged; a 3-channel file (pseudo-colour PET/SPECT or a
    colour fused image) is converted with MATLAB rgb2gray. Returns uint8 (H, W).
    """
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        return im.astype(np.uint8)
    if im.shape[2] == 4:
        im = im[..., :3]
    return rgb2gray(im[..., ::-1])  # OpenCV is BGR


def read_gray_cv(path):
    """OpenCV convention common in Python fusion code: cv2 BGR2GRAY (0.299, 0.587, 0.114,
    rounded) scaled to [0,1], then x*255 truncated to uint8. Use it to match numbers produced by
    such code; use read_gray() to match the MATLAB reference implementations."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
    x = im.astype(np.float64) / 255.0
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def conv2_same(x, k):
    """MATLAB conv2(x, k, 'same'): the central part of the full convolution, starting at index
    floor(size(k)/2) in each dimension (scipy's mode='same' differs by one pixel for even kernels)."""
    k = np.asarray(k, dtype=np.float64)
    full = convolve2d(x, k, mode="full")
    r0, c0 = k.shape[0] // 2, k.shape[1] // 2
    return full[r0:r0 + x.shape[0], c0:c0 + x.shape[1]]


def filter2_valid(k, x):
    """MATLAB filter2(k, x, 'valid') (correlation)."""
    return correlate2d(x, k, mode="valid")


def fspecial_gaussian(n, sigma):
    """MATLAB fspecial('gaussian', n, sigma) for a square odd/even size n."""
    siz = (n - 1) / 2.0
    y, x = np.meshgrid(np.arange(-siz, siz + 1), np.arange(-siz, siz + 1), indexing="ij")
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < EPS * h.max()] = 0
    s = h.sum()
    return h / s if s != 0 else h


def imfilter_conv_replicate(x, k):
    """MATLAB imfilter(x, k, 'replicate', 'same', 'conv') for an odd-sized kernel:
    true convolution with border replication."""
    k = np.asarray(k, dtype=np.float64)
    r, c = k.shape[0] // 2, k.shape[1] // 2
    p = np.pad(np.asarray(x, dtype=np.float64), ((r, r), (c, c)), mode="edge")
    return correlate2d(p, k[::-1, ::-1], mode="valid")


def mtimes_elem(a, b):
    """MATLAB element-wise a.*b with MATLAB class rules: if either operand is uint8 the product
    is computed in double, then rounded (halves away from zero) and saturated to uint8."""
    a, b = np.asarray(a), np.asarray(b)
    prod = a.astype(np.float64) * b.astype(np.float64)
    if a.dtype == np.uint8 or b.dtype == np.uint8:
        return to_uint8(prod)
    return prod


def filter2_same(k, x):
    """MATLAB filter2(k, x, 'same') = conv2(x, rot90(k, 2), 'same') (correlation, zero padding)."""
    k = np.asarray(k, dtype=np.float64)
    return conv2_same(x, k[::-1, ::-1])


def imfilter_corr_symmetric(x, k):
    """MATLAB imfilter(x, k, 'symmetric', 'same', 'corr') for an odd-sized kernel
    ('symmetric' mirrors the border including the edge pixel, like numpy mode='symmetric')."""
    k = np.asarray(k, dtype=np.float64)
    r, c = k.shape[0] // 2, k.shape[1] // 2
    p = np.pad(np.asarray(x, dtype=np.float64), ((r, r), (c, c)), mode="symmetric")
    return correlate2d(p, k, mode="valid")


def blkproc(x, block, fun):
    """MATLAB blkproc(x, [b b], [0 0], fun): zero-pads x to a multiple of the block size, applies
    fun to every b x b block and returns the matrix of results."""
    b = block
    H, W = x.shape
    Hp, Wp = -(-H // b) * b, -(-W // b) * b
    p = np.zeros((Hp, Wp), dtype=np.result_type(x, np.float64))
    p[:H, :W] = x
    out = np.empty((Hp // b, Wp // b), dtype=np.result_type(x, np.float64))
    for i in range(Hp // b):
        for j in range(Wp // b):
            out[i, j] = fun(p[i * b:(i + 1) * b, j * b:(j + 1) * b])
    return out


def freqspace_meshgrid(rows, cols):
    """MATLAB [u, v] = freqspace([rows, cols], 'meshgrid')."""
    f1 = (np.arange(cols) - np.floor(cols / 2)) * (2.0 / cols)
    f2 = (np.arange(rows) - np.floor(rows / 2)) * (2.0 / rows)
    return np.meshgrid(f1, f2)


def im2double(x):
    """MATLAB im2double: uint8 -> x / 255, floating input unchanged."""
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return x.astype(np.float64) / 255.0
    return x.astype(np.float64)


def as_double(x):
    return np.asarray(x).astype(np.float64)


def imhist(x, n=256):
    """Counts of the integer levels 0..n-1 (MATLAB imhist / hist on integer data), as float64.

    The values go to np.bincount as np.intp, the platform's index type: on a 32-bit build
    (WebAssembly / Pyodide, 32-bit Windows) numpy refuses to cast int64 there ("Cannot cast array
    data from dtype('int64') to dtype('int32') according to the rule 'safe'")."""
    return np.bincount(np.asarray(x).ravel().astype(np.intp), minlength=n).astype(np.float64)


def joint_hist(x, y):
    """256 x 256 joint histogram h[x, y] of two integer images with levels 0..255, flattened."""
    x, y = np.asarray(x).ravel().astype(np.intp), np.asarray(y).ravel().astype(np.intp)
    return imhist(x * 256 + y, 256 * 256)
