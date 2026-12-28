# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""fusion_metrics: objective quality metrics for image fusion, faithfully ported from MATLAB.

Every function keeps the name and argument order of its reference .m file (../matlab/*.m):
Q_X(A, B, F) with A, B the two source images and F the fused image (grayscale, uint8 or double
in [0, 255]). No-reference metrics take only F.

Read images with `read_gray` (= MATLAB imread + rgb2gray) to get exactly the numbers the
MATLAB reference implementations produce.
"""
from ._checks import check_images as _check_images
from ._matlab import read_gray, read_gray_cv, rgb2gray
from .basic import Q_MLI, Q_AG, Q_En, Q_CI, Q_EI, SF, Q_SF, Q_PSNR, Q_CC, Q_SCD, Q_MI
from .info import Q_ABF, Q_NABF, Q_VIFF, Q_M, Q_NCIE, Q_NMI, Q_CE, Q_TE, Q_TE_Nava
from .structural import MS_SSIM, Q_UIQI, Q_S, Q_Sw, Q_Se, Q_Y, Q_C, Q_H
from .perceptual import Q_CV, Q_CB
from .phase import Q_P
from .fsim import Q_FSIM
from .fmi import Q_FMI, edge_sobel
from .variants import AG_VIFB, VIF_Sheikh
from .contrast import WLC

import warnings as _warnings

import numpy as _np

__version__ = "1.6.1"
__author__ = "Vu Viet Anh (Vũ Việt Anh)"
__email__ = "vietanhresearcher@gmail.com"

# name -> (function, needs source images)
METRICS = {
    "Q_MLI": (Q_MLI, False), "Q_AG": (Q_AG, False), "Q_En": (Q_En, False), "SF": (SF, False),
    "Q_SF": (Q_SF, True), "Q_PSNR": (Q_PSNR, True), "Q_CC": (Q_CC, True), "Q_SCD": (Q_SCD, True),
    "Q_MI": (Q_MI, True), "Q_ABF": (Q_ABF, True), "Q_VIFF": (Q_VIFF, True), "Q_M": (Q_M, True),
    "Q_NCIE": (Q_NCIE, True), "Q_TE_Nava": (Q_TE_Nava, True), "Q_FSIM": (Q_FSIM, True),
    "Q_FMI": (Q_FMI, True),
    "Q_CI": (Q_CI, False), "Q_EI": (Q_EI, False), "Q_CE": (Q_CE, True), "Q_NMI": (Q_NMI, True),
    "MS_SSIM": (MS_SSIM, True), "Q_UIQI": (Q_UIQI, True),
    "Q_TE": (Q_TE, True), "Q_NABF": (Q_NABF, True), "Q_P": (Q_P, True),
    "Q_S": (Q_S, True), "Q_Sw": (Q_Sw, True), "Q_Se": (Q_Se, True), "Q_C": (Q_C, True),
    "Q_Y": (Q_Y, True), "Q_H": (Q_H, True), "Q_CV": (Q_CV, True), "Q_CB": (Q_CB, True),
    # widely used alternative definitions; MATLAB references in ../matlab_added/
    "AG_VIFB": (AG_VIFB, False), "VIF_Sheikh": (VIF_Sheikh, True),
    "WLC": (WLC, True),
}

# The images each metric reads, where that is not (A, B, F) / (F) from METRICS: evaluate() calls WLC
# with its default ir="A", so only the infrared source A and F.
_USES = {"WLC": "AF"}

# Ready-made metric groups (Liu et al., TPAMI 2012 taxonomy, plus image statistics).
PRESETS = {
    "image": ["Q_MLI", "Q_En", "Q_CI", "SF", "AG_VIFB", "Q_EI"],       # statistics of F alone
    "information": ["Q_MI", "Q_NMI", "Q_NCIE", "Q_TE", "Q_TE_Nava", "Q_FMI", "Q_CE"],   # information theory
    "feature": ["Q_ABF", "Q_NABF", "Q_M", "Q_SF", "Q_P", "Q_FSIM"],    # edges / features
    "structural": ["MS_SSIM", "Q_UIQI", "Q_S", "Q_Sw", "Q_Se", "Q_C", "Q_Y"],   # structural similarity
    "perception": ["Q_CV", "Q_CB"],                                    # human-perception inspired
    # Liu et al., TPAMI 2012 (the twelve metrics of its comparison)
    "liu2012": ["Q_NMI", "Q_TE", "Q_NCIE", "Q_ABF", "Q_M", "Q_SF", "Q_P", "Q_S", "Q_C", "Q_Y", "Q_CV", "Q_CB"],
    "similarity": ["Q_PSNR", "Q_CC", "Q_SCD", "VIF_Sheikh", "Q_VIFF"],  # similarity to sources
    # the table most infrared-visible fusion papers report (CDDFuse, DDFM, ...):
    # EN, SD, SF, MI, SCD, VIF, Qabf, SSIM
    "ivif": ["Q_En", "Q_CI", "SF", "Q_MI", "Q_SCD", "VIF_Sheikh", "Q_ABF", "MS_SSIM"],
}
PRESETS["all"] = list(METRICS)

# Metrics whose reference .m was written for fusion-metrics because the paper publishes no code:
# the open choices are documented in the .m file, and the definition may change in a minor release.
EXPERIMENTAL = {"WLC"}

# Which value is better when ranking fusion methods by one metric:
#   "higher" / "lower", "zero" (closest to 0 is best; the sign shows over- or under-sharpening),
#   None (descriptive only: Q_MLI is a mean intensity, there is no better or worse).
# Most metrics are "higher"; mixing up the four "lower" ones is a common error in result tables.
DIRECTION = {n: "higher" for n in METRICS}
DIRECTION.update({"Q_CE": "lower", "Q_NABF": "lower", "Q_H": "lower", "Q_CV": "lower",
                  "Q_SF": "zero", "Q_MLI": None})


def rank(scores, name):
    """Order methods best-first by one metric.

    scores: {method: value} for the metric `name`. NaN values go last. Raises ValueError for a
    metric with no direction (Q_MLI). Ties keep the input order.

    >>> rank({"avg": 0.41, "gff": 0.66, "pca": 0.52}, "Q_ABF")
    ['gff', 'pca', 'avg']
    """
    d = DIRECTION[name]
    if d is None:
        raise ValueError(f"{name} is descriptive only and has no better/worse direction")
    key = {"higher": lambda v: -v, "lower": lambda v: v, "zero": abs}[d]
    nan = [m for m, v in scores.items() if _np.isnan(v)]
    return sorted((m for m in scores if m not in nan), key=lambda m: key(scores[m])) + nan


class ScaleMismatchWarning(UserWarning):
    """The images do not look like they are in the [0, 255] range the metrics expect."""


class ConstantImageWarning(UserWarning):
    """An image has a single grey level, so correlation-type metrics are undefined (NaN)."""


def check_range(*images):
    """Warn (ScaleMismatchWarning) when images look normalised to [0, 1].

    The reference metrics expect grey levels in [0, 255]. An image whose maximum is <= 1 is
    almost certainly a normalised float image; mixing it with [0, 255] images makes gradient
    and SSIM-type metrics collapse silently (Q_ABF 0.40 -> 0.0004). Returns True if all
    images look fine. Also warns (ConstantImageWarning) for a constant image. Raises ValueError if an image contains NaN or Inf, which would
    otherwise make every metric NaN without any message."""
    labels = "ABF" if len(images) == 3 else [f"#{i}" for i in range(len(images))]
    nonfinite = [labels[i] for i, x in enumerate(images) if not _np.all(_np.isfinite(_np.asarray(x, dtype=float)))]
    if nonfinite:
        # a NaN / Inf pixel (typically a diverged fusion network) turns every metric into NaN
        raise ValueError(f"image(s) {', '.join(nonfinite)} contain NaN or Inf values; "
                         "fix the fused output (e.g. np.nan_to_num) before evaluating.")
    flat = [labels[i] for i, x in enumerate(images) if _np.ptp(_np.asarray(x, dtype=float)) == 0]
    if flat:
        # correlation- and variance-normalised metrics (Q_CC, Q_P, Q_CB, Q_CV, Q_FSIM, VIF...) divide
        # by the image's spread: for a constant image they are undefined and return NaN, as in MATLAB
        _warnings.warn(f"image(s) {', '.join(flat)} are constant (a single grey level): "
                       "correlation-type metrics are undefined for such an image and will be NaN. "
                       "A constant fused image usually means the fusion network collapsed.",
                       ConstantImageWarning, stacklevel=3)
    peaks = [float(_np.max(x)) for x in images]
    low = [i for i, m in enumerate(peaks) if m <= 1.0 and labels[i] not in flat]   # constant: warned above
    if not low:
        return True
    which = ", ".join(labels[i] for i in low)
    if len(low) < len(images):
        msg = (f"image(s) {which} have max <= 1 while the others reach "
               f"{max(peaks):.0f}: mixed value ranges make most metrics meaningless. "
               "Scale every image to [0, 255] (e.g. x * 255) before evaluating.")
    else:
        msg = ("all images have max <= 1; the metrics expect grey levels in [0, 255]. "
               "Multiply by 255 to get values comparable with published tables.")
    _warnings.warn(msg, ScaleMismatchWarning, stacklevel=3)
    return False


def evaluate(A, B, F, names=None, check=True):
    """Compute the requested metrics (a list of names or a PRESETS key; default: all).

    Raises ValueError, naming the shapes, if an input the requested metrics use is a colour
    (H, W, 3) array or the inputs differ in shape. With check=True (default) a
    ScaleMismatchWarning is emitted when an image looks normalised to [0, 1]; see check_range()."""
    if isinstance(names, str):
        names = PRESETS[names]
    names = names or list(METRICS)
    used = set("F").union(*(_USES.get(n, "ABF" if METRICS[n][1] else "F") for n in names))
    _check_images("evaluate", **{k: x for k, x in zip("ABF", (A, B, F)) if k in used})
    if check:
        check_range(A, B, F)
    out = {}
    for n in names:
        fn, src = METRICS[n]
        out[n] = fn(A, B, F) if src else fn(F)
    return out


def evaluate_files(path_a, path_b, path_f, names=None, reader=None):
    """Same as evaluate() but reading the three files.

    reader=read_gray (default) follows MATLAB (imread + rgb2gray); reader=read_gray_cv uses the
    OpenCV gray conversion common in Python fusion code bases."""
    reader = reader or read_gray
    return evaluate(reader(path_a), reader(path_b), reader(path_f), names)


read_gray_paper = read_gray_cv  # backwards-compatible alias

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _find_image(folder, stem):
    import os
    for ext in IMAGE_EXTS:
        path = os.path.join(folder, stem + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"no image named '{stem}' in {folder}")


def _score_triple(task):
    stem, pa, pb, pf, names, reader = task
    return {"image": stem, **evaluate(reader(pa), reader(pb), reader(pf), names)}


def _worker_init():
    try:                                   # one OpenCV thread per worker: the pool already uses the cores
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def evaluate_dirs(dir_a, dir_b, dir_f, names=None, reader=None, jobs=1, progress=None):
    """Score every fused image in dir_f against the same-named sources in dir_a / dir_b.

    Returns one dict per image ({"image": stem, metric: value, ...}) in file-name order.
    jobs > 1 scores images in that many worker processes (jobs <= 0: one per CPU core); the
    numbers are identical to jobs=1, only the wall-clock time changes. progress, if given, is
    called as progress(done, total, stem) after each image."""
    import os
    if isinstance(names, str):
        names = PRESETS[names]
    names = names or list(METRICS)
    reader = reader or read_gray
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(dir_f) if f.lower().endswith(IMAGE_EXTS))
    if not stems:
        raise FileNotFoundError(f"no images ({', '.join(IMAGE_EXTS)}) found in {dir_f}")
    tasks = [(s, _find_image(dir_a, s), _find_image(dir_b, s), _find_image(dir_f, s), names, reader) for s in stems]
    jobs = (os.cpu_count() or 1) if jobs is None or jobs <= 0 else jobs
    jobs = min(jobs, len(tasks))
    rows = []
    if jobs == 1:
        results = map(_score_triple, tasks)
        for i, r in enumerate(results, 1):
            rows.append(r)
            if progress:
                progress(i, len(tasks), r["image"])
        return rows
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) as ex:
        for i, r in enumerate(ex.map(_score_triple, tasks), 1):
            rows.append(r)
            if progress:
                progress(i, len(tasks), r["image"])
    return rows

from . import table  # noqa: E402  (comparison tables; uses the names above)

__all__ = list(METRICS) + ["METRICS", "PRESETS", "DIRECTION", "EXPERIMENTAL", "rank", "evaluate", "evaluate_files", "evaluate_dirs", "check_range",
                           "ScaleMismatchWarning", "ConstantImageWarning", "read_gray", "read_gray_cv", "rgb2gray",
                           "edge_sobel", "__version__"]
