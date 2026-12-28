# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Regenerate docs/API.md. Every example value is computed by the installed package.

    python docs/make_api.py
"""
import inspect
import os

import numpy as np

import fusion_metrics as fm

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> (what it measures, range / direction, original reference)
INFO = {
    "Q_MLI": ("Mean local intensity of the fused image.", "[0, 1]", "—"),
    "Q_En": ("Shannon entropy of the fused image (information content).", "bits, higher = more information",
             "Roberts et al., J. Appl. Remote Sens. 2008"),
    "SF": ("Spatial frequency over rows, columns and both diagonals (activity / sharpness).", "≥ 0, higher = sharper",
           "Eskicioglu & Fisher, IEEE Trans. Commun. 1995"),
    "Q_AG": ("Average gradient with forward differences on the [0, 1] scale.", "≥ 0, higher = sharper", "—"),
    "AG_VIFB": ("Average gradient as defined in the VIFB benchmark (central differences, 0–255 scale).",
                "≥ 0, higher = sharper", "Zhang et al., VIFB, CVPR Workshops 2020"),
    "WLC": ("EXPERIMENTAL. Weber-inspired local contrast: how much brighter F is on the hottest infrared targets "
            "(source at or above its 98th percentile) than on the ring a 5x5 dilation adds around them. `ir=\"A\"` "
            "names the infrared source. The paper publishes no code; the open choices are listed in "
            "`matlab_added/WLC.m`.",
            "unbounded, higher = better (negative: targets darker than their surroundings)",
            "Wang, Xie & Li, arXiv:2512.15211 (preprint)"),
    "Q_MI": ("Mutual information MI(A,F) + MI(B,F).", "bits, higher = better", "Qu et al., Electron. Lett. 2002"),
    "Q_NCIE": ("Nonlinear correlation information entropy between A, B and F.", "[0, 1], higher = better",
               "Wang, Shen & Jin, 2008"),
    "Q_TE_Nava": ("Normalised Tsallis-entropy mutual information, q = 0.43137.", "higher = better",
                  "Nava et al., Proc. SPIE 2007"),
    "Q_FMI": ("Feature mutual information on Sobel edge maps, window 3.", "[0, 1], higher = better",
              "Haghighat et al., Comput. Electr. Eng. 2011"),
    "Q_ABF": ("Edge-strength-and-orientation preservation Q^AB/F.", "[0, 1], higher = better",
              "Xydeas & Petrović, Electron. Lett. 2000"),
    "Q_M": ("Multiscale edge preservation (Haar wavelet, 2 levels).", "[0, 1], higher = better",
            "Wang & Liu, ICSP 2008"),
    "Q_SF": ("Relative spatial-frequency error of F against the sources.", "≈ 0 is best; sign shows over/under-sharpening",
             "Zheng et al., Inf. Fusion 2007"),
    "Q_FSIM": ("Feature similarity (FSIM(A,F) + FSIM(B,F)) / 2.", "[0, 1], higher = better",
               "Zhang et al., IEEE Trans. Image Process. 2011"),
    "Q_PSNR": ("Mean of PSNR(F, A) and PSNR(F, B).", "dB, higher = better", "—"),
    "Q_CC": ("Mean correlation coefficient between F and each source.", "[-1, 1], higher = better", "—"),
    "Q_SCD": ("Sum of the correlations of differences.", "≤ 2, higher = better",
              "Aslantas & Bendes, AEU Int. J. Electron. Commun. 2015"),
    "VIF_Sheikh": ("Visual information fidelity VIF(A,F) + VIF(B,F), pixel-domain multiscale.",
                   "≥ 0, higher = better", "Sheikh & Bovik, IEEE Trans. Image Process. 2006"),
    "Q_VIFF": ("Visual information fidelity for fusion (VIFF).", "[0, 1], higher = better",
               "Han et al., Inf. Fusion 2013"),
    "Q_CI": ("Contrast index: population standard deviation (SD) of F on the [0, 1] scale.",
             "≥ 0, higher = more contrast", "Rao, Int. J. Remote Sens. 1997"),
    "Q_EI": ("Edge intensity sqrt(sum(Sx² + Sy²)) / (M·N) with Sobel kernels, on the input scale.",
             "≥ 0, higher = stronger edges", "Rajalingam & Priya, IJESI 2018"),
    "Q_CE": ("Cross entropy 0.5·[KL(h_A‖h_F) + KL(h_B‖h_F)] of the 256-bin histograms.", "≥ 0, lower = better",
             "Bulanon et al., Biosyst. Eng. 2009"),
    "Q_NMI": ("Normalized mutual information 2·[MI(A,F)/(H(A)+H(F)) + MI(B,F)/(H(B)+H(F))].",
              "[0, 2], higher = better", "Hossny et al., Electron. Lett. 2008"),
    "MS_SSIM": ("SSIM (SSIM(A,F) + SSIM(B,F)) / 2, single-scale, 11×11 Gaussian window.", "[-1, 1], higher = better",
                "Wang et al., IEEE Trans. Image Process. 2004"),
    "Q_UIQI": ("Universal image quality index (UIQI(A,F) + UIQI(B,F)) / 2, 8×8 window. uint8 input follows MATLAB's "
               "uint8 arithmetic inside UIQI.m; pass float64 for the textbook index.", "[-1, 1], higher = better",
               "Wang & Bovik, IEEE Signal Process. Lett. 2002"),
    "Q_TE": ("Tsallis-entropy mutual information I_q(A,F) + I_q(B,F), q = 1.85.", "higher = better",
             "Cvejic, Canagarajah & Bull, Electron. Lett. 2006"),
    "Q_NABF": ("Fusion artifacts N^AB/F: weighted share of edges that F strengthens without preserving them "
               "(modified definition).", "[0, 1], lower = better", "Shreyamsha Kumar, Signal Image Video Process. 2013"),
    "Q_P": ("Phase-congruency metric: product of the masked correlations of phase congruency and of the maximum "
            "and minimum moments.", "≤ 1, higher = better", "Zhao, Laganière & Liu, IJICIC 2007"),
    "Q_S": ("Piella's fusion quality index Q_S (local SSIM weighted by the source variances).", "[-1, 1], higher = better",
            "Piella & Heijmans, ICIP 2003"),
    "Q_Sw": ("Piella's weighted fusion quality index Q_W (saliency-weighted Q_S).", "[-1, 1], higher = better",
             "Piella & Heijmans, ICIP 2003"),
    "Q_Se": ("Piella's edge-dependent fusion quality index Q_E = Q_W(edge maps)^2 (alpha = 1).",
             "[-1, 1], higher = better", "Piella & Heijmans, ICIP 2003"),
    "Q_C": ("Cvejic's metric: SSIM maps weighted by the local source–fused covariances.", "[0, 1], higher = better",
            "Cvejic et al., Int. J. Signal Process. 2005"),
    "Q_Y": ("Yang's SSIM-based metric (weighted SSIM in redundant regions, maximum SSIM elsewhere).",
            "[0, 1], higher = better", "Yang et al., Inf. Fusion 2008"),
    "Q_H": ("SSIM of 7×7 local-entropy feature maps, weighted by the sources' relative entropy; returns mean(1 − E).",
            "lower = better (E is a weighted similarity, so 1 − E is a dissimilarity; see README › Verification)", "Hossny, Nahavandi & Creighton, ICIRA 2008"),
    "Q_CV": ("Chen–Varshney metric: CSF-filtered difference energy in 16×16 regions weighted by edge energy.",
             "≥ 0, lower = better", "Chen & Varshney, Inf. Fusion 2007"),
    "Q_CB": ("Chen–Blum metric: preservation of CSF-filtered local contrast.", "[0, 1], higher = better",
             "Chen & Blum, Image Vis. Comput. 2009"),
}


def example_images():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:128, 0:128]
    a = (128 + 100 * np.sin(x / 9.0) * np.cos(y / 13.0)).clip(0, 255).astype(np.uint8)   # "anatomical"
    b = ((np.hypot(x - 64, y - 64) < 40) * 180 + rng.integers(0, 40, a.shape)).clip(0, 255).astype(np.uint8)
    f = ((a.astype(np.float64) + b) / 2).round().astype(np.uint8)                          # naive average fusion
    return a, b, f


def torch_section(A, B, F, vals):
    """docs for fusion_metrics.torch; values computed on a batch of the example images."""
    try:
        import torch
        from fusion_metrics import torch as fmt
    except ImportError:
        raise SystemExit("docs/make_api.py needs PyTorch for the fusion_metrics.torch section: "
                         'pip install "fusion-metrics[torch]"')
    batch = [torch.from_numpy(np.stack([x, x])) for x in (A, B, F)]   # the same triple twice: N = 2
    scores = fmt.evaluate(*batch)
    worst = max(abs(float(scores[n][0]) - vals[n]) / max(abs(vals[n]), 1e-12) for n in fmt.IVIF)
    sig = {n: "(A, B, F" if n in ("Q_MI", "Q_SCD", "VIF_Sheikh", "Q_ABF", "MS_SSIM") else "(F" for n in fmt.IVIF}
    return ["## PyTorch: `fusion_metrics.torch`", "",
            "Batched versions of the eight metrics of the `ivif` preset, for validation loops. Optional: "
            '`pip install "fusion-metrics[torch]"`; the rest of the package does not import PyTorch.', "",
            "- Inputs: tensors of shape `(N, H, W)` or `(N, 1, H, W)` (a single `(H, W)` image counts as `N = 1`), "
            "grey levels 0..255, on any device (CPU, CUDA, MPS).",
            "- Each function returns a tensor of shape `(N,)`: one value per image triple, the same quantity as the "
            "NumPy function of the same name.",
            "- `dtype=None` computes in float64 (float32 on MPS, which has no float64). In float64 the values match "
            "the NumPy port to round-off; float32 agrees to about 1e-5.",
            "- Evaluation, not losses: everything runs under `torch.no_grad()`.", "",
            "### `evaluate(A, B, F, names=None, dtype=None) -> dict[str, Tensor]`", "",
            "`names`: a list of the names below, or `None` / `\"ivif\"` for all eight. Other names raise `KeyError`.", "",
            "```python",
            ">>> import torch",
            ">>> from fusion_metrics.torch import evaluate",
            ">>> At, Bt, Ft = (torch.from_numpy(np.stack([x, x])) for x in (A, B, F))   # N = 2",
            ">>> s = evaluate(At, Bt, Ft)",
            '>>> s["Q_ABF"]',
            f"tensor([{float(scores['Q_ABF'][0]):.4f}, {float(scores['Q_ABF'][1]):.4f}], dtype=torch.float64)",
            "```", "",
            f"On these images the largest relative difference from `fm.evaluate(A, B, F)` over the eight metrics "
            f"is {worst:.1e}.", "",
            "### Functions", "",
            ", ".join(f"`{n}{sig[n]}, dtype=None)`" if n != "Q_MI" else "`Q_MI(A, B, F, uint8_input=None, dtype=None)`"
                      for n in fmt.IVIF) + ". "
            "`Q_MI` follows the dtype rule of `fm.Q_MI` (MATLAB's saturating `uint8` arithmetic): pass the original "
            "`uint8` tensors for 8-bit images, or set `uint8_input`.", ""]


def main():
    A, B, F = example_images()
    vals = fm.evaluate(A, B, F)
    out = ["# API reference", "",
           f"*Generated by `docs/make_api.py` for fusion-metrics {fm.__version__}. Example values are computed by the "
           "package itself.*", "",
           "## Conventions", "",
           "- `A`, `B`: source images; `F`: fused image. 2-D grayscale arrays, `uint8` or `float64` in [0, 255].",
           "- A colour array (`(H, W, 3)` or `(H, W, 4)`) or images of different shapes raise `ValueError` naming the "
           "shapes. Only the images a metric uses are checked: `F` for no-reference metrics, the infrared source and "
           "`F` for `WLC`.",
           "- Every metric returns a Python `float`.",
           "- Read files with `fm.read_gray(path)` (MATLAB `imread` + `rgb2gray`) to reproduce MATLAB values; "
           "`fm.read_gray_cv(path)` uses OpenCV's gray conversion instead.", "",
           "## Example inputs", "",
           "All examples below use the same deterministic 128×128 images:", "",
           "```python",
           "import numpy as np, fusion_metrics as fm",
           "rng = np.random.default_rng(0)",
           "y, x = np.mgrid[0:128, 0:128]",
           "A = (128 + 100*np.sin(x/9.0)*np.cos(y/13.0)).clip(0, 255).astype(np.uint8)",
           "B = ((np.hypot(x-64, y-64) < 40)*180 + rng.integers(0, 40, A.shape)).clip(0, 255).astype(np.uint8)",
           "F = ((A.astype(np.float64) + B) / 2).round().astype(np.uint8)   # naive average fusion",
           "```", "",
           "## High-level API", "",
           "### `evaluate(A, B, F, names=None) -> dict[str, float]`", "",
           "Compute several metrics at once. `names` is a list of metric names, a preset name "
           f"({', '.join(f'`{k}`' for k in fm.PRESETS)}), or `None` for all metrics.", "",
           "```python", ">>> fm.evaluate(A, B, F, \"feature\")",
           "{" + ", ".join(f"'{k}': {vals[k]:.6f}" for k in fm.PRESETS["feature"]) + "}", "```", "",
           "### `evaluate_files(path_a, path_b, path_f, names=None, reader=None) -> dict[str, float]`", "",
           "Same as `evaluate`, reading the three image files with `reader` (default `read_gray`).", "",
           "### `evaluate_dirs(dir_a, dir_b, dir_f, names=None, reader=None, jobs=1, progress=None) -> list[dict]`", "",
           "Score every fused image in `dir_f` against the same-named sources in `dir_a` / `dir_b`; one dict per image "
           "(`{'image': stem, metric: value, ...}`) in file-name order. `jobs > 1` uses that many worker processes "
           "(`jobs <= 0`: one per CPU core) with results identical to `jobs=1`; `progress(done, total, stem)` is called "
           "after each image. The CLI's `--dirs ... -j N` uses it.", "",
           "### `check_range(*images) -> bool`", "",
           "Input checks run by `evaluate()`: raises `ValueError` for NaN / Inf pixels, warns `ConstantImageWarning` for "
           "a single-grey-level image (correlation-type metrics are then undefined) and `ScaleMismatchWarning` for "
           "images that look normalised to [0, 1].", "",
           "### `read_gray(path) -> np.ndarray[uint8]` · `read_gray_cv(path)` · `rgb2gray(rgb)`", "",
           "Image readers and MATLAB's exact `rgb2gray` (coefficients 0.298936, 0.587043, 0.114021, rounded).", "",
           "### `METRICS`, `PRESETS`", "",
           "`METRICS` maps each name to `(function, needs_sources)`; `PRESETS` maps a group name to a list of metric "
           "names.", "",
           "### `DIRECTION`, `rank(scores, name) -> list`", "",
           "`DIRECTION` maps each metric to `\"higher\"`, `\"lower\"`, `\"zero\"` (closest to 0 is best, Q_SF) or "
           "`None` (descriptive only, Q_MLI). Lower is better for "
           + ", ".join(f"`{n}`" for n, d in fm.DIRECTION.items() if d == "lower")
           + ". `rank({method: value}, name)` orders methods best-first by that metric, NaN last.", "",
           "```python", '>>> fm.rank({"avg": 0.41, "gff": 0.66, "pca": 0.52}, "Q_ABF")', "['gff', 'pca', 'avg']",
           '>>> fm.rank({"avg": 0.9, "gff": 0.4}, "Q_CV")', "['gff', 'avg']", "```", "",
           "### `table.compare(results, names=None) -> dict` · `table.render(summary, fmt, decimals=4, std=True)`", "",
           "`results` is `{method: evaluate_dirs() rows}`; `table.compare_csv(paths)` reads the `--csv` files instead "
           "(method = file name). `compare` gives mean, sample std and the best method(s) per metric by `DIRECTION` "
           "(ties all count, none for `Q_MLI`) and raises `ValueError` when the methods were scored on different "
           "images. `render` returns a `\"markdown\"` table, a `\"latex\"` booktabs tabular or `\"csv\"` text, "
           "best value in bold. `compare` also returns `skipped`: the metrics left out by default because some "
           "method lacks them (the CLI prints them on stderr).", "",
           "### `table.read_csv(path) -> list[dict]`", "",
           "Read one `--csv` file back into `evaluate_dirs()` rows. `nan` cells are read as NaN; an empty or "
           "non-numeric cell, a row with too few or too many fields, a file with no `image` column and a file with "
           "no rows raise `ValueError` naming the file, the line, the image and the column.", ""]
    out += torch_section(A, B, F, vals)
    out += ["## Metrics", ""]
    for name, (fn, src) in fm.METRICS.items():
        what, rng_, ref = INFO[name]
        sig = "(A, B, F)" if src else "(F)"
        call = f"fm.{name}(A, B, F)" if src else f"fm.{name}(F)"
        groups = [k for k, v in fm.PRESETS.items() if k != "all" and name in v]
        out += [f"### `{name}{sig} -> float`", "",
                what, "",
                f"- **Range / direction:** {rng_} (`DIRECTION`: `{fm.DIRECTION[name]}`)",
                f"- **Reference:** {ref}",
                f"- **Presets:** {', '.join(f'`{g}`' for g in groups) or '—'}",
                f"- **Source:** `fusion_metrics/{inspect.getmodule(fn).__name__.split('.')[-1]}.py`", "",
                "```python", f">>> {call}", f"{vals[name]:.6f}", "```", ""]
    out += ["## Command line", "", "```text", "fusion-metrics A B F [--preset NAME | --metrics NAME ...] "
            "[--reader matlab|cv] [--json]", "fusion-metrics --dirs DIR_A DIR_B DIR_F [--csv FILE] ...",
            "fusion-metrics table METHOD.csv ... [--format markdown|latex|csv] [--metrics NAME ...] [-d N] "
            "[--no-std] [-o FILE]",
            "fusion-metrics --list | --version", "```", ""]
    with open(os.path.join(HERE, "API.md"), "w") as fh:
        fh.write("\n".join(out))
    print(f"wrote docs/API.md ({len(fm.METRICS)} metrics)")


if __name__ == "__main__":
    main()
