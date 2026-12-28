<div align="center">

# fusion-metrics

**Objective quality metrics for image fusion — ported line by line from MATLAB and verified to round-off precision.**

Developed by **[Vu Viet Anh](https://vuvietanh2309.github.io/)** (Vũ Việt Anh) · AI Engineer & Researcher, Hanoi University of Science and Technology

[![tests](https://github.com/VuVietAnh2309/fusion-metrics/actions/workflows/test.yml/badge.svg)](https://github.com/VuVietAnh2309/fusion-metrics/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/fusion-metrics?color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/fusion-metrics/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24536175.svg)](https://doi.org/10.5281/zenodo.24536175)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.10–3.13-3776AB?logo=python&logoColor=white)
![Metrics](https://img.shields.io/badge/metrics-36-8957e5)
![Agreement with MATLAB](https://img.shields.io/badge/agreement_with_MATLAB-%E2%89%A41e--12-2ea043)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VuVietAnh2309/fusion-metrics/blob/main/examples/quickstart.ipynb)

[Quick start](#-quick-start) · [Try it in Colab](https://colab.research.google.com/github/VuVietAnh2309/fusion-metrics/blob/main/examples/quickstart.ipynb) · [Metrics](#-metrics) · [API docs](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/docs/API.md) · [FAQ](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/docs/FAQ.md) · [CLI](#-command-line) · [Verification](#-verification) · [Citation](#-citation) · [Tiếng Việt](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/README.vi.md) · [中文](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/README.zh.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VuVietAnh2309/fusion-metrics/main/assets/verification-dark.svg">
  <img alt="Verification pipeline: test images are scored by the original MATLAB files and by the Python port; values agree to within 1e-12" src="https://raw.githubusercontent.com/VuVietAnh2309/fusion-metrics/main/assets/verification.svg">
</picture>

## Why

Image-fusion papers report Q<sup>AB/F</sup>, MI, NCIE, FMI, VIF… but compute them with scattered MATLAB scripts and
ad-hoc Python re-implementations that quietly disagree: a different gray conversion, a one-pixel shift in
`conv2(...,'same')`, `uint8` saturation in a histogram, a different edge-thinning rule. The same method can then
score differently from paper to paper.

`fusion-metrics` gives one reference implementation that anyone can `pip install`:

- **MATLAB-faithful** — each function is a line-by-line port of a reference `.m` file, keeping its name, argument
  order and numerical quirks.
- **Verified, not assumed** — a self-test compares every metric with values produced by the original `.m` files;
  agreement is at round-off level (≤ 1e-12). It runs in CI on Python 3.10–3.13.
- **Ready for benchmarks** — score one image from Python, or a whole method folder from the command line to CSV.

## 🚀 Quick start

```bash
pip install fusion-metrics
```

```python
import fusion_metrics as fm

A = fm.read_gray("MRI.png")     # MATLAB imread + rgb2gray -> uint8
B = fm.read_gray("PET.png")     # pseudo-colour images are converted to gray
F = fm.read_gray("fused.png")

fm.Q_ABF(A, B, F)                       # one metric
fm.evaluate(A, B, F, "information")     # a preset -> {"Q_MI": ..., "Q_NCIE": ..., ...}
fm.evaluate(A, B, F)                    # all 36 metrics
```

## 📐 Metrics

Full API reference with a worked example for every function: [docs/API.md](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/docs/API.md).

`Q_X(A, B, F)` takes the two sources and the fused image; no-reference metrics take only `F`.
Inputs are grayscale `uint8` or `double` in [0, 255].

Higher is better for most metrics, but **lower is better for `Q_CE`, `Q_NABF`, `Q_H` and `Q_CV`**, and `Q_SF` is best
near 0. `fm.DIRECTION` records this for every metric, and `fm.rank({method: value}, name)` orders methods best-first.
Numbers that differ from another toolkit (for example the `Evaluator.py` used by many fusion repositories) are
explained in [docs/COMPARING.md](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/docs/COMPARING.md).

| Function | Metric | Original reference |
|---|---|---|
| `Q_MLI(F)` | Mean local intensity, [0, 1] | — |
| `Q_En(F)` | Entropy | Roberts et al., *J. Appl. Remote Sens.* 2008 |
| `SF(F)` | Spatial frequency (4 directions) | Eskicioglu & Fisher, *IEEE TCOM* 1995 |
| `Q_AG(F)` | Average gradient (forward differences, [0, 1]) | — |
| `AG_VIFB(F)` | Average gradient, VIFB definition (0–255) | Zhang et al., VIFB, *CVPRW* 2020 |
| `Q_CI(F)` | Contrast index = standard deviation (SD) on [0, 1] | Rao, *Int. J. Remote Sens.* 1997 |
| `Q_EI(F)` | Edge intensity (Sobel), √Σ(Sx²+Sy²) / (M·N) | Rajalingam & Priya, *IJESI* 2018 |
| `Q_MI(A,B,F)` | Mutual information MI(A,F) + MI(B,F), bits | Qu et al., *Electron. Lett.* 2002 |
| `Q_NMI(A,B,F)` | Normalized mutual information | Hossny et al., *Electron. Lett.* 2008 |
| `Q_CE(A,B,F)` | Cross entropy of the histograms (lower = better) | Bulanon et al., *Biosyst. Eng.* 2009 |
| `Q_NCIE(A,B,F)` | Nonlinear correlation information entropy | Wang, Shen & Jin, 2008 |
| `Q_TE(A,B,F)` | Tsallis-entropy mutual information, q = 1.85 | Cvejic et al., *Electron. Lett.* 2006 |
| `Q_TE_Nava(A,B,F)` | Tsallis entropy, q = 0.43137 | Nava et al., *Proc. SPIE* 2007 |
| `Q_FMI(A,B,F)` | Feature mutual information on edge maps, w = 3 | Haghighat et al., *Comput. Electr. Eng.* 2011 |
| `Q_ABF(A,B,F)` | Edge-based Q<sup>AB/F</sup> | Xydeas & Petrović, *Electron. Lett.* 2000 |
| `Q_NABF(A,B,F)` | Fusion artifacts N<sup>AB/F</sup> (modified definition, lower = better) | Shreyamsha Kumar, *SIViP* 2013 |
| `Q_P(A,B,F)` | Phase congruency and moments (product of three correlations) | Zhao, Laganière & Liu, *IJICIC* 2007 |
| `Q_M(A,B,F)` | Multiscale edge preservation (Haar, 2 levels) | Wang & Liu, *ICSP* 2008 |
| `Q_SF(A,B,F)` | Relative spatial-frequency error | Zheng et al., *Inf. Fusion* 2007 |
| `Q_FSIM(A,B,F)` | Feature similarity, (FSIM(A,F) + FSIM(B,F)) / 2 | Zhang et al., *IEEE TIP* 2011 |
| `MS_SSIM(A,B,F)` | SSIM, (SSIM(A,F) + SSIM(B,F)) / 2 — single-scale despite the file name | Wang et al., *IEEE TIP* 2004 |
| `Q_UIQI(A,B,F)` | Universal image quality index, (UIQI(A,F) + UIQI(B,F)) / 2 | Wang & Bovik, *IEEE SPL* 2002 |
| `Q_S(A,B,F)` | Piella's fusion quality index Q<sub>S</sub> (`Q_S.m`, sw = 1) | Piella & Heijmans, *ICIP* 2003 |
| `Q_Sw(A,B,F)` | Piella's weighted index Q<sub>W</sub> (`Q_S.m`, sw = 2) | Piella & Heijmans, *ICIP* 2003 |
| `Q_Se(A,B,F)` | Piella's edge-dependent index Q<sub>E</sub> (`Q_S.m`, sw = 3, α = 1) | Piella & Heijmans, *ICIP* 2003 |
| `Q_C(A,B,F)` | Covariance-weighted SSIM | Cvejic et al., *Int. J. Signal Process.* 2005 |
| `Q_Y(A,B,F)` | SSIM-based metric with redundancy region test | Yang et al., *Inf. Fusion* 2008 |
| `Q_H(A,B,F)` | 1 − entropy-weighted SSIM on 7×7 local-entropy feature maps (**lower = better**) | Hossny, Nahavandi & Creighton, *ICIRA* 2008 |
| `Q_CV(A,B,F)` | CSF-filtered regional difference energy (lower = better) | Chen & Varshney, *Inf. Fusion* 2007 |
| `Q_CB(A,B,F)` | Local contrast preservation with a CSF filter | Chen & Blum, *Image Vis. Comput.* 2009 |
| `Q_PSNR(A,B,F)` | Mean of PSNR(F,A) and PSNR(F,B) | — |
| `Q_CC(A,B,F)` | Mean correlation coefficient | — |
| `Q_SCD(A,B,F)` | Sum of the correlations of differences | Aslantas & Bendes, *AEU* 2015 |
| `VIF_Sheikh(A,B,F)` | VIF(A,F) + VIF(B,F) | Sheikh & Bovik, *IEEE TIP* 2006 |
| `Q_VIFF(A,B,F)` | Visual information fidelity for fusion | Han et al., *Inf. Fusion* 2013 |
| `WLC(A,B,F)` | **Experimental.** Weber local contrast of F on the hottest infrared targets (source `A` by default, `ir="B"` to switch) vs a 5×5 ring around them | Wang, Xie & Li, arXiv:2512.15211 (preprint) |

The taxonomy follows Liu et al., *“Objective assessment of multiresolution image fusion algorithms for context
enhancement in night vision”*, IEEE TPAMI 2012. **Please cite the original paper of every metric you report.**

> [!NOTE]
> Two pairs look alike but are different metrics: `Q_AG` vs `AG_VIFB` (different differences and scale), and
> `Q_VIFF` (Han et al.) vs `VIF_Sheikh` (Sheikh & Bovik). State which one you use.
> `WLC` is **experimental** (`fm.EXPERIMENTAL`): its paper publishes no code, so `matlab_added/WLC.m` is a reference
> written for this library and lists the choices the paper leaves open (percentile method, 5×5 square element,
> ε = 1e-6). Its definition may change in a minor release; report the fusion-metrics version with WLC values.
> `Q_CI` (SD) and `Q_EI` work on different scales: `Q_CI` on [0, 1], `Q_EI` on the input scale.
> `Q_UIQI` follows `UIQI.m`, which does not convert its inputs to double: with `uint8` images the products
> inside it saturate at 255 exactly as in MATLAB. Pass `float64` images for the textbook UIQI.

### Presets

| Preset | Metrics |
|---|---|
| `image` | `Q_MLI`, `Q_En`, `Q_CI`, `SF`, `AG_VIFB`, `Q_EI` |
| `information` | `Q_MI`, `Q_NMI`, `Q_NCIE`, `Q_TE`, `Q_TE_Nava`, `Q_FMI`, `Q_CE` |
| `feature` | `Q_ABF`, `Q_NABF`, `Q_M`, `Q_SF`, `Q_P`, `Q_FSIM` |
| `structural` | `MS_SSIM`, `Q_UIQI`, `Q_S`, `Q_Sw`, `Q_Se`, `Q_C`, `Q_Y` |
| `perception` | `Q_CV`, `Q_CB` |
| `liu2012` | the twelve metrics compared by Liu et al., *TPAMI* 2012: `Q_NMI`, `Q_TE`, `Q_NCIE`, `Q_ABF`, `Q_M`, `Q_SF`, `Q_P`, `Q_S`, `Q_C`, `Q_Y`, `Q_CV`, `Q_CB` |
| `similarity` | `Q_PSNR`, `Q_CC`, `Q_SCD`, `VIF_Sheikh`, `Q_VIFF` |
| `ivif` | `Q_En` (EN), `Q_CI` (SD), `SF`, `Q_MI` (MI), `Q_SCD` (SCD), `VIF_Sheikh` (VIF), `Q_ABF` (Qabf), `MS_SSIM` (SSIM) — the table most infrared–visible fusion papers report (CDDFuse, DDFM, …) |
| `all` | all 36 |

## 💻 Command line

```bash
# one fused image
fusion-metrics MRI.png PET.png fused.png --preset feature

# a whole method: files matched by name across three folders -> per-image CSV + mean ± std
fusion-metrics --dirs data/MRI data/PET results/MyMethod --preset all --csv mymethod.csv

# same, 4 images at a time (identical numbers; -j 0 = one worker per CPU core)
fusion-metrics --dirs data/MRI data/PET results/MyMethod --preset all --csv mymethod.csv -j 4

fusion-metrics --list        # metrics and presets
```

Compare methods: one `--csv` file per method (the file name becomes the method name) → a table with mean ± sample
std, ↑/↓ from `DIRECTION` and the best value in bold. It refuses CSVs scored on different images.

```bash
fusion-metrics table avg.csv max.csv --metrics Q_En Q_MI Q_ABF -d 3   # markdown (default), output below
fusion-metrics table avg.csv gff.csv mymethod.csv -f latex -o table.tex --metrics Q_ABF Q_MI VIF_Sheikh
```

| Method | Q_En ↑ | Q_MI ↑ | Q_ABF ↑ |
|:--|--:|--:|--:|
| avg | 5.703 ± 0.118 | 2.612 ± 0.214 | 0.380 ± 0.015 |
| max | **6.107 ± 0.092** | **6.591 ± 0.189** | **0.495 ± 0.010** |

`-f csv` keeps full precision, `--no-std` prints means only. A malformed CSV is refused with the file, line and
column of the bad cell (write `nan` for a missing score); metric columns that are not in every file are left out, with
a note on stderr. From Python: `fm.table.compare({method: rows})` and `fm.table.render(summary, "latex")`;
[`examples/compare_methods.py`](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/examples/compare_methods.py) runs the whole path, from folders to table.

Use `--metrics Q_ABF Q_MI` instead of `--preset` to score chosen metrics (the default is `all`). Add `--json` for
machine-readable output, or `--reader cv` to use the OpenCV gray conversion instead of MATLAB's.
From Python, `fm.evaluate_dirs("data/MRI", "data/PET", "results/MyMethod", "all", jobs=4)` returns the same
per-image rows.

All 35 metrics of 1.4.0 (before `WLC`) on 16 PET–MRI slices (256×256, Apple M-series): 59 s with 1.3.0 → 49 s serial → **17 s with `-j 4`**.

## ⚡ PyTorch: a whole batch at once, on the GPU

For validation loops, the eight metrics of the `ivif` preset (EN, SD, SF, MI, SCD, VIF, Qabf, SSIM) also exist as
batched PyTorch functions. They take `(N, H, W)` or `(N, 1, H, W)` tensors on any device and return one value per image.

```bash
pip install "fusion-metrics[torch]"
```

```python
from fusion_metrics.torch import evaluate

scores = evaluate(A, B, F)          # dict: name -> tensor of shape (N,)
scores["Q_ABF"].mean()
```

- **Same numbers as the NumPy port.** In float64 (the default on CPU and CUDA) every value matches `fusion_metrics`
  to round-off; `tests/test_torch.py` checks all eight metrics on the seven MATLAB/Octave reference cases. In
  float32 (`dtype=torch.float32`, and always on Apple MPS, which has no float64) values agree to about 1e-5.
- **Faster.** 16 infrared–visible pairs of 480×640, all eight metrics (Apple M-series): NumPy 23.8 s, PyTorch on
  the CPU 2.4 s, on the Mac GPU (MPS, float32) 0.46 s.
- **Evaluation, not losses.** Histograms (EN, MI) and Qabf's branch rules are not differentiable, so the functions
  run under `torch.no_grad()`.
- Pass the original `uint8` tensors for MI: like `fm.Q_MI`, it follows MATLAB's saturating `uint8` arithmetic.

## ⚠️ Conventions that change the numbers

- **Gray conversion.** `read_gray` reproduces MATLAB `imread` + `rgb2gray` (0.298936, 0.587043, 0.114021, rounded) —
  use it to match MATLAB. `read_gray_cv` uses OpenCV's 0.299 / 0.587 / 0.114, common in Python code bases. Loading with
  `cv2.imread(path, 0)` directly gives yet another result.
- **How big are these effects?** Scale mismatches dominate (Q<sup>AB/F</sup> 0.40 → 0.0004 when only F is in [0, 1]);
  gray conversion barely matters (one gray level on ~0.1% of pixels of a pseudo-colour image). Details:
  [Why your image-fusion metrics don't match the paper](https://vuvietanh2309.github.io/blog/fusion-metrics-mismatch/).
  `evaluate()` now emits a `ScaleMismatchWarning` when an image looks normalised to [0, 1] (max ≤ 1); pass
  `check=False` to silence it, or call `fm.check_range(A, B, F)` yourself.
- **No NaN on black backgrounds.** The original `metricYang.m` / `metricCvejic.m` (`Q_Y`, `Q_C`) divide 0 / 0
  wherever both sources are locally flat, which on real medical slices (black background) makes the whole score NaN:
  280 of 304 PET/SPECT/CT–MRI test triples in our check. The port guards those windows (evaluated exactly) and returns
  finite values on all 304; `tests/test_nan.py` keeps every metric finite on black-background images. NaN can still
  appear, as in MATLAB, when an image is **entirely constant** (correlation-type metrics are undefined) —
  `evaluate()` then emits a `ConstantImageWarning`, and it raises `ValueError` if an input already contains NaN / Inf.
- **Data type matters for `Q_MI`.** On `uint8` input MATLAB saturates `255 + 1` to 255, merging the top gray level into
  the previous histogram bin. The port reproduces this from the array's dtype — read images as `uint8`.
- **`Q_S`, `Q_Sw`, `Q_Se` are one `.m` file.** `Q_S.m` is `metricPeilla(A, B, F, sw)`; the port exposes
  `Q_S(A, B, F, sw=1)` plus `Q_Sw` (sw = 2) and `Q_Se` (sw = 3) for convenience.
- **`Q_CV` is complex in MATLAB.** Its CSF filter is not Hermitian-symmetric on the even frequency grid, so the
  `.m` file returns a complex number with a round-off imaginary part (~1e-14); the port returns the real part.
- **Data type matters for `Q_UIQI`.** `UIQI.m` does not convert its inputs to double, so on `uint8` images the
  squares and products inside it are `uint8` in MATLAB (rounded and saturated at 255). The port reproduces this from the
  array's dtype; pass `float64` images to get the textbook UIQI.
- **Edge maps for `Q_FMI`.** MATLAB's `edge()` thins edges inside a compiled mex file. The port reproduces its rule
  (non-maximum suppression with `<=` towards the left/upper and `<` towards the right/lower neighbour), which matches
  values computed in MATLAB.
- **Summation order.** `Q_FMI` branches on exact zero tests, so its sums follow MATLAB's left-to-right order;
  NumPy's pairwise summation would shift results by up to 5e-3.

## ✅ Verification

```bash
python verify/selftest.py        # under a minute, prints "ALL OK"; no MATLAB/Octave needed
```

The self-test scores 7 seeded synthetic cases chosen to hit every code path — structured, noise, saturated 0/255,
low range [0, 40], {0, 1} images, odd size 255×257, and 512×512 — and compares the Python values with those produced by
the original `.m` files in GNU Octave:

- **All checks agree** — the 36 metrics (the experimental `WLC` against its own reference, `matlab_added/WLC.m`, with the infrared source as `A` and as `B`; `Q_FMI` on stored edge maps), plus `Q_UIQI` and `Q_CE` on
  `float64` and [0, 1] inputs — with relative error ≤ 2.1e-12 (most ≈ 1e-15; the largest, `Q_H`, varies slightly with
  the NumPy/SciPy build), and `edge_sobel` reproduces the stored edge maps pixel for pixel.
- **Four ill-conditioned checks use a looser tolerance**, each justified in `RELAXED` in `verify/selftest.py`: `Q_CB`
  on the saturated, low-range and {0, 1} cases (FFT round-off, see below) and `Q_VIFF` on the saturated case (its local
  variances there are round-off at the `.m` file's 1e-10 thresholds; on real images `Q_VIFF` agrees to 1e-14).

A cross-check on 194 real PET/SPECT–MRI cases from the public Harvard Whole Brain Atlas gave the same picture: every
metric within 7e-12 of the `.m` files on identical pixel arrays (`Q_H` within 7e-9), with the two documented
exceptions below.

**Three metrics are numerically ill-conditioned in their reference files** (independently of this port):

- **`Q_C` and `Q_Y`** use SSIM with C₁ = C₂ = 2e-16. Where an image is constant and non-zero over a 7×7 window (e.g.
  saturated regions), the local variances are 0 in exact arithmetic but round-off (±1e-11) in `filter2`, and the `.m`
  result there depends on the summation order — MATLAB, Octave and NumPy give different values (one window: 0.67 in
  Octave, 1.5e5 in NumPy, exact value 0.9986). The port evaluates such windows in exact arithmetic; the reference is a
  verification-only copy of the `.m` file with the same rule (`verify/octave_exactflat/`). On the 42 real cases
  without a non-zero flat window the original `.m` and this copy agree exactly; on the 152 others the original `.m`
  differs from the exact value by up to ~1e-2.
- **`Q_CB`** divides two Gaussian-filtered versions of a CSF band-passed image; where the denominator crosses zero the
  ratio amplifies FFT round-off (~1e-16) by up to ~1e13. Given Octave's own FFT output the port reproduces Octave to
  1e-15, but with each library's FFT the totals differ by a median 2e-5 (max 5e-3) on real images — MATLAB, Octave and
  NumPy do not agree on this metric to more digits.

**`Q_H` is a dissimilarity (lower = better).** Liu's `metricHossny.m`, the only known implementation of Hossny et
al.'s metric, does not run, so `Q_H.m` reconstructs it from the paper. In that file `E = p .* SSIM(...)` weights a
*similarity* by feature importance, and the returned `mean(1 − E)` therefore grows as F departs from the sources:
identical images give a small value (≈ mean(1 − p)), unrelated images approach 1. The port keeps the reference output
unchanged and documents the direction; `Q_H` is not part of the `structural` preset, whose other members are all
higher-is-better.

<details>
<summary><b>Regenerate the reference values (needs GNU Octave)</b></summary>

```bash
conda create -p ./octave -c conda-forge octave octave-image octave-signal
cd verify
python make_reference_cases.py && octave-cli run_reference.m \
  && python selftest.py --export && python selftest.py
```

`verify/octave_shims/` supplies `dwt2` (Haar, MATLAB's default `'sym'` mode — Octave has no Wavelet Toolbox),
`imgradientxy` with MATLAB's border convention, `blkproc` (removed from Octave's image package) and `freqspace` (not
implemented in Octave). They are only used when running the `.m` files in Octave.

</details>

## 🗂️ Repository layout

```
fusion-metrics/
├── fusion_metrics/      # the Python package (CLI in cli.py, tables in table.py, PyTorch in torch.py)
├── matlab/              # reference .m implementations
├── matlab_added/        # MATLAB references for AG_VIFB, VIF_Sheikh and WLC
├── verify/              # self-test, reference cases/values, Octave scripts and shims
├── tests/               # pytest suite, run in CI
├── docs/                # API reference (API.md, generated by make_api.py) and COMPARING.md
├── examples/            # Colab quick start, score_images.py (one image), compare_methods.py (a table)
└── assets/              # README figures
```

## 🧭 Roadmap

Every reference `.m` file in `matlab/` and `matlab_added/` is ported: 36 metrics, including the experimental `WLC`
(roadmap issues #1–#15 closed). Next:

- new metrics are welcome as long as a reference implementation exists — a port is accepted once it passes the
  self-test against its `.m` file (see [CONTRIBUTING.md](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/CONTRIBUTING.md)).

## 📝 Citation

If `fusion-metrics` helps your work, please cite it (GitHub's **“Cite this repository”** button gives the same entry)
**and** the original paper of each metric you report:

```bibtex
@software{vu2026fusionmetrics,
  author  = {Vu, Viet Anh},
  title   = {fusion-metrics: MATLAB-faithful objective quality metrics for image fusion},
  year    = {2026},
  version = {1.6.1},
  doi     = {10.5281/zenodo.24536175},
  url     = {https://github.com/VuVietAnh2309/fusion-metrics}
}
```

## 👤 Author

**Vu Viet Anh** (Vũ Việt Anh) — author and maintainer of the Python package, CLI and verification suite.<br/>
AI Engineer & MSc student in Computer Science, Hanoi University of Science and Technology (HUST).

[![Email](https://img.shields.io/badge/Email-vietanhresearcher%40gmail.com-informational?logo=gmail&logoColor=white)](mailto:vietanhresearcher@gmail.com)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--6977--5922-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0006-6977-5922)
[![Website](https://img.shields.io/badge/Website-vuvietanh2309.github.io-7c3aed)](https://vuvietanh2309.github.io/)
[![GitHub](https://img.shields.io/badge/GitHub-VuVietAnh2309-181717?logo=github)](https://github.com/VuVietAnh2309)

## 📄 License

The package is MIT-licensed. `Q_FSIM`, `Q_VIFF` and `VIF_Sheikh` are translations of third-party code that remains
under its authors' terms (educational and research use only) — see [NOTICE](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/NOTICE). Reference `.m` files keep their
original copyright headers.

The `.m` files in `matlab/` are the reference implementations used for verification; files derived from published
toolboxes keep their original headers.

Questions: [Discussions](https://github.com/VuVietAnh2309/fusion-metrics/discussions) · bugs and new metric ports: [Issues](https://github.com/VuVietAnh2309/fusion-metrics/issues) · contributing: [CONTRIBUTING.md](https://github.com/VuVietAnh2309/fusion-metrics/blob/main/CONTRIBUTING.md).
