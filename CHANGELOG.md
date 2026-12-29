# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Colour images and images of different shapes are refused with a clear `ValueError` (#53, #54). Every metric
  function and `evaluate()` name the input and its shape: `Q_ABF: A, B and F must have the same shape, got A (64, 64),
  B (64, 64), F (64, 72)`, or, for an `(H, W, 3)` / `(H, W, 4)` array, `F has shape (64, 64, 3), which looks like a
  colour (RGB/RGBA) image; the metrics expect a 2-D grayscale image`, pointing to `fm.read_gray()` and
  `fm.rgb2gray()`. Before, these inputs ended in raw NumPy / SciPy errors (`operands could not be broadcast
  together`, `convolve2d inputs must both be 2-D arrays`), and with three colour inputs 14 metrics (`Q_En`, `Q_MI`,
  `Q_CC`, …) returned a number that is not the grayscale metric. Only the images a metric uses are checked (`F` for
  no-reference metrics, the infrared source and `F` for `WLC`). The checks read shapes only, so valid inputs give
  bit-identical values; new `tests/test_input_checks.py`, and `docs/API.md` states the rule. No metric values changed.

### Documentation

- README: the self-test's largest relative error is 2.1e-12 (`Q_H`, not 1.7e-12), and the four ill-conditioned checks
  with a looser tolerance (`RELAXED` in `verify/selftest.py`: `Q_CB` on three cases, `Q_VIFF` on one) are named; the
  self-test takes under a minute, not ~20 s; the CLI's `--metrics`; the roadmap counts 36 ported metrics
  (`matlab/` and `matlab_added/`); the BibTeX entry gives version 1.6.1 like `CITATION.cff` (CONTRIBUTING.md: bump it
  with each release); the `examples/compare_methods.py` link also works on PyPI. No metric values changed.
- `examples/quickstart.ipynb`: the stored outputs come from 1.6.1 (they were from 1.4.0), so the comparison table
  shows all 36 metrics including `WLC`; the other 35 values are unchanged. The ↑/↓ arrows come from `fm.DIRECTION`,
  a note explains `WLC`, and the install cell asks for `fusion-metrics>=1.5`.
- README.vi.md and README.zh.md are now full translations of README.md (they were short summaries that sent readers
  to the English README): the metric table, presets, CLI, PyTorch, conventions, verification, repository layout,
  roadmap and the BibTeX entry with version 1.6.1. Metric names, CLI flags and code stay in English. README.zh.md no
  longer says that 9 metrics are still on the roadmap, and its preset table lists every preset in full.
- New `docs/FAQ.md`: installing and scoring one triple, which metrics to report for infrared–visible fusion (the
  `ivif` preset), why numbers differ from a paper or MATLAB (bits vs nats, gray conversion, scale), why `Q_ABF` can
  be tiny (`ScaleMismatchWarning`), which metrics are lower-is-better (`fm.DIRECTION`), and why MATLAB is not
  needed. Linked from the README's navigation bar.

## [1.6.1] — 2026-12-20

### Fixed

- `fusion-metrics table` / `fm.table.read_csv()`: an empty or non-numeric cell now names the file, the line, the
  image and the column (`b.csv, line 3 (image 'i2'), column 'Q_MI': '' is not a number`) instead of
  `could not convert string to float: ''`; a row with too few fields no longer crashes with a `TypeError`. A CSV with
  a header but no rows, and a CSV that lists an image twice, get their own message. When the CSVs do not share every
  metric column, the CLI notes on stderr which columns it left out, and `compare()` returns them as `skipped`
  (#43). New tests in `tests/test_table.py`. No metric values changed.

### Documentation

- `docs/API.md`: new sections for `fusion_metrics.torch` (inputs, dtype, every function, an example on a batch
  computed by `docs/make_api.py`, which now needs PyTorch) and `table.read_csv`; `compare()`'s `skipped`.
- New `examples/compare_methods.py`: from image folders to a comparison table (`evaluate_dirs` → CSV →
  `table.compare_csv` → `render`), or a table from existing CSVs; tested in `tests/test_table.py`.
- README: what `table` does with malformed CSVs, the new example, a repository layout with `tests/` and `docs/`,
  and the 35-metric timing marked as measured before `WLC`. README.vi.md and README.zh.md describe `table` and link
  the PyTorch API section.

## [1.6.0] — 2026-12-09

### Added

- `fusion-metrics table`: compare methods from their `--dirs ... --csv` files (one file per method, named after
  the file) in a markdown table, a LaTeX booktabs tabular or CSV, with mean ± sample std, ↑/↓ from `DIRECTION`
  and the best value in bold (ties all bold; none for `Q_MLI`). It refuses result sets scored on different images,
  so a table never mixes test sets. Python: `fm.table.compare()`, `fm.table.compare_csv()`, `fm.table.render()`.
  New `tests/test_table.py`. No metric values changed.
- `fusion_metrics.torch`: batched PyTorch versions of the eight `ivif` metrics (`Q_En`, `Q_CI`, `SF`, `Q_MI`, `Q_SCD`,
  `VIF_Sheikh`, `Q_ABF`, `MS_SSIM`) and `evaluate()`, for `(N, H, W)` / `(N, 1, H, W)` tensors on CPU, CUDA or MPS.
  In float64 they match the NumPy functions to round-off (new `tests/test_torch.py`, run in CI); float32 agrees to
  about 1e-5. Optional: `pip install "fusion-metrics[torch]"`; nothing else needs PyTorch. 16 pairs of 480×640,
  eight metrics: NumPy 23.8 s, PyTorch CPU 2.4 s, Apple MPS 0.46 s. No existing metric values changed.

### Verification

- `verify/run_reference.m` now gives the same reference values under GNU Octave 11.3 as under 10.3. Octave 11
  changed `mean` to a compensated sum, and its different round-off flipped the exact-equality branches in `Q_FMI.m`
  (`Q_FMI_core` moved by up to 0.12 on the `saturated` case). A `mean` shim with MATLAB's plain `sum / n` restores
  the 10.3 values exactly. No metric values changed: the library already matched MATLAB.

### Unchanged

- The values of all 36 metrics are bit-identical to 1.5.0 (self-test and the API examples).

## [1.5.0] — 2026-12-03

### Added
- `WLC(A, B, F, ir="A")` — **experimental** Weber-inspired local contrast (Wang, Xie & Li, arXiv:2512.15211): how
  much brighter the fused image is on the hottest infrared targets (source at or above its 98th percentile) than on
  the ring a 5×5 dilation adds around them. The paper publishes no code, so `matlab_added/WLC.m` is a reference
  written for this library; it lists the choices the paper leaves open (MATLAB `prctile`, square 5×5 element,
  ε = 1e-6, NaN without a background ring). The Python port matches it exactly on the 7 self-test cases with the
  infrared source as `A` and as `B` (reference values from GNU Octave 11.3; the other 35 metrics keep their Octave
  10.3 references). `fm.EXPERIMENTAL` lists such metrics; their definition may change in a minor release.
  `evaluate()` without names, the `all` preset and the CLI now report 36 metrics.
- `fm.DIRECTION`: whether higher, lower or near-zero is better for each metric (lower for `Q_CE`, `Q_NABF`,
  `Q_H`, `Q_CV`; near 0 for `Q_SF`; none for `Q_MLI`), and `fm.rank({method: value}, name)` to order methods
  best-first. A test keeps it in sync with the direction stated in docs/API.md.
- docs/COMPARING.md: how the `Evaluator.py` used by many fusion repositories relates to fusion-metrics (six metrics
  identical; MI in nats vs bits; SF, PSNR and AG defined differently) and the MATLAB behaviours a Python port must
  reproduce. No metric values change.

### Unchanged
- The values of the 35 existing metrics are bit-identical to 1.4.2 (self-test and the API examples).

## [1.4.2] — 2026-12-02

### Fixed
- The histogram metrics (Q_MI, Q_NMI, Q_NCIE, Q_CE, Q_TE, Q_TE_Nava, Q_En) now run on 32-bit platforms
  — WebAssembly (Pyodide, so fusion-metrics works in the browser), 32-bit Windows. They passed int64 arrays to
  `np.bincount`, which numpy refuses to cast to the 32-bit index type there. All histograms now go through one
  helper that hands `np.bincount` `np.intp` values. No value changes on 64-bit: all 35 metrics are bit-identical
  to 1.4.1 on uint8 and float inputs.

## [1.4.1] — 2026-12-01

### Added
- `examples/quickstart.ipynb` (Open in Colab): builds a toy test set from scikit-image's sample head scan, fuses
  it with two simple rules, then scores one image, compares the rules on all 35 metrics and scores a folder in
  parallel — under a minute on Colab's free CPU, no downloads besides the sample data.

### Changed
- README roadmap updated (all reference metrics are ported).
- PyPI page links to the API docs, CHANGELOG, release notes and the Zenodo DOI.

No changes to the metric code: every value is identical to 1.4.0.

## [1.4.0] — 2026-11-30

### Changed
- `Q_H` is ~4.4× faster (1.18 s → 0.27 s on 256×256): the local-entropy maps sort each 7×7 window and
  sum the occupied bins in ascending order instead of building a 256-bin histogram per window.
  Results are bit-identical to 1.3.0.

### Added
- `--jobs N` / `-j N` for `fusion-metrics --dirs`: score N images in parallel worker processes (`0` = one per
  core). Output is identical to a serial run; 16 PET–MRI slices, all 35 metrics: 59 s (1.3.0) → 17 s with `-j 4`.
- `evaluate_dirs(dir_a, dir_b, dir_f, names, reader, jobs, progress)`: the `--dirs` loop as a Python API.
- `evaluate()` / `check_range()` raise `ValueError` when an image contains NaN or Inf (e.g. a diverged fusion
  network), instead of silently returning NaN for every metric.
- `ConstantImageWarning` when an image has a single grey level: correlation-type metrics (Q_CC, Q_P, Q_CB, Q_CV,
  Q_FSIM, VIF…) are undefined for it and return NaN, as in MATLAB. Such an image no longer also triggers the
  `ScaleMismatchWarning`.
- `tests/test_nan.py`: Q_Y / Q_C — NaN in 280 of 304 real PET/SPECT/CT–MRI test triples with the original
  metricYang.m / metricCvejic.m — and every other metric must stay finite on black-background images.

## [1.3.0] — 2026-11-29

### Added
- `evaluate()` warns (`ScaleMismatchWarning`) when an image looks normalised to [0, 1] while the metrics expect
  [0, 255] — the most common cause of near-zero Q_ABF / SSIM values. New `check_range()` helper; `check=False`
  turns the check off.
- Unit-test suite (`tests/`, pytest) run in CI next to the MATLAB/Octave self-test.
- CLI `--dirs` summary reports mean ± sample standard deviation (`"std"` key in `--json` output), the form
  usually reported in paper tables.

### Fixed
- CLI `--dirs` on a folder without images now exits with an error instead of printing `nan` means.

### Documentation
- State the measured size of the gray-conversion effect (small) and of scale mismatches (large); link the write-up
  on why fusion metrics differ between implementations. The Chinese README overstated the gray-conversion effect.

## [1.2.0] — 2026-11-27

### Added
- Eleven metrics from the remaining `.m` files, ported line by line and verified against them in GNU Octave
  (7 synthetic and 194 real cases): `Q_TE` (Cvejic Tsallis entropy), `Q_NABF` (fusion artifacts), `Q_P` (Zhao
  phase congruency), `Q_S` / `Q_Sw` / `Q_Se` (Piella, `Q_S.m` with sw = 1, 2, 3), `Q_C` (Cvejic), `Q_Y` (Yang),
  `Q_H` (Hossny), `Q_CV` (Chen–Varshney) and `Q_CB` (Chen–Blum). Every `.m` file in `matlab/` now has a port.
- Presets `perception` (`Q_CV`, `Q_CB`) and `liu2012` (the twelve metrics compared by Liu et al., TPAMI 2012);
  `information`, `feature` and `structural` include the new metrics (`Q_H` in no preset, see Notes).
- MATLAB helpers `filter2_same`, `imfilter_corr_symmetric`, `blkproc`, `freqspace_meshgrid`, `im2double`.
- Octave shims `blkproc.m` and `freqspace.m` for verification, and `verify/octave_exactflat/` (see below).

### Notes
- `Q_H` is lower-is-better: `Q_H.m` returns mean(1 − E) where E is an importance-weighted SSIM (a similarity). The
  value is kept as in the reference file and `Q_H` is not included in the `structural` preset.
- `Q_C` and `Q_Y` evaluate windows in which an image is constant in exact arithmetic: with C = 2e-16 the reference
  files return round-off-dependent values there (MATLAB, Octave and NumPy disagree, by up to ~1e-2 on real images).
- `Q_CB` is reproducible across FFT libraries only to a median 2e-5 (max 5e-3) on real images; see README.

## [1.1.0] — 2026-11-26

### Added
- Six metrics ported line by line from their `.m` files and verified against them (≤ 1.4e-13 on synthetic and on
  194 real cases): `Q_CI` (contrast index = SD), `Q_EI` (edge intensity), `Q_CE` (cross entropy), `Q_NMI`
  (normalized mutual information), `MS_SSIM` (SSIM averaged over the two sources) and `Q_UIQI` (universal image
  quality index). With them the package covers SD and SSIM, completing the metric table most infrared–visible
  fusion papers report (EN, SD, SF, MI, SCD, VIF, Qabf, SSIM).
- Presets `structural` (`MS_SSIM`, `Q_UIQI`) and `ivif` (`Q_En`, `Q_CI`, `SF`, `Q_MI`, `Q_SCD`, `VIF_Sheikh`,
  `Q_ABF`, `MS_SSIM`, i.e. EN, SD, SF, MI, SCD, VIF, Qabf, SSIM);
  `image` and `information` now include the new no-reference and information metrics.
- MATLAB helpers `imfilter_conv_replicate` (`imfilter(..., 'replicate', 'conv')`) and `mtimes_elem` (MATLAB
  class rules for element-wise products, used by `Q_UIQI` on `uint8` input).
- Self-test: the new metrics, plus `Q_UIQI` and `Q_CE` on `float64` and [0, 1] inputs.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue and pull-request templates.
- API reference with worked examples (`docs/API.md`).

## [1.0.1] — 2026-11-26

### Changed
- First release archived on Zenodo (DOI [10.5281/zenodo.24536175](https://doi.org/10.5281/zenodo.24536175)); no code changes.

## [1.0.0] — 2026-11-25

### Added
- 18 image-fusion quality metrics ported line by line from reference MATLAB code and verified against it
  (≤ 1e-12): `Q_MLI`, `Q_AG`, `Q_En`, `SF`, `Q_SF`, `Q_PSNR`, `Q_CC`, `Q_SCD`, `Q_MI`, `Q_ABF`, `Q_VIFF`, `Q_M`,
  `Q_NCIE`, `Q_TE_Nava`, `Q_FSIM`, `Q_FMI`, `AG_VIFB`, `VIF_Sheikh`.
- Presets `image`, `information`, `feature`, `similarity`, `all`; `evaluate` / `evaluate_files`.
- `fusion-metrics` command-line tool (single image or whole folders → CSV/JSON).
- Self-test against Octave reference values; CI on Python 3.10–3.13; PyPI release via Trusted Publishing.

[Unreleased]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.6.1...HEAD
[1.6.1]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.4.2...v1.5.0
[1.4.2]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/VuVietAnh2309/fusion-metrics/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/VuVietAnh2309/fusion-metrics/releases/tag/v1.0.0
