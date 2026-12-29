# FAQ

Short answers to the questions that come up most. Every snippet runs as shown with fusion-metrics 1.6.1.

## 1. How do I install it and score one image triple?

```bash
pip install fusion-metrics
```

```python
import fusion_metrics as fm

A = fm.read_gray("ir.png")      # source 1; MATLAB imread + rgb2gray -> uint8 (H, W)
B = fm.read_gray("vis.png")     # source 2
F = fm.read_gray("fused.png")   # fused image

fm.Q_ABF(A, B, F)               # one metric -> float
fm.evaluate(A, B, F, "ivif")    # a preset -> {"Q_En": ..., "Q_CI": ..., ...}
```

From the shell: `fusion-metrics ir.png vis.png fused.png --preset ivif` (add `--json` for machine-readable output,
or `--dirs` to score a whole folder; see [README › Command line](../README.md#-command-line)). The metrics take 2-D
grayscale images, `uint8` or `float64` in [0, 255], all of the same size.

## 2. Which metrics should I report for infrared–visible fusion?

The `ivif` preset is the table most infrared–visible papers report (CDDFuse, DDFM, …):

| Paper column | EN | SD | SF | MI | SCD | VIF | Qabf | SSIM |
|---|---|---|---|---|---|---|---|---|
| fusion-metrics | `Q_En` | `Q_CI` | `SF` | `Q_MI` | `Q_SCD` | `VIF_Sheikh` | `Q_ABF` | `MS_SSIM` |

`fm.evaluate(A, B, F, "ivif")` computes all eight. Two of them are on a different scale than many papers use:
`Q_CI` is the SD of the [0, 1] image, so `255 * fm.Q_CI(F)` is the usual SD, and `Q_MI` is in bits (see question 3).
The same eight metrics also exist as batched PyTorch functions in `fusion_metrics.torch`.

## 3. My numbers don't match a paper or MATLAB. Why?

Usually a different unit or input convention, not a bug. Check these in order:

1. **Scale.** All three images must be on [0, 255] (question 4).
2. **Units and definitions.** `Q_MI` is in bits (log base 2). Code built on `sklearn.metrics.mutual_info_score`, such
   as the `Evaluator.py` in many fusion repositories, reports nats: `fm.Q_MI(A, B, F, uint8_input=False) * np.log(2)`
   gives its value. Its `SF` uses rows and columns only (about 0.7 × `SF`), and its `VIFF` is `VIF_Sheikh`, not
   `Q_VIFF`.
3. **Gray conversion.** `fm.read_gray` matches MATLAB `imread` + `rgb2gray`; `fm.read_gray_cv` matches OpenCV's
   `cvtColor`; `cv2.imread(path, 0)` gives yet another result. On colour images they differ by at most one grey
   level per pixel, a small effect next to scale.
4. **Data type.** `Q_MI` and `Q_UIQI` follow MATLAB's `uint8` arithmetic when the input is `uint8`, as `read_gray`
   returns it.

[COMPARING.md](COMPARING.md) lists every difference we measured against another toolkit. Agreement with the original
`.m` files is checked by `python verify/selftest.py`.

## 4. Why is Qabf (or another metric) tiny or odd?

Almost always mixed scales: a network's fused image in [0, 1] next to sources in [0, 255]. Gradient- and SSIM-type
metrics then collapse without an error (`Q_ABF` 0.40 → 0.0004 in the README example). `fm.evaluate()` warns about it:

```python
F01 = F / 255.0                        # what a network often outputs
fm.evaluate(A, B, F01, ["Q_ABF"])      # ScaleMismatchWarning: image(s) F have max <= 1 while the others reach ...
F = (F01 * 255).round().astype("uint8")   # back to 0..255 (Q_MI needs whole grey levels)
```

The metric functions themselves (`fm.Q_ABF(...)`) do not warn; call `fm.check_range(A, B, F)` if you use them
directly. Two other odd results: a constant image makes correlation-type metrics NaN (`ConstantImageWarning`), and NaN
or Inf pixels raise `ValueError` in `evaluate()`.

## 5. Is higher better for every metric?

No. `fm.DIRECTION` records the better direction of every metric, and `fm.rank` orders methods best-first:

```python
>>> [n for n, d in fm.DIRECTION.items() if d == "lower"]
['Q_CE', 'Q_NABF', 'Q_H', 'Q_CV']
>>> fm.DIRECTION["Q_SF"], fm.DIRECTION["Q_MLI"]
('zero', None)
>>> fm.rank({"avg": 0.41, "gff": 0.66, "pca": 0.52}, "Q_ABF")
['gff', 'pca', 'avg']
```

`Q_SF` is best near 0 (its sign shows over- or under-sharpening), and `Q_MLI` is a mean intensity with no better or
worse. All other metrics are higher-is-better. `fusion-metrics table` takes its ↑/↓ arrows and bold best values from
`DIRECTION`.

## 6. Do I need MATLAB?

No. The package is Python only (NumPy, SciPy, OpenCV; PyTorch is optional). MATLAB and GNU Octave were used to run the
original `.m` files and store their results in `verify/`. `python verify/selftest.py` compares the port with those
stored values and needs neither. You need Octave only to regenerate the reference values
([README › Verification](../README.md#-verification)).
