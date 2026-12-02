# Comparing with other implementations

Fusion papers often report numbers computed by a different toolkit. A gap between those numbers and
fusion-metrics usually comes from a **different definition or unit**, not from a bug. This page lists
the differences we have measured, so you can tell which case you are looking at.

fusion-metrics follows the original MATLAB `.m` files exactly (see [README › Verification](../README.md#-verification)
and `python verify/selftest.py`).

## The Python `Evaluator.py` used by many fusion repositories

Many fusion repositories ship a `utils/Evaluator.py`, starting with
[CDDFuse](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) (CVPR 2023) and repositories derived from it. We
scored the same fused images with that file and with fusion-metrics, on medical (MRI–CT) and
infrared–visible (TNO) pairs. The inputs were read the way the repository's own test script reads them.

| Evaluator | fusion-metrics | Agreement | Why they differ |
|---|---|---|---|
| `EN` | `Q_En(F)` | identical | — |
| `SD` | `255 * Q_CI(F)` | identical | `Q_CI` is the same standard deviation on the [0, 1] scale |
| `SCD` | `Q_SCD(A, B, F)` | identical | — |
| `VIFF` | `VIF_Sheikh(A, B, F)` | identical | Evaluator's `VIFF` is Sheikh & Bovik's pixel-domain VIF summed over both sources, **not** Han et al.'s VIFF (`Q_VIFF`) |
| `Qabf` | `Q_ABF(A, B, F)` | identical | — |
| `CC` | `Q_CC(A, B, F)` | identical | — |
| `MI` | `Q_MI(A, B, F, uint8_input=False) * ln 2` | identical after conversion | Evaluator uses `sklearn.metrics.mutual_info_score`, which reports **nats**; fusion-metrics reports **bits**. The default `uint8_input` also reproduces MATLAB's saturating `uint8 + 1` histogram index, which shifts MI by about 0.2 % on images that reach 255 |
| `SF` | — (closest: `SF(F)`) | ≈ 0.7× | Evaluator uses rows and columns only. `SF` follows Zheng et al. 2007 and also adds both diagonals |
| `PSNR` | — (closest: `Q_PSNR`) | ≈ 0.7–1 dB lower | Evaluator takes `10·log10(max(F)² / mean(MSE_A, MSE_B))`, i.e. the PSNR of the averaged MSE with peak `max(F)`. `Q_PSNR` averages the two PSNRs with peak 255 |
| `AG` | — (closest: `AG_VIFB(F)`) | within 1 % | the gradients are taken at the image border differently |
| `SSIM` | — | — | `skimage` `ssim(F, A) + ssim(F, B)`. On float input the result depends on the scikit-image version: older releases such as 0.19 (pinned by CDDFuse) silently used the float dtype range, `data_range = 2`, while current releases raise an error unless `data_range` is given. Report the version together with the number. |

In code:

```python
import numpy as np, fusion_metrics as fm

mi_nats = fm.Q_MI(A, B, F, uint8_input=False) * np.log(2)   # = Evaluator.MI(F, A, B)
sd      = 255 * fm.Q_CI(F)                                   # = Evaluator.SD(F)
vif     = fm.VIF_Sheikh(A, B, F)                             # = Evaluator.VIFF(F, A, B)
```

## MATLAB behaviours a Python port has to reproduce

These are the places where a straightforward NumPy/SciPy translation of a `.m` metric gives a
different number. fusion-metrics handles each one in `fusion_metrics/_matlab.py`.

| MATLAB | Naive Python | What goes wrong |
|---|---|---|
| `round(x)` rounds halves away from zero | `np.round` rounds halves to even | grey levels such as 2.5 land in a different histogram bin |
| `uint8(x)` saturates to [0, 255] and rounds | `astype(np.uint8)` wraps around and truncates | `255 + 1` stays 255 in MATLAB. This affects histogram indices (`Q_MI`) |
| uint8 arithmetic stays uint8 (`a .* b` saturates) | NumPy promotes or wraps | products of images saturate in MATLAB |
| `rgb2gray` coefficients 0.298936, 0.587043, 0.114021, then rounding | OpenCV uses 0.299, 0.587, 0.114 | a 1-level difference on some pixels. `read_gray` follows MATLAB, `read_gray_cv` follows OpenCV |
| `conv2(x, k, 'same')` is a true convolution (kernel rotated 180°) | `scipy.ndimage.correlate` | asymmetric kernels (Sobel, gradient filters) flip sign or direction |
| `filter2` / `imfilter` default to correlation with **zero** padding | `scipy.ndimage` defaults to `reflect` padding | values differ along the border |
| `imfilter(..., 'replicate')`, `'symmetric'` | `mode='nearest'`, `mode='reflect'` (note: NumPy's `'symmetric'` ≠ SciPy's `'reflect'`) | wrong padding mode near the border |
| `std(x)` divides by N−1, `std(x, 1)` by N | `np.std` divides by N | slightly different variances |
| `blkproc` zero-pads to a multiple of the block size | slicing drops the remainder | border blocks are lost or wrong |
| `im2double` divides uint8 by 255 but leaves doubles unchanged | dividing every image by 255 | images already in [0, 255] as double end up in [0, 1/255] |

If you find another toolkit whose numbers differ from fusion-metrics, please open an issue with
one image triple. We will measure the difference and add it to this page.
