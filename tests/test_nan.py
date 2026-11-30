"""No NaN / Inf on images with flat regions (black medical backgrounds).

The original metricYang.m / metricCvejic.m (Q_Y, Q_C) divide 0 / 0 wherever both sources are
locally flat and return NaN for most real PET/SPECT/CT-MRI slices; these tests pin the fix and
check every metric on the same kind of input."""
import warnings

import numpy as np
import pytest

import fusion_metrics as fm


def _medical_like(seed=0, n=64):
    """Sources on a black background (only a central disc carries texture), uint8."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    disc = (xx - n / 2) ** 2 + (yy - n / 2) ** 2 < (n / 3) ** 2
    A = ((127 + 90 * np.sin(xx / 4.0) + rng.normal(0, 6, (n, n))) * disc).clip(0, 255).astype(np.uint8)
    B = ((110 + 80 * np.cos(yy / 6.0) + rng.normal(0, 6, (n, n))) * disc).clip(0, 255).astype(np.uint8)
    F = np.maximum(A, B)
    return A, B, F


def _call(name, A, B, F):
    fn, needs_sources = fm.METRICS[name]
    return fn(A, B, F) if needs_sources else fn(F)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("name", ["Q_Y", "Q_C"])
def test_qy_qc_finite_on_black_background(name, seed):
    A, B, F = _medical_like(seed)
    v = _call(name, A, B, F)
    assert np.isfinite(v) and 0 <= v <= 1, v


def test_qy_qc_finite_when_sources_identical_and_flat_regions():
    A, _, _ = _medical_like()
    assert np.isfinite(fm.Q_Y(A, A, A)) and np.isfinite(fm.Q_C(A, A, A))


@pytest.mark.parametrize("name", sorted(fm.METRICS))
def test_every_metric_finite_on_black_background(name):
    A, B, F = _medical_like()
    with np.errstate(all="raise"):     # a 0/0 anywhere would also surface as FloatingPointError
        try:
            v = _call(name, A, B, F)
        except FloatingPointError:
            with np.errstate(all="ignore"):
                v = _call(name, A, B, F)
    assert np.isfinite(v), f"{name} = {v}"


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_input_is_rejected(bad):
    A, B, F = _medical_like()
    F = F.astype(float)
    F[5, 5] = bad
    with pytest.raises(ValueError, match="NaN or Inf"):
        fm.evaluate(A, B, F, ["Q_Y"])


def test_constant_fused_image_warns():
    A, B, _ = _medical_like()
    F = np.zeros_like(A)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fm.check_range(A, B, F)
    assert [type(x.message) for x in w] == [fm.ConstantImageWarning]
    assert "F" in str(w[0].message)
