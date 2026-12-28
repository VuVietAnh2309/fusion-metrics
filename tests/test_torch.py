"""fusion_metrics.torch agrees with the NumPy port (which is checked against MATLAB/Octave)."""
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scipy.io import loadmat  # noqa: E402

import fusion_metrics as fm  # noqa: E402
import fusion_metrics.torch as fmt  # noqa: E402

CASES = loadmat(pathlib.Path(__file__).parents[1] / "verify" / "reference_cases.mat")
NAMES = [str(n[0]) for n in np.ravel(CASES["names"])]
SOURCES = {"Q_En": False, "Q_CI": False, "SF": False}


def numpy_value(name, A, B, F):
    f = getattr(fm, name)
    return f(F) if name in SOURCES else f(A, B, F)


def close(a, b, rtol=1e-10, atol=1e-12):
    return abs(a - b) <= atol + rtol * abs(b)


@pytest.mark.parametrize("case", range(len(NAMES)), ids=NAMES)
@pytest.mark.parametrize("name", fmt.IVIF)
def test_reference_cases_match_numpy(case, name):
    k = case + 1
    A, B, F = (CASES[f"{x}{k}"] for x in "ABF")
    if name == "MS_SSIM" and min(F.shape) < 11:
        pytest.skip("SSIM needs 11x11")
    want = numpy_value(name, A, B, F)
    got = fmt.evaluate(torch.from_numpy(A), torch.from_numpy(B), torch.from_numpy(F), [name])[name]
    assert got.shape == (1,)
    assert close(float(got[0]), want), (NAMES[case], name, float(got[0]), want)


def test_batch_matches_per_image():
    rng = np.random.default_rng(7)
    n, h, w = 5, 72, 64
    A = rng.integers(0, 256, (n, h, w), dtype=np.uint8)
    B = rng.integers(0, 256, (n, h, w), dtype=np.uint8)
    F = ((A.astype(np.uint16) + B) // 2).astype(np.uint8)
    F[0] = A[0]                          # identical to a source: Q_ABF/SSIM edge cases
    F[1, :10] = 255                       # saturated band: Q_MI uint8 rule
    out = fmt.evaluate(torch.from_numpy(A), torch.from_numpy(B), torch.from_numpy(F)[:, None])  # (N,1,H,W)
    for name, vals in out.items():
        assert vals.shape == (n,)
        for i in range(n):
            want = numpy_value(name, A[i], B[i], F[i])
            assert close(float(vals[i]), want), (name, i, float(vals[i]), want)


def test_batch_of_one():
    """N = 1 given as (1, H, W) and as (1, 1, H, W) for all three inputs (a bare (H, W) image is
    covered by test_reference_cases_match_numpy): shape (1,) and the NumPy value."""
    rng = np.random.default_rng(5)
    A = rng.integers(0, 256, (64, 56), dtype=np.uint8)
    B = rng.integers(0, 256, (64, 56), dtype=np.uint8)
    F = np.maximum(A, B)
    for shape in ((1, 64, 56), (1, 1, 64, 56)):
        out = fmt.evaluate(*(torch.from_numpy(x).reshape(shape) for x in (A, B, F)))
        for name, vals in out.items():
            assert vals.shape == (1,), (shape, name, tuple(vals.shape))
            want = numpy_value(name, A, B, F)
            assert close(float(vals[0]), want), (shape, name, float(vals[0]), want)


def test_float_input_on_unit_range():
    rng = np.random.default_rng(3)
    F = rng.random((2, 32, 32))
    for name in ("Q_En", "Q_CI", "SF"):
        got = getattr(fmt, name)(torch.from_numpy(F))
        for i in range(2):
            assert close(float(got[i]), getattr(fm, name)(F[i]))


def test_float32_is_close():
    rng = np.random.default_rng(11)
    A = rng.integers(0, 256, (3, 64, 64)).astype(np.float64)
    B = rng.integers(0, 256, (3, 64, 64)).astype(np.float64)
    F = np.round((A + B) / 2)
    t = [torch.from_numpy(x) for x in (A, B, F)]
    d64 = fmt.evaluate(*t)
    d32 = fmt.evaluate(*t, dtype=torch.float32)
    for name in fmt.IVIF:
        assert d32[name].dtype == torch.float32, name
        # docs/API.md: "float32 agrees to about 1e-5" (largest here: VIF_Sheikh, ~1.5e-6 on CPU)
        assert torch.allclose(d32[name].double(), d64[name], rtol=1e-5, atol=1e-8), name


def test_float32_input_is_computed_in_float64():
    """dtype=None computes in float64 whatever the input dtype: float32 tensors of grey levels
    (exact in float32) give float64 results identical to those of float64 tensors."""
    rng = np.random.default_rng(13)
    A = rng.integers(0, 256, (2, 48, 48)).astype(np.float64)
    B = rng.integers(0, 256, (2, 48, 48)).astype(np.float64)
    F = np.round((A + B) / 2)
    want = fmt.evaluate(*(torch.from_numpy(x) for x in (A, B, F)))
    got = fmt.evaluate(*(torch.from_numpy(x).float() for x in (A, B, F)))
    for name in fmt.IVIF:
        assert got[name].dtype == torch.float64, name
        assert torch.equal(got[name], want[name]), name


def test_q_mi_uint8_input_on_float_tensors():
    """8-bit images converted to float lose MATLAB's saturating uint8 rule in Q_MI (level 255 gets
    its own bin), as in fm.Q_MI; uint8_input=True restores the value of the uint8 tensors."""
    rng = np.random.default_rng(17)
    A = rng.integers(0, 256, (2, 32, 32), dtype=np.uint8)
    B = rng.integers(0, 256, (2, 32, 32), dtype=np.uint8)
    F = ((A.astype(np.uint16) + B) // 2).astype(np.uint8)
    F[:, :8] = 255
    u8 = [torch.from_numpy(x) for x in (A, B, F)]
    f32 = [x.float() for x in u8]
    as_u8, as_float = fmt.Q_MI(*u8), fmt.Q_MI(*f32)
    assert torch.equal(fmt.Q_MI(*f32, uint8_input=True), as_u8)
    for i in range(2):
        assert close(float(as_u8[i]), fm.Q_MI(A[i], B[i], F[i]))
        assert close(float(as_float[i]), fm.Q_MI(A[i], B[i], F[i], uint8_input=False))
        assert not close(float(as_float[i]), float(as_u8[i]), rtol=1e-6)


def test_errors():
    x = torch.zeros(2, 3, 16, 16)
    with pytest.raises(ValueError):
        fmt.Q_En(x)
    with pytest.raises(KeyError):
        fmt.evaluate(torch.zeros(1, 16, 16), torch.zeros(1, 16, 16), torch.zeros(1, 16, 16), ["Q_FMI"])
    with pytest.raises(ValueError):
        fmt.Q_MI(torch.full((1, 16, 16), 0.5, dtype=torch.float64), torch.zeros(1, 16, 16), torch.zeros(1, 16, 16))


@pytest.mark.parametrize("shape", [(16,), (1, 1, 1, 16, 16)])
def test_rejected_shapes(shape):
    """Anything but (H, W), (N, H, W) or (N, 1, H, W) is refused, for F and for the sources."""
    ok, bad = torch.zeros(1, 16, 16), torch.zeros(shape)
    msg = r"expected \(N, H, W\) or \(N, 1, H, W\)"
    with pytest.raises(ValueError, match=msg):
        fmt.Q_En(bad)
    with pytest.raises(ValueError, match=msg):
        fmt.evaluate(bad, ok, ok, ["Q_SCD"])


def test_vif_small_images_follow_matlab():
    """Below 64 px the last VIF scale is smaller than its 3x3 window: MATLAB's filter2 'valid' is
    then empty. Values from matlab_added/VIF_Sheikh.m in GNU Octave 11.3 (seed 5)."""
    rng = np.random.default_rng(5)
    want = {(48, 40): 0.1975091379444056, (64, 64): 0.2046505394346921, (100, 90): 0.1951528004950741,
            (33, 33): 0.2257259730097765}
    for (h, w), v in want.items():
        A = rng.integers(0, 256, (h, w)).astype(float); B = rng.integers(0, 256, (h, w)).astype(float)
        F = np.round((A + B) / 2)
        got = float(fmt.VIF_Sheikh(*(torch.from_numpy(x) for x in (A, B, F)))[0])
        assert close(got, v, rtol=1e-12), ((h, w), got, v)
