"""Behavioural tests of the public API (numerical agreement with MATLAB is in verify/selftest.py)."""
import warnings

import numpy as np
import pytest

import fusion_metrics as fm


def _images(seed=0, n=64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    A = (127 + 100 * np.sin(xx / 5.0) + rng.normal(0, 5, (n, n))).clip(0, 255).astype(np.uint8)
    B = (127 + 100 * np.cos(yy / 7.0) + rng.normal(0, 5, (n, n))).clip(0, 255).astype(np.uint8)
    F = ((A.astype(float) + B) / 2).round().astype(np.uint8)
    return A, B, F


def test_presets_reference_known_metrics():
    for name, metrics in fm.PRESETS.items():
        assert metrics, name
        assert set(metrics) <= set(fm.METRICS), name


def test_ivif_preset_is_finite():
    A, B, F = _images()
    with warnings.catch_warnings():
        warnings.simplefilter("error", fm.ScaleMismatchWarning)
        out = fm.evaluate(A, B, F, "ivif")
    assert list(out) == fm.PRESETS["ivif"]
    assert all(np.isfinite(v) for v in out.values())


def test_mixed_range_warns_and_collapses_qabf():
    A, B, F = _images()
    good = fm.Q_ABF(A, B, F)
    with pytest.warns(fm.ScaleMismatchWarning, match="F"):
        bad = fm.evaluate(A, B, F / 255.0, ["Q_ABF"])["Q_ABF"]
    assert bad < 0.1 * good          # the silent failure the warning is there for


def test_all_normalised_warns():
    A, B, F = (x / 255.0 for x in _images())
    with pytest.warns(fm.ScaleMismatchWarning, match="all images"):
        fm.evaluate(A, B, F, ["Q_En"])


def test_check_can_be_disabled():
    A, B, F = _images()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fm.evaluate(A, B, F / 255.0, ["Q_En"], check=False)


def test_check_range_ok():
    assert fm.check_range(*_images())


def test_fused_equal_to_source():
    A, B, _ = _images()
    # identical inputs: SSIM-type metrics are 1, entropy is unchanged
    assert fm.MS_SSIM(A, A, A) == pytest.approx(1.0)
    assert fm.Q_En(A) == pytest.approx(fm.Q_En(A.astype(np.float64)))


def test_unknown_metric_raises():
    A, B, F = _images()
    with pytest.raises(KeyError):
        fm.evaluate(A, B, F, ["NOT_A_METRIC"])


def test_direction_covers_every_metric_and_matches_docs():
    import importlib.util, os
    assert set(fm.DIRECTION) == set(fm.METRICS)
    assert set(fm.DIRECTION.values()) <= {"higher", "lower", "zero", None}
    spec = importlib.util.spec_from_file_location(
        "make_api", os.path.join(os.path.dirname(__file__), "..", "docs", "make_api.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, (_, rng_, _) in mod.INFO.items():      # the prose in docs/API.md must agree
        assert ("lower = better" in rng_) == (fm.DIRECTION[name] == "lower"), name


def test_rank():
    assert fm.rank({"avg": 0.41, "gff": 0.66, "pca": 0.52}, "Q_ABF") == ["gff", "pca", "avg"]
    assert fm.rank({"avg": 0.9, "gff": 0.4, "bad": float("nan")}, "Q_CV") == ["gff", "avg", "bad"]
    assert fm.rank({"over": 0.3, "under": -0.1}, "Q_SF") == ["under", "over"]
    with pytest.raises(ValueError):
        fm.rank({"a": 0.5}, "Q_MLI")


def _ir_scene(n=96, seed=3):
    """A dark infrared frame with three hot targets, and a textured visible frame."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    ir = 40 + rng.normal(0, 4, (n, n))
    for cy, cx in ((20, 25), (60, 70), (75, 20)):
        ir += 180 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0)
    vis = 120 + 60 * np.sin(xx / 6.0) * np.cos(yy / 9.0) + rng.normal(0, 3, (n, n))
    return ir.clip(0, 255).round().astype(np.uint8), vis.clip(0, 255).round().astype(np.uint8)


def test_wlc_properties():
    ir, vis = _ir_scene()
    assert "WLC" in fm.EXPERIMENTAL and fm.DIRECTION["WLC"] == "higher"
    keep = fm.WLC(ir, vis, ir)                     # F = the infrared image: targets stand out
    avg = fm.WLC(ir, vis, ((ir.astype(float) + vis) / 2).round().astype(np.uint8))
    assert keep > avg > 0                          # averaging with the visible frame dilutes the targets
    inv = fm.WLC(ir, vis, 255 - ir)                # targets darker than their ring
    assert inv < 0
    F = ir.astype(float)
    assert abs(fm.WLC(ir, vis, 0.5 * F) - fm.WLC(ir, vis, F)) < 1e-6   # ratio: scale-free up to eps
    assert fm.WLC(ir, vis, F, ir="A") == fm.WLC(vis, ir, F, ir="B")


def test_wlc_edge_cases():
    flat = np.full((32, 32), 90, np.uint8)
    assert np.isnan(fm.WLC(flat, flat, flat))      # every pixel is a target: no background ring
    with pytest.raises(ValueError):
        fm.WLC(flat, flat, flat, ir="C")
    with pytest.raises(ValueError):
        fm.WLC(flat, flat, flat[:16])


def test_wlc_percentile_is_matlab_prctile():
    from fusion_metrics.contrast import _prctile
    x = np.random.default_rng(0).integers(0, 256, 1001).astype(float)
    assert _prctile(x, 98) == pytest.approx(np.percentile(x, 98, method="hazen"))
    assert _prctile([1.0, 2.0], 98) == 2.0         # beyond the last point: the maximum, as MATLAB
    assert _prctile([5.0, 1.0, 3.0, 2.0], 50) == 2.5


def _wlc_by_hand(I, F, thr, radius=2, eps=1e-6):
    """WLC from its definition with plain loops, independent of contrast.py: targets are I >= thr, the ring is every
    non-target pixel within a (2*radius+1)^2 square of a target (no pixels outside the image)."""
    I, F = np.asarray(I, float), np.asarray(F, float)
    obj = I >= thr
    ys, xs = np.nonzero(obj)
    ring = np.zeros_like(obj)
    for y in range(I.shape[0]):
        for x in range(I.shape[1]):
            ring[y, x] = not obj[y, x] and bool(np.any((abs(ys - y) <= radius) & (abs(xs - x) <= radius)))
    if not ring.any():
        return float("nan")
    mu_obj, mu_bg = F[obj].mean(), F[ring].mean()
    return (mu_obj - mu_bg) / (mu_bg + eps)


def test_wlc_targets_ring_and_epsilon_follow_the_definition():
    rng = np.random.default_rng(7)
    ir = rng.integers(10, 40, (12, 12)).astype(np.uint8)
    ir[0, 0], ir[6, 7], ir[11, 5] = 250, 240, 230       # 3 of 144 pixels: a corner, the middle, the bottom edge
    vis = rng.integers(0, 256, ir.shape).astype(np.uint8)
    F = rng.integers(0, 256, ir.shape).astype(np.uint8)
    # the 98th percentile falls between the background (< 40) and the hottest three, so any threshold in (39, 230]
    # selects the same targets; the ring around the corner and edge targets is cut by the image border
    expected = _wlc_by_hand(ir, F, thr=100)
    assert fm.WLC(ir, vis, F) == pytest.approx(expected, rel=1e-12)
    assert fm.WLC(ir, vis, F) != pytest.approx(_wlc_by_hand(ir, F, thr=100, radius=1), rel=1e-6)   # 5x5, not 3x3
    # eps = 1e-6 in the denominator: a ring of zeros gives mean(F on targets) / 1e-6
    F0 = np.where(ir >= 100, 50, 0).astype(np.uint8)
    assert fm.WLC(ir, vis, F0) == pytest.approx(50 / 1e-6, rel=1e-12)
    assert fm.WLC(ir, vis, F0, eps=1.0) == pytest.approx(50.0, rel=1e-12)


def test_wlc_threshold_is_the_inclusive_matlab_98th_percentile():
    rng = np.random.default_rng(1)
    F = rng.integers(0, 256, (10, 11)).astype(np.uint8)
    # ties: 4 of 100 pixels share the top value, so prctile(I, 98) equals it and ">=" makes all four targets
    ir = np.full((10, 10), 10, np.uint8)
    ir[[2, 2, 7, 7], [2, 7, 2, 7]] = 200
    assert fm.WLC(ir, ir, F[:, :10]) == pytest.approx(_wlc_by_hand(ir, F[:, :10], thr=200), rel=1e-12)
    # interpolation: 110 distinct levels. MATLAB prctile puts the 98th percentile at rank 0.98 * 110 + 0.5 = 108.3,
    # i.e. 107.3, so the targets are the top 2 levels; NumPy's default (linear) percentile, 106.82, would take 3
    ir = rng.permutation(110).reshape(10, 11).astype(np.uint8)
    assert np.percentile(ir, 98) == pytest.approx(106.82)
    assert fm.WLC(ir, ir, F) == pytest.approx(_wlc_by_hand(ir, F, thr=107.3), rel=1e-12)
    assert _wlc_by_hand(ir, F, thr=107.3) != pytest.approx(_wlc_by_hand(ir, F, thr=106.82), rel=1e-6)


def test_wlc_nan_when_the_threshold_reaches_the_background():
    F = np.random.default_rng(2).integers(0, 256, (10, 10)).astype(np.uint8)
    one = np.full((10, 10), 30, np.uint8)
    one[4, 4] = 220
    # 99 of 100 pixels at 30: the 98th percentile is 30, every pixel is a target and there is no ring (as in WLC.m).
    # The NaN is returned on purpose, not produced by averaging an empty ring ("Mean of empty slice")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(fm.WLC(one, one, F))
    two = one.copy()
    two[8, 1] = 220
    # 2 of 100 hot pixels: the percentile is 30 + 0.5 * (220 - 30) = 125 and only the two hot pixels are targets
    assert fm.WLC(two, one, F) == pytest.approx(_wlc_by_hand(two, F, thr=125), rel=1e-12)
    assert np.isnan(fm.WLC(one, two, F)) and np.isfinite(fm.WLC(one, two, F, ir="B"))   # only the infrared source


def test_wlc_reads_only_the_infrared_source():
    ir, vis = _ir_scene()
    F = ((ir.astype(float) + vis) / 2).round().astype(np.uint8)
    zeros = np.zeros_like(vis)
    assert fm.WLC(ir, vis, F) == fm.WLC(ir, zeros, F) == fm.WLC(ir, 255 - vis, F)
    assert fm.WLC(vis, ir, F, ir="B") == fm.WLC(zeros, ir, F, ir="B") == fm.WLC(ir, vis, F)
    assert fm.WLC(vis, ir, F) != pytest.approx(fm.WLC(ir, vis, F))   # not symmetric: the infrared image must be named
    # evaluate() and the CLI have no ir option: they always treat A as the infrared source
    assert fm.evaluate(ir, vis, F, ["WLC"])["WLC"] == fm.WLC(ir, vis, F)
    assert fm.evaluate(vis, ir, F, ["WLC"])["WLC"] == fm.WLC(vis, ir, F)
    for bad in ("a", "b", "IR", None):
        with pytest.raises(ValueError):
            fm.WLC(ir, vis, F, ir=bad)
