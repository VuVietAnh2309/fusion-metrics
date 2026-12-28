"""Colour images and images of different shapes are refused with a message naming the shapes (#53, #54)."""
import inspect
import re

import numpy as np
import pytest

import fusion_metrics as fm


def _images(seed=0, n=40):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    A = (127 + 100 * np.sin(xx / 5.0) + rng.normal(0, 5, (n, n))).clip(0, 255).astype(np.uint8)
    B = (127 + 100 * np.cos(yy / 7.0) + rng.normal(0, 5, (n, n))).clip(0, 255).astype(np.uint8)
    F = ((A.astype(float) + B) / 2).round().astype(np.uint8)
    return A, B, F


def _call(name, A, B, F):
    fn, src = fm.METRICS[name]
    return fn(A, B, F) if src else fn(F)


def _colour(X, channels=3):
    return np.repeat(X[..., None], channels, axis=2)


@pytest.mark.parametrize("name", list(fm.METRICS))
def test_colour_fused_image_is_refused(name):
    A, B, F = _images()
    with pytest.raises(ValueError, match=re.escape(f"{name}: F has shape (40, 40, 3)")) as err:
        _call(name, A, B, _colour(F))
    assert "2-D grayscale" in str(err.value) and "fm.read_gray(path)" in str(err.value)


@pytest.mark.parametrize("name", [n for n, (_, src) in fm.METRICS.items() if src])
def test_colour_source_is_refused(name):
    A, B, F = _images()
    with pytest.raises(ValueError, match=re.escape(f"{name}: A has shape (40, 40, 4)")):   # RGBA
        _call(name, _colour(A, 4), B, F)


@pytest.mark.parametrize("name", [n for n, (_, src) in fm.METRICS.items() if src and n != "WLC"])
def test_shape_mismatch_names_every_shape(name):
    A, B, F = _images()
    msg = f"{name}: A, B and F must have the same shape, got A (40, 40), B (40, 40), F (40, 32)"
    with pytest.raises(ValueError, match=re.escape(msg)):
        _call(name, A, B, F[:, :32])


def test_checks_leave_valid_results_unchanged():
    A, B, F = _images()
    for X, Y, Z in ((A, B, F), tuple(x.astype(np.float64) for x in (A, B, F))):
        for name, (fn, src) in fm.METRICS.items():
            got = fn(X, Y, Z) if src else fn(Z)
            raw = getattr(fn, "__wrapped__", fn)         # the metric without the decorator
            ref = raw(X, Y, Z) if src else raw(Z)
            assert got == ref or (np.isnan(got) and np.isnan(ref)), name


def test_wrapped_metrics_keep_name_signature_and_module():
    assert fm.Q_ABF.__name__ == "Q_ABF" and fm.Q_ABF.__module__ == "fusion_metrics.info"
    assert "sw" in inspect.signature(fm.Q_S).parameters
    assert list(inspect.signature(fm.Q_En).parameters) == ["F"]


def test_no_reference_metrics_check_only_f():
    A, B, F = _images()
    assert fm.Q_En(F) == fm.evaluate(A, B, F, ["Q_En"])["Q_En"]
    other = np.zeros((7, 9, 3), np.uint8)                # unused sources: neither shape nor colour matter
    assert fm.evaluate(other, None, F, "image", check=False) == fm.evaluate(A, B, F, "image")


def test_evaluate_reports_shapes_once():
    A, B, F = _images()
    with pytest.raises(ValueError, match=re.escape("evaluate: A, B and F must have the same shape, "
                                                   "got A (40, 40), B (32, 40), F (40, 40)")):
        fm.evaluate(A, B[:32], F, "ivif")
    with pytest.raises(ValueError, match=re.escape("evaluate: F has shape (40, 40, 3)")):
        fm.evaluate(A, B, _colour(F), ["Q_En"])


def test_wlc_checks_only_the_infrared_source_and_f():
    A, B, F = _images()
    with pytest.raises(ValueError, match=re.escape("WLC: A and F must have the same shape, got A (40, 40), F (40, 32)")):
        fm.WLC(A, B, F[:, :32])
    with pytest.raises(ValueError, match=re.escape("WLC: B and F must have the same shape, got B (32, 40), F (40, 40)")):
        fm.WLC(A, B[:32], F, ir="B")
    assert fm.WLC(A, B[:32], F) == fm.WLC(A, B, F)                   # ir="A": B is not used
    assert fm.WLC(_colour(A), B, F, ir="B") == fm.WLC(A, B, F, ir="B")
    assert fm.evaluate(A, B[:32], F, ["WLC"]) == {"WLC": fm.WLC(A, B, F)}
