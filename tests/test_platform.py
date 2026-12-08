"""32-bit platforms (WebAssembly / Pyodide, 32-bit Windows): np.intp is int32 there, and np.bincount refuses
an int64 array ("Cannot cast array data from dtype('int64') to dtype('int32') according to the rule 'safe'").
Every histogram therefore goes through _matlab.imhist, which hands np.bincount np.intp values."""
import pathlib
import re

import numpy as np

import fusion_metrics as fm

PKG = pathlib.Path(fm.__file__).parent


def test_bincount_only_called_from_imhist():
    """A direct np.bincount call elsewhere would bring the 32-bit crash back."""
    offenders = [f"{p.name}:{i}" for p in PKG.glob("*.py") for i, line in enumerate(p.read_text().splitlines(), 1)
                 if re.search(r"\bnp\.bincount\(", line) and not (p.name == "_matlab.py")]   # torch.bincount is fine
    assert offenders == []


def test_all_metrics_run_when_intp_is_int32(monkeypatch):
    """Emulate a 32-bit numpy: np.intp is int32 and np.bincount accepts nothing wider."""
    real = np.bincount

    def strict_bincount(x, weights=None, minlength=0):
        x = np.asarray(x)
        if x.dtype != np.int32:
            raise TypeError(f"Cannot cast array data from dtype('{x.dtype}') to dtype('int32') according to the rule 'safe'")
        return real(x, weights, minlength)

    monkeypatch.setattr(np, "intp", np.int32)
    monkeypatch.setattr(np, "bincount", strict_bincount)
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:48, 0:64]
    base = 128 + 60 * np.sin(x / 7) + 40 * np.cos(y / 5)
    A, B, F = ((base + rng.normal(0, s, base.shape)).clip(0, 255).astype(np.uint8) for s in (5, 15, 9))
    out = fm.evaluate(A, B, F, check=False)
    assert len(out) == len(fm.METRICS)
