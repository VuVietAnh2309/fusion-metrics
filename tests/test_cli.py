"""Tests of the command-line interface (fusion_metrics.cli)."""
import csv
import json

import cv2
import numpy as np
import pytest

from fusion_metrics import cli


def _write_set(root, stems, seed=0, n=48):
    rng = np.random.default_rng(seed)
    dirs = [root / d for d in ("A", "B", "F")]
    for d in dirs:
        d.mkdir()
    for s in stems:
        A = rng.integers(0, 256, (n, n), dtype=np.uint8)
        B = rng.integers(0, 256, (n, n), dtype=np.uint8)
        F = ((A.astype(float) + B) / 2).round().astype(np.uint8)
        for d, img in zip(dirs, (A, B, F)):
            cv2.imwrite(str(d / f"{s}.png"), img)
    return [str(d) for d in dirs]


def test_single_triple_json(tmp_path, capsys):
    a, b, f = _write_set(tmp_path, ["x"])
    assert cli.main([f"{a}/x.png", f"{b}/x.png", f"{f}/x.png", "--metrics", "Q_En", "Q_CC", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"Q_En", "Q_CC"}
    assert all(np.isfinite(v) for v in out.values())


def test_dirs_mean_std_and_csv(tmp_path, capsys):
    a, b, f = _write_set(tmp_path, ["img1", "img2", "img3"])
    csv_path = tmp_path / "scores.csv"
    assert cli.main(["--dirs", a, b, f, "--metrics", "Q_En", "Q_AG", "--csv", str(csv_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_images"] == 3
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    assert [r["image"] for r in rows] == ["img1", "img2", "img3"]
    en = np.array([float(r["Q_En"]) for r in rows])
    assert out["mean"]["Q_En"] == pytest.approx(en.mean())
    assert out["std"]["Q_En"] == pytest.approx(en.std(ddof=1))


def test_dirs_table_output(tmp_path, capsys):
    a, b, f = _write_set(tmp_path, ["img1", "img2"])
    assert cli.main(["--dirs", a, b, f, "--metrics", "Q_En"]) == 0
    out = capsys.readouterr().out
    assert "over 2 images" in out and "±" in out


def test_dirs_single_image_std_is_zero(tmp_path, capsys):
    a, b, f = _write_set(tmp_path, ["only"])
    cli.main(["--dirs", a, b, f, "--metrics", "Q_En", "--json"])
    assert json.loads(capsys.readouterr().out)["std"]["Q_En"] == 0.0


def test_dirs_empty_folder_errors(tmp_path):
    a, b, f = _write_set(tmp_path, [])
    with pytest.raises(SystemExit) as e:
        cli.main(["--dirs", a, b, f])
    assert e.value.code == 2


def test_list(capsys):
    assert cli.main(["--list"]) == 0
    assert "preset all" in capsys.readouterr().out


def test_dirs_parallel_matches_serial(tmp_path, capsys):
    a, b, f = _write_set(tmp_path, ["p1", "p2", "p3", "p4"])
    s1, s2 = tmp_path / "serial.csv", tmp_path / "parallel.csv"
    assert cli.main(["--dirs", a, b, f, "--metrics", "Q_H", "Q_Y", "Q_ABF", "--csv", str(s1), "--json"]) == 0
    assert cli.main(["--dirs", a, b, f, "--metrics", "Q_H", "Q_Y", "Q_ABF", "--csv", str(s2), "--json", "--jobs", "2"]) == 0
    assert s1.read_text() == s2.read_text()            # same rows, same order, same digits


def test_evaluate_dirs_api(tmp_path):
    import fusion_metrics as fm
    a, b, f = _write_set(tmp_path, ["q2", "q1"])
    seen = []
    rows = fm.evaluate_dirs(a, b, f, ["Q_En"], jobs=0, progress=lambda i, n, s: seen.append((i, n)))
    assert [r["image"] for r in rows] == ["q1", "q2"]
    assert seen == [(1, 2), (2, 2)]
