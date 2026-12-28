"""Tests of the comparison tables (fusion_metrics.table, `fusion-metrics table`)."""
import csv

import numpy as np
import pytest

import fusion_metrics as fm
from fusion_metrics import cli
from fusion_metrics.table import compare, compare_csv, render


def _rows(values, images=("i1", "i2", "i3")):
    """values: {metric: [per-image values]}"""
    return [{"image": im, **{k: float(v[i]) for k, v in values.items()}} for i, im in enumerate(images)]


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


RESULTS = {
    "avg": _rows({"Q_ABF": [0.40, 0.42, 0.44], "Q_CE": [1.0, 1.2, 1.4], "Q_SF": [-0.30, -0.20, -0.10]}),
    "gff": _rows({"Q_ABF": [0.60, 0.66, 0.72], "Q_CE": [0.5, 0.7, 0.9], "Q_SF": [0.05, 0.02, 0.05]}),
    "pca": _rows({"Q_ABF": [0.50, 0.52, 0.54], "Q_CE": [2.0, 2.0, 2.0], "Q_SF": [0.4, 0.4, 0.4]}),
}


def test_mean_std_and_best_follow_direction():
    s = compare(RESULTS)
    assert s["methods"] == ["avg", "gff", "pca"] and s["metrics"] == ["Q_ABF", "Q_CE", "Q_SF"]
    assert s["n_images"] == 3
    assert s["mean"]["gff"]["Q_ABF"] == pytest.approx(0.66)
    assert s["std"]["gff"]["Q_ABF"] == pytest.approx(np.std([0.60, 0.66, 0.72], ddof=1))
    assert s["best"]["Q_ABF"] == ["gff"]          # higher is better
    assert s["best"]["Q_CE"] == ["gff"]           # lower is better
    assert s["best"]["Q_SF"] == ["gff"]           # closest to zero
    for m in s["methods"]:
        assert fm.rank({k: s["mean"][k]["Q_ABF"] for k in s["methods"]}, "Q_ABF")[0] == s["best"]["Q_ABF"][0]


def test_ties_are_all_best_and_mli_has_none():
    r = {"a": _rows({"Q_En": [7, 7, 7], "Q_MLI": [100, 100, 100]}),
         "b": _rows({"Q_En": [7, 7, 7], "Q_MLI": [120, 120, 120]})}
    s = compare(r)
    assert s["best"]["Q_En"] == ["a", "b"]
    assert s["best"]["Q_MLI"] == []


def test_different_images_are_refused():
    r = {"a": _rows({"Q_En": [1, 2, 3]}), "b": _rows({"Q_En": [1, 2]}, images=("i1", "i2"))}
    with pytest.raises(ValueError, match="different images"):
        compare(r)


def test_metric_selection_and_missing_metric():
    assert compare(RESULTS, ["Q_CE"])["metrics"] == ["Q_CE"]
    with pytest.raises(ValueError, match="Q_MI"):
        compare(RESULTS, ["Q_MI"])


def test_render_markdown():
    out = render(compare(RESULTS), "markdown", decimals=2)
    lines = out.splitlines()
    assert lines[0] == "| Method | Q_ABF ↑ | Q_CE ↓ | Q_SF →0 |"
    assert "| gff | **0.66 ± 0.06** | **0.70 ± 0.20** | **0.04 ± 0.02** |" in lines
    assert "over 3 images" in out


def test_render_latex_escapes_and_bolds():
    out = render(compare(RESULTS), "latex", decimals=2, std=False)
    assert r"Q\_ABF $\uparrow$" in out
    assert r"gff & \textbf{0.66} & \textbf{0.70} & \textbf{0.04} \\" in out
    assert out.startswith(r"\begin{tabular}{lccc}")


def test_render_csv_keeps_full_precision():
    out = render(compare(RESULTS), "csv")
    rows = list(csv.DictReader(out.splitlines()))
    assert rows[1]["method"] == "gff" and float(rows[1]["Q_ABF"]) == pytest.approx(0.66, abs=1e-15)
    assert "Q_ABF_std" in rows[1]


def test_cli_table_from_csv_files(tmp_path, capsys):
    paths = [_write(tmp_path / f"{m}.csv", rows) for m, rows in RESULTS.items()]
    assert cli.main(["table", *paths, "--metrics", "Q_ABF", "-d", "3"]) == 0
    out = capsys.readouterr().out
    assert "| gff | **0.660 ± 0.060** |" in out


def test_cli_table_output_file_and_mismatch_error(tmp_path, capsys):
    a = _write(tmp_path / "a.csv", _rows({"Q_En": [1, 2, 3]}))
    b = _write(tmp_path / "b.csv", _rows({"Q_En": [1, 2]}, images=("i1", "i2")))
    with pytest.raises(SystemExit):
        cli.main(["table", a, b])
    assert "different images" in capsys.readouterr().err
    out = tmp_path / "t.tex"
    assert cli.main(["table", a, "-f", "latex", "-o", str(out)]) == 0
    assert out.read_text().startswith(r"\begin{tabular}")


def test_end_to_end_with_dirs_csv(tmp_path, capsys):
    """CSV written by `--dirs --csv` feeds straight into `table`."""
    import cv2
    rng = np.random.default_rng(1)
    for d in ("A", "B", "m1", "m2"):
        (tmp_path / d).mkdir()
    for s in ("x", "y"):
        A = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        B = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "A" / f"{s}.png"), A)
        cv2.imwrite(str(tmp_path / "B" / f"{s}.png"), B)
        cv2.imwrite(str(tmp_path / "m1" / f"{s}.png"), ((A.astype(float) + B) / 2).round().astype(np.uint8))
        cv2.imwrite(str(tmp_path / "m2" / f"{s}.png"), np.maximum(A, B))
    for m in ("m1", "m2"):
        cli.main(["--dirs", str(tmp_path / "A"), str(tmp_path / "B"), str(tmp_path / m),
                  "--metrics", "Q_En", "SF", "--csv", str(tmp_path / f"{m}.csv"), "--json"])
    capsys.readouterr()
    s = compare_csv([str(tmp_path / "m1.csv"), str(tmp_path / "m2.csv")])
    assert s["methods"] == ["m1", "m2"] and s["metrics"] == ["Q_En", "SF"] and s["n_images"] == 2


# ---- malformed CSVs: the error names the file, the line, the image and the column (#43)
def _text(path, text):
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize("cell", ["", "abc"])
def test_cli_table_bad_cell_names_file_line_and_column(tmp_path, capsys, cell):
    a = _text(tmp_path / "a.csv", "image,Q_En,Q_MI\ni1,1,2\ni2,2,3\n")
    b = _text(tmp_path / "b.csv", f"image,Q_En,Q_MI\ni1,1,2\ni2,2,{cell}\n")
    with pytest.raises(SystemExit):
        cli.main(["table", a, b])
    err = capsys.readouterr().err
    assert "b.csv, line 3 (image 'i2'), column 'Q_MI'" in err and "write nan" in err


def test_nan_cell_is_read_as_nan(tmp_path):
    rows = fm.table.read_csv(_text(tmp_path / "n.csv", "image,Q_En\ni1,nan\ni2,2\n"))
    assert np.isnan(rows[0]["Q_En"]) and rows[1]["Q_En"] == 2.0


def test_cli_table_short_and_long_rows(tmp_path, capsys):
    short = _text(tmp_path / "s.csv", "image,Q_En,Q_MI\ni1,1\n")
    long_ = _text(tmp_path / "l.csv", "image,Q_En\ni1,1,9\n")
    for path, msg in ((short, "no value for column 'Q_MI'"), (long_, "more fields than the header")):
        with pytest.raises(SystemExit):
            cli.main(["table", path])
        assert msg in capsys.readouterr().err


def test_cli_table_header_only_and_no_image_column(tmp_path, capsys):
    head = _text(tmp_path / "h.csv", "image,Q_En\n")
    noim = _text(tmp_path / "n.csv", "img,Q_En\ni1,1\n")
    for path, msg in ((head, "header but no rows"), (noim, "expected a CSV with an 'image' column")):
        with pytest.raises(SystemExit):
            cli.main(["table", path])
        assert msg in capsys.readouterr().err


def test_cli_table_duplicate_image_is_named(tmp_path, capsys):
    a = _text(tmp_path / "a.csv", "image,Q_En\ni1,1\ni2,2\n")
    d = _text(tmp_path / "d.csv", "image,Q_En\ni1,1\ni1,2\n")
    with pytest.raises(SystemExit):
        cli.main(["table", a, d])
    assert "'d' lists the same image more than once: ['i1']" in capsys.readouterr().err


def test_cli_table_notes_columns_left_out(tmp_path, capsys):
    a = _text(tmp_path / "a.csv", "image,Q_En,Q_MI\ni1,1,2\ni2,2,3\n")
    b = _text(tmp_path / "b.csv", "image,Q_En\ni1,1.5\ni2,2.5\n")
    assert cli.main(["table", a, b]) == 0
    out, err = capsys.readouterr()
    assert "Q_En" in out and "Q_MI" not in out
    assert "note: left out Q_MI: not in every CSV" in err
    # naming the metrics explicitly: nothing is left out silently, and a missing one is an error
    assert compare_csv([a, b], ["Q_En"])["skipped"] == []
    with pytest.raises(ValueError, match="not in every result set: Q_MI"):
        compare_csv([a, b], ["Q_MI"])


def _one_column_missing(tmp_path):
    a = _text(tmp_path / "a.csv", "image,Q_En,Q_MI\ni1,1,2\ni2,2,3\n")
    b = _text(tmp_path / "b.csv", "image,Q_En\ni1,1.5\ni2,2.5\n")
    return a, b


def test_cli_table_csv_format_keeps_the_note_off_stdout(tmp_path, capsys):
    """`--format csv` prints parseable CSV on stdout; the note about a left-out column goes to stderr."""
    a, b = _one_column_missing(tmp_path)
    assert cli.main(["table", a, b, "--format", "csv"]) == 0
    out, err = capsys.readouterr()
    rows = list(csv.reader(out.splitlines()))
    assert rows[0] == ["method", "Q_En", "Q_En_std"]
    assert [r[0] for r in rows[1:]] == ["a", "b"]
    assert float(rows[1][1]) == 1.5 and float(rows[2][1]) == 2.0
    assert float(rows[1][2]) == pytest.approx(np.std([1, 2], ddof=1))
    assert err.strip() == "note: left out Q_MI: not in every CSV"
    assert cli.main(["table", a, b, "-f", "csv", "--no-std"]) == 0
    assert capsys.readouterr().out == "method,Q_En\na,1.5\nb,2.0\n"


def test_cli_table_latex_file_gets_the_table_and_stderr_the_note(tmp_path, capsys):
    """`--format latex --output FILE`: nothing on stdout, the note on stderr and not in the .tex."""
    a, b = _one_column_missing(tmp_path)
    tex = tmp_path / "t.tex"
    assert cli.main(["table", a, b, "--format", "latex", "--output", str(tex)]) == 0
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == "note: left out Q_MI: not in every CSV"
    text = tex.read_text(encoding="utf-8")
    assert r"a & 1.5000 $\pm$ 0.7071 \\" in text
    assert r"b & \textbf{2.0000 $\pm$ 0.7071} \\" in text
    assert "note" not in text and "MI" not in text


def test_same_images_in_another_order_are_accepted(tmp_path):
    a = _text(tmp_path / "a.csv", "image,Q_En\ni1,1\ni2,2\n")
    b = _text(tmp_path / "b.csv", "image,Q_En\ni2,4\ni1,3\n")
    s = compare_csv([a, b])
    assert s["n_images"] == 2 and s["mean"]["b"]["Q_En"] == 3.5 and s["best"]["Q_En"] == ["b"]


def test_example_compare_methods_runs():
    """examples/compare_methods.py, demo mode: folders -> evaluate_dirs -> CSVs -> table."""
    import os
    import subprocess
    import sys
    script = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "compare_methods.py")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, check=True).stdout
    assert out.startswith("| Method | Q_En ↑ | Q_MI ↑ | Q_ABF ↑ | VIF_Sheikh ↑ |")
    assert "Mean ± sample std over 4 images" in out and "best Q_ABF:" in out
