# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Compare fusion methods in one table, from their per-image CSV files.

    python examples/compare_methods.py avg.csv gff.csv ours.csv [--latex]
    python examples/compare_methods.py                # demo: two methods on synthetic images

Each CSV is what `fusion-metrics --dirs SRC_A SRC_B FUSED --csv METHOD.csv` writes; the file name
becomes the method name. `table.compare_csv` refuses methods scored on different images, so a table
never mixes test sets. The same thing from the shell:

    fusion-metrics table avg.csv gff.csv ours.csv -f latex -o table.tex

With no arguments the script makes four random source pairs, fuses them by averaging and by the
pixel-wise maximum, scores both with `evaluate_dirs`, writes the two CSVs and prints the table.
The demo images are noise, so its numbers say nothing about real fusion methods.
"""
import csv
import os
import sys
import tempfile

import cv2
import numpy as np

import fusion_metrics as fm

METRICS = ["Q_En", "Q_MI", "Q_ABF", "VIF_Sheikh"]


def write_csv(path, rows):
    """The same per-image CSV that `fusion-metrics --dirs ... --csv` writes."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def demo(folder):
    """Score two simple fusion rules on four random pairs; return their CSV paths."""
    rng = np.random.default_rng(0)
    dirs = {d: os.path.join(folder, d) for d in ("A", "B", "avg", "max")}
    for d in dirs.values():
        os.makedirs(d)
    for i in range(4):
        A = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        B = cv2.GaussianBlur(rng.integers(0, 256, (64, 64), dtype=np.uint8), (5, 5), 0)
        name = f"pair{i}.png"
        cv2.imwrite(os.path.join(dirs["A"], name), A)
        cv2.imwrite(os.path.join(dirs["B"], name), B)
        cv2.imwrite(os.path.join(dirs["avg"], name), ((A.astype(float) + B) / 2).round().astype(np.uint8))
        cv2.imwrite(os.path.join(dirs["max"], name), np.maximum(A, B))
    paths = []
    for method in ("avg", "max"):
        rows = fm.evaluate_dirs(dirs["A"], dirs["B"], dirs[method], METRICS)
        path = os.path.join(folder, f"{method}.csv")
        write_csv(path, rows)
        paths.append(path)
    return paths


def main(argv):
    fmt = "latex" if "--latex" in argv else "markdown"
    paths = [a for a in argv if a != "--latex"]
    with tempfile.TemporaryDirectory() as tmp:
        if not paths:
            paths = demo(tmp)
        summary = fm.table.compare_csv(paths)
        if summary["skipped"]:
            print(f"left out (not in every CSV): {', '.join(summary['skipped'])}", file=sys.stderr)
        print(fm.table.render(summary, fmt, decimals=3), end="")
        for name in summary["metrics"]:
            print(f"best {name}: {', '.join(summary['best'][name]) or '(no direction)'}")


if __name__ == "__main__":
    main(sys.argv[1:])
