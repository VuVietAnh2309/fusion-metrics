# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Command-line interface.

Score one fused image:
    fusion-metrics A.png B.png fused.png [--preset feature | --metrics Q_ABF Q_MI] [--json]

Score a whole method (files matched by name across three folders) and write a CSV; the summary
gives mean ± sample standard deviation over the images:
    fusion-metrics --dirs srcA/ srcB/ fused/ --preset all --csv results.csv --jobs 4

Compare methods (one such CSV per method, named after the file) in a markdown / LaTeX / CSV table:
    fusion-metrics table avg.csv gff.csv ours.csv --format latex
"""
import argparse
import csv
import json
import sys

import numpy as np

from . import METRICS, PRESETS, __version__, evaluate, evaluate_dirs, read_gray, read_gray_cv


def _parser():
    p = argparse.ArgumentParser(prog="fusion-metrics",
                                description="Objective quality metrics for image fusion (MATLAB-faithful).",
                                epilog="Compare methods from their --csv files: fusion-metrics table A.csv B.csv "
                                       "[--format markdown|latex|csv]  (see: fusion-metrics table -h)")
    p.add_argument("images", nargs="*", metavar="IMG", help="source A, source B and fused image")
    p.add_argument("--dirs", nargs=3, metavar=("DIR_A", "DIR_B", "DIR_F"),
                   help="score every fused image in DIR_F against same-named files in DIR_A / DIR_B")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--preset", choices=sorted(PRESETS), help="metric group (default: all)")
    g.add_argument("--metrics", nargs="+", choices=list(METRICS), metavar="NAME", help="explicit metric list")
    p.add_argument("--reader", choices=["matlab", "cv"], default="matlab",
                   help="gray conversion: MATLAB rgb2gray (default) or OpenCV")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.add_argument("--csv", metavar="FILE", help="with --dirs: write per-image scores to FILE")
    p.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                   help="with --dirs: score N images in parallel (0 = one per CPU core; same results)")
    p.add_argument("--list", action="store_true", help="list metrics and presets, then exit")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["table"]:
        from .table import main as table_main
        return table_main(argv[1:])
    args = _parser().parse_args(argv)
    if args.list:
        print("metrics:", " ".join(METRICS))
        for k, v in PRESETS.items():
            print(f"preset {k:12s}", " ".join(v))
        return 0
    names = args.metrics or PRESETS[args.preset or "all"]
    read = read_gray if args.reader == "matlab" else read_gray_cv

    if args.dirs:
        try:
            rows = evaluate_dirs(*args.dirs, names, reader=read, jobs=args.jobs,
                                 progress=lambda i, n, s: print(f"\r[{i}/{n}] {s}", end="", file=sys.stderr))
        except FileNotFoundError as e:
            _parser().error(str(e))
        print(file=sys.stderr)
        if args.csv:
            with open(args.csv, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["image", *names])
                w.writeheader()
                w.writerows(rows)
        mean = {n: float(np.mean([r[n] for r in rows])) for n in names}
        std = {n: float(np.std([r[n] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for n in names}
        result = {"n_images": len(rows), "mean": mean, "std": std}
    elif len(args.images) == 3:
        result = evaluate(*(read(p) for p in args.images), names)
    else:
        _parser().error("give three images (A B fused) or --dirs DIR_A DIR_B DIR_F")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if "n_images" in result:
            print(f"mean ± std (sample) over {result['n_images']} images")
            for k, v in result["mean"].items():
                print(f"{k:12s} {v:.6f} ± {result['std'][k]:.6f}")
        else:
            for k, v in result.items():
                print(f"{k:12s} {v:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
