# fusion-metrics — Copyright (c) 2026 Vu Viet Anh (Vũ Việt Anh) <vietanhresearcher@gmail.com>
# MIT License (third-party-derived metrics: see NOTICE). https://github.com/VuVietAnh2309/fusion-metrics
"""Comparison tables: several methods × several metrics, mean ± sample std, best value in bold.

The input is what `evaluate_dirs()` returns (or the CSV `fusion-metrics --dirs ... --csv` writes),
one per method. Methods are only comparable on the same images, so `compare()` refuses result sets
whose image lists differ.

    >>> rows = {"avg": fm.evaluate_dirs("A", "B", "avg", "ivif"),
    ...         "gff": fm.evaluate_dirs("A", "B", "gff", "ivif")}
    >>> print(fm.table.render(fm.table.compare(rows), "markdown"))
"""
import csv
import math
import os

import numpy as np

FORMATS = ("markdown", "latex", "csv")
_ARROW = {"higher": "↑", "lower": "↓", "zero": "→0", None: ""}
_ARROW_TEX = {"higher": r"$\uparrow$", "lower": r"$\downarrow$", "zero": r"$\to 0$", None: ""}


def read_csv(path):
    """Read a per-image CSV written by `fusion-metrics --dirs ... --csv` into evaluate_dirs() rows.

    Raises ValueError naming the file, line, image and column when a cell is empty or not a number
    (write `nan` for a missing score), and when the file has no 'image' column or no rows.
    """
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "image" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a CSV with an 'image' column and one column per metric")
        rows = []
        for r in reader:
            where = f"{path}, line {reader.line_num} (image '{r['image']}')"
            if None in r:
                raise ValueError(f"{where}: more fields than the header has columns")
            row = {"image": r["image"]}
            for k, v in r.items():
                if k == "image":
                    continue
                if v is None:
                    raise ValueError(f"{where}: no value for column '{k}'")
                try:
                    row[k] = float(v)
                except ValueError:
                    raise ValueError(f"{where}, column '{k}': {v!r} is not a number "
                                     "(write nan for a missing score)") from None
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: the CSV has a header but no rows")
    return rows


def compare(results, names=None):
    """Summarise {method: rows} into a comparison.

    rows are evaluate_dirs() dicts ({"image": stem, metric: value}). names: metrics to keep, in
    order (default: those present in every method, in the first method's column order).
    Returns {"methods", "metrics", "n_images", "mean", "std", "best", "skipped"} where mean/std are
    {method: {metric: float}}, best is {metric: [methods]} (ties all count; empty for Q_MLI) and
    skipped lists the metrics left out by default because some method lacks them.
    Raises ValueError when the methods were scored on different images or one lists an image twice.
    """
    from . import DIRECTION, METRICS

    if not results:
        raise ValueError("no methods to compare")
    methods = list(results)
    images = {m: [r["image"] for r in rows] for m, rows in results.items()}
    for m, ims in images.items():
        dups = sorted({i for i in ims if ims.count(i) > 1})
        if dups:
            raise ValueError(f"'{m}' lists the same image more than once: {dups[:3]}")
    ref = methods[0]
    for m in methods[1:]:
        if sorted(images[m]) != sorted(images[ref]):
            only_ref = sorted(set(images[ref]) - set(images[m]))[:3]
            only_m = sorted(set(images[m]) - set(images[ref]))[:3]
            raise ValueError(f"'{m}' and '{ref}' were scored on different images "
                             f"({len(images[m])} vs {len(images[ref])}; e.g. only in {ref}: {only_ref}, "
                             f"only in {m}: {only_m}). Compare methods on the same test set.")
    if not images[ref]:
        raise ValueError(f"'{ref}' has no images")

    common = [k for k in results[ref][0] if k != "image" and all(k in results[m][0] for m in methods)]
    seen = [k for m in methods for k in results[m][0] if k != "image"]
    skipped = [k for k in dict.fromkeys(seen) if k not in common] if not names else []
    names = list(names) if names else common
    missing = [n for n in names if n not in common]
    if missing:
        raise ValueError(f"metric(s) not in every result set: {', '.join(missing)}")

    mean, std = {}, {}
    for m in methods:
        mean[m] = {n: float(np.mean([r[n] for r in results[m]])) for n in names}
        std[m] = {n: float(np.std([r[n] for r in results[m]], ddof=1)) if len(results[m]) > 1 else 0.0
                  for n in names}

    best = {}
    for n in names:
        d = DIRECTION.get(n, "higher") if n in METRICS else "higher"
        vals = {m: mean[m][n] for m in methods if not math.isnan(mean[m][n])}
        if d is None or not vals:
            best[n] = []
            continue
        key = {"higher": lambda v: -v, "lower": lambda v: v, "zero": abs}[d]
        top = min(key(v) for v in vals.values())
        best[n] = [m for m, v in vals.items() if key(v) == top]
    return {"methods": methods, "metrics": names, "n_images": len(images[ref]),
            "mean": mean, "std": std, "best": best, "skipped": skipped}


def compare_csv(paths, names=None):
    """compare() over CSV files; each file is one method, named after the file stem."""
    results = {}
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in results:
            raise ValueError(f"two files are named '{stem}'; rename one so the methods can be told apart")
        results[stem] = read_csv(p)
    return compare(results, names)


def render(summary, fmt="markdown", decimals=4, std=True):
    """Format a compare() summary as a markdown table, a LaTeX tabular or CSV text."""
    from . import DIRECTION

    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    methods, names = summary["methods"], summary["metrics"]

    def cell(m, n, bold, esc_pm):
        v = f"{summary['mean'][m][n]:.{decimals}f}"
        if std:
            v += f" {esc_pm} {summary['std'][m][n]:.{decimals}f}"
        if m in summary["best"][n]:
            v = bold(v)
        return v

    if fmt == "csv":
        lines = [",".join(["method"] + [c for n in names for c in ((n, f"{n}_std") if std else (n,))])]
        for m in methods:
            vals = []
            for n in names:
                vals.append(repr(summary["mean"][m][n]))
                if std:
                    vals.append(repr(summary["std"][m][n]))
            lines.append(",".join([_csv_field(m)] + vals))
        return "\n".join(lines) + "\n"

    if fmt == "markdown":
        head = ["Method"] + [f"{n} {_ARROW[DIRECTION.get(n, 'higher')]}".rstrip() for n in names]
        lines = ["| " + " | ".join(head) + " |", "|" + "|".join([":--"] + ["--:"] * len(names)) + "|"]
        for m in methods:
            lines.append("| " + " | ".join([m] + [cell(m, n, lambda s: f"**{s}**", "±") for n in names]) + " |")
        lines.append("")
        lines.append(f"Mean ± sample std over {summary['n_images']} images; best in bold."
                     if std else f"Mean over {summary['n_images']} images; best in bold.")
        return "\n".join(lines) + "\n"

    # latex
    def tex(s):
        return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
    head = ["Method"] + [f"{tex(n)} {_ARROW_TEX[DIRECTION.get(n, 'higher')]}".rstrip() for n in names]
    lines = [r"\begin{tabular}{l" + "c" * len(names) + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for m in methods:
        lines.append(" & ".join([tex(m)] + [cell(m, n, lambda s: rf"\textbf{{{s}}}", r"$\pm$") for n in names])
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% mean{' ± sample std' if std else ''} over {summary['n_images']} images; needs \\usepackage{{booktabs}}"]
    return "\n".join(lines) + "\n"


def _csv_field(s):
    return f'"{s}"' if any(c in s for c in ',"\n') else s


def main(argv=None):
    """`fusion-metrics table`: build a comparison table from per-method CSV files."""
    import argparse
    import sys

    p = argparse.ArgumentParser(
        prog="fusion-metrics table",
        description="Compare methods: one CSV per method (from `fusion-metrics --dirs ... --csv`), "
                    "named after the file. Prints mean ± sample std per metric with the best value in bold.")
    p.add_argument("csvs", nargs="+", metavar="CSV", help="per-image score files, one per method")
    p.add_argument("-f", "--format", choices=FORMATS, default="markdown")
    p.add_argument("--metrics", nargs="+", metavar="NAME", help="columns to keep, in this order")
    p.add_argument("-d", "--decimals", type=int, default=4)
    p.add_argument("--no-std", action="store_true", help="print the mean only")
    p.add_argument("-o", "--output", metavar="FILE", help="write the table to FILE instead of stdout")
    args = p.parse_args(argv)
    try:
        summary = compare_csv(args.csvs, args.metrics)
    except (ValueError, OSError) as e:
        p.error(str(e))
    if summary["skipped"]:
        print(f"note: left out {', '.join(summary['skipped'])}: not in every CSV", file=sys.stderr)
    text = render(summary, args.format, args.decimals, std=not args.no_std)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    return 0
