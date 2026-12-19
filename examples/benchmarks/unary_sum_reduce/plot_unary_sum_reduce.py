#!/usr/bin/env python3
"""Plot per-call unary_sum_reduce timings from one or more benchmark CSV files."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


METHODS = {
    "cub": ("CUB", "C0"),
    "cuda_manual": ("CUDA manual", "C1"),
    "raja": ("RAJA", "C2"),
    "hip_manual": ("HIP manual", "C2"),
    "host": ("Host", "C3"),
}


def read_samples(path):
    samples = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"N", "method", "trial", "elapsed_ms", "result"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: expected CSV columns {', '.join(sorted(required))}")
        for row in reader:
            method = row["method"]
            if method not in METHODS:
                continue
            n = int(row["N"])
            elapsed_ms = float(row["elapsed_ms"])
            if n > 0 and math.isfinite(elapsed_ms) and elapsed_ms > 0:
                samples[method][n].append(elapsed_ms)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_files", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()

    output = args.output or (
        args.csv_files[0].with_suffix(".png")
        if len(args.csv_files) == 1
        else Path(__file__).resolve().parent / "results" / "unary_sum_reduce_comparison.png"
    )

    fig, ax = plt.subplots()
    plotted = False
    line_styles = ("-", "--", ":", "-.")
    for file_index, path in enumerate(args.csv_files):
        samples = read_samples(path)
        for method, (method_label, color) in METHODS.items():
            if not samples[method]:
                continue
            sizes = sorted(samples[method])
            times = [median(samples[method][n]) for n in sizes]
            label = method_label if len(args.csv_files) == 1 else f"{path.stem}: {method_label}"
            ax.plot(
                sizes,
                times,
                marker="o",
                color=color,
                linestyle=line_styles[file_index % len(line_styles)],
                label=label,
            )
            plotted = True

    if not plotted:
        parser.error("No positive timing samples found")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Vector length N")
    ax.set_ylabel("Median time per call (ms)")
    ax.set_title("unary_sum_reduce runtime")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Plot written to {output}")


if __name__ == "__main__":
    main()
