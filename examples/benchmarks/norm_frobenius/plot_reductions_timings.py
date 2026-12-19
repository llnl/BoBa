#!/usr/bin/env python3
"""Plot timings from the CSV emitted by benchmark_norm_frobenius."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def read_timings(csv_path):
    values = defaultdict(lambda: defaultdict(list))
    backends = set()

    with csv_path.open(newline="", encoding="utf-8") as timing_file:
        for row in csv.DictReader(timing_file):
            n = int(row["N"])
            backends.add(row["sum_reduce_backend"])
            for column in (
                "sum_reduce_ms",
                "cuda_manual_ms",
                "cub_transform_sum_ms",
                "host_ms",
            ):
                text = row.get(column, "")
                if not text:
                    continue
                milliseconds = float(text)
                if math.isfinite(milliseconds) and milliseconds > 0.0:
                    values[column][n].append(milliseconds)

    return values, backends


def main():
    """Plot backend-labelled reduction timings from the selected CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_file",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "norm_frobenius_timings.csv",
        help="timing CSV (default: this benchmark's results/norm_frobenius_timings.csv)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="plot filename (default: same path as the CSV with a .png suffix)",
    )
    args = parser.parse_args()

    if not args.csv_file.is_file():
        parser.error(f"timing CSV not found: {args.csv_file}")

    values, backends = read_timings(args.csv_file)
    output_path = args.output or args.csv_file.with_suffix(".png")
    sum_reduce_label = (
        "CUDA manual transform + sum"
        if backends == {"CUDA_manual"}
        else "HIP manual transform + sum"
        if backends == {"HIP_manual"}
        else "CPU transform + sum"
        if backends == {"CPU"}
        else "RAJA sum_reduce"
        if backends == {"RAJA"}
        else "Kokkos sum_reduce"
        if backends == {"Kokkos"}
        else "BoBa fallback sum_reduce"
        if backends == {"BoBa_fallback"}
        else "sum_reduce"
    )

    series = (
        ("sum_reduce_ms", sum_reduce_label),
        ("cuda_manual_ms", "CUDA manual"),
        ("cub_transform_sum_ms", "CUB transform + sum"),
        ("host_ms", "Host"),
    )

    fig, ax = plt.subplots()
    plotted = False
    for column, label in series:
        points = values[column]
        if not points:
            continue
        sizes = sorted(points)
        means = [sum(points[n]) / len(points[n]) for n in sizes]
        ax.plot(sizes, means, marker="o", label=label)
        plotted = True

    if not plotted:
        parser.error(f"no positive timing values found in {args.csv_file}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel("Runtime (ms)")
    ax.set_title("Frobenius norm runtime")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    print(f"Plot written to {output_path}")


if __name__ == "__main__":
    main()
