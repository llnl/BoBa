#!/usr/bin/env python3
"""Compare mean in-place and out-of-place matrix transpose times across shapes."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


METHODS = {
    "out_of_place": ("Out of place", "o"),
    "in_place": ("In place", "^"),
    "in_place_force_naive": ("In place", "s"),
}


def read_timings(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"rows", "cols", "elements", "backend", "method", "mean_us", "repetitions"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: expected CSV columns {', '.join(sorted(required))}")
        records = []
        for row in reader:
            rows, cols, elements = (int(row[key]) for key in ("rows", "cols", "elements"))
            mean_us = float(row["mean_us"])
            if (rows <= 0 or cols <= 0 or elements != rows * cols
                    or row["method"] not in METHODS or int(row["repetitions"]) <= 0
                    or not math.isfinite(mean_us) or mean_us <= 0):
                raise ValueError(f"{path}: invalid timing record: {row}")
            records.append((rows, cols, elements, row["backend"], row["method"], mean_us))
    if not records:
        raise ValueError(f"{path}: no timing records")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "matrix_transpose_timings.csv")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--permutation-implementation",
                        help="Name of the permutation implementation used by the measured build, e.g. cuTENSOR.")
    args = parser.parse_args()
    try:
        records = read_timings(args.csv_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = args.output or args.csv_file.with_suffix(".png")

    elements = [record[2] for record in records]
    color_norm = LogNorm(vmin=min(elements) / 1.2, vmax=max(elements) * 1.2)
    fig, ax = plt.subplots(figsize=(10, 6))
    backends = sorted({record[3] for record in records})
    for backend in backends:
        for method, (label, marker) in METHODS.items():
            points = [record for record in records if record[3] == backend and record[4] == method]
            if not points:
                continue
            permutation = args.permutation_implementation or "copy-based permutation"
            if method == "in_place" and backend == "CUDA" and all(point[0] == point[1] for point in points):
                label += ": custom CUDA (32×32 shared-memory tiles)"
            elif method == "out_of_place":
                label += f": {permutation}"
            else:
                label += f": {permutation} + copy back"
            scatter = ax.scatter(
                [record[1] for record in points], [record[5] for record in points],
                c=[record[2] for record in points], cmap="viridis", norm=color_norm,
                marker=marker, label=label if len(backends) == 1 else f"{backend}: {label}",
                s=100 if marker == "o" else 55, edgecolors="black", linewidths=0.3,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    square_only = all(record[0] == record[1] for record in records)
    ax.set_xlabel("Square matrix dimension (N × N)" if square_only else "Number of input columns")
    ax.set_ylabel("Mean time per call (µs)")
    ax.set_title("Square matrix transpose runtime" if square_only else "Matrix transpose runtime")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="Total matrix elements (rows × columns)")
    if backends == ["CUDA"] and args.permutation_implementation == "cuTENSOR":
        fig.text(0.5, 0.02,
                 "cuTENSOR paths include temporary allocations and device copies.\n"
                 "These transpose paths call neither RAJA nor CUB.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
    else:
        fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Plot written to {output}")


if __name__ == "__main__":
    main()
