#!/usr/bin/env bash
set -euo pipefail

# Usage: ./examples/benchmarks/matrix_transpose/benchmark_matrix_transpose.bash [output_directory]

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

output_dir="${1:-$repo_root/examples/benchmarks/matrix_transpose/results}"
max_elements="${BOBA_MATRIX_TRANSPOSE_MAX_ELEMENTS:-100000000}"
repetitions="${BOBA_MATRIX_TRANSPOSE_REPETITIONS:-10}"
jobs="${BOBA_MATRIX_TRANSPOSE_JOBS:-20}"
backend="${BOBA_MATRIX_TRANSPOSE_BACKEND:-cuda}"

for value in "$max_elements" "$repetitions" "$jobs"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Expected positive integer, got: %s\n' "$value" >&2
    exit 1
  fi
done

case "$backend" in
  cpu) make_args=(BOBA_CPU=1) ;;
  cuda) make_args=(BOBA_CUDA=1) ;;
  hip) make_args=(BOBA_HIP=1) ;;
  *) printf 'Expected backend cpu, cuda, or hip, got: %s\n' "$backend" >&2; exit 1 ;;
esac

make benchmark_matrix_transpose "${make_args[@]}" -j "$jobs"
exe="$(make -s --no-print-directory "${make_args[@]}" \
  --eval 'print-matrix-transpose-exe: ; @echo benchmark_matrix_transpose$(NAME_FLAG).out' \
  print-matrix-transpose-exe)"
if [[ ! -x "$exe" ]]; then
  printf 'Benchmark executable not found: %s\n' "$exe" >&2
  exit 1
fi

mkdir -p "$output_dir/logs" "$output_dir/.matplotlib"
csv_file="$output_dir/matrix_transpose_timings.csv"
printf 'rows,cols,elements,backend,method,mean_us,repetitions\n' > "$csv_file"
printf 'rows,cols,elements,reason\n' > "$output_dir/skipped_shapes.csv"

sizes=(1 10 32 33 100 1000 10000 100000 1000000 10000000)
for rows in "${sizes[@]}"; do
  cols="$rows"
  elements=$((rows * cols))
  if (( elements > max_elements )); then
    printf '%s,%s,%s,exceeds_max_elements\n' "$rows" "$cols" "$elements" >> "$output_dir/skipped_shapes.csv"
    continue
  fi
  printf 'Running rows=%s cols=%s (%s elements)\n' "$rows" "$cols" "$elements"
  run_log="$output_dir/logs/rows_${rows}_cols_${cols}.log"
  if ! "./$exe" --rows "$rows" --cols "$cols" --timing --repetitions "$repetitions" \
    --timing-file "$csv_file" > "$run_log" 2>&1; then
    cat "$run_log" >&2
    exit 1
  fi
  sed -n '/^timing backend=/p' "$run_log"
done

MPLBACKEND=Agg MPLCONFIGDIR="$output_dir/.matplotlib" \
  python3 examples/benchmarks/matrix_transpose/plot_matrix_transpose.py "$csv_file"
printf 'Timing CSV: %s\nSkipped shapes: %s\n' "$csv_file" "$output_dir/skipped_shapes.csv"
