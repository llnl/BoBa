#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

branch="$(git branch --show-current)"
commit="$(git rev-parse --short HEAD)"
branch="${branch:-detached}"
branch="${branch//[^[:alnum:]_.-]/_}"

csv_file="${1:-$repo_root/examples/benchmarks/unary_sum_reduce/results/unary_sum_reduce_${branch}_${commit}.csv}"
plot_file="${2:-${csv_file%.csv}.png}"
repetitions="${BOBA_REDUCTIONS_REPETITIONS:-5}"

mkdir -p "$(dirname "$csv_file")" "$(dirname "$plot_file")"

make benchmark_unary_sum_reduce BOBA_CUDA=1 BOBA_UMPIRE=1 -j10
exe="$(make -s --no-print-directory BOBA_CUDA=1 BOBA_UMPIRE=1 \
  --eval 'print-unary-sum-reduce-exe: ; @echo benchmark_unary_sum_reduce$(NAME_FLAG).out' \
  print-unary-sum-reduce-exe)"

printf 'N,method,trial,elapsed_ms,result\n' > "$csv_file"
for n in 1000 10000 100000 1000000 10000000 100000000 1000000000; do
  "./$exe" --resolution "$n" --repetitions "$repetitions" --timing-file "$csv_file"
done

MPLBACKEND=Agg MPLCONFIGDIR="$(dirname "$csv_file")/.matplotlib" \
  python3 examples/benchmarks/unary_sum_reduce/plot_unary_sum_reduce.py \
  "$csv_file" --output "$plot_file"
printf 'CSV: %s\nPlot: %s\n' "$csv_file" "$plot_file"
