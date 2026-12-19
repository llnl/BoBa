#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exe="${1:-$repo_root/benchmark_norm_frobenius_cuda_h100.out}"
csv_file="${2:-$repo_root/examples/benchmarks/norm_frobenius/results/norm_frobenius_timings.csv}"
repetitions="${BOBA_REDUCTIONS_REPETITIONS:-5}"

if [[ ! -x "$exe" ]]; then
  printf 'Executable not found or not executable: %s\n' "$exe" >&2
  exit 1
fi

mkdir -p "$(dirname "$csv_file")"
printf 'N,repetitions,sum_reduce_backend,sum_reduce_ms,cuda_manual_ms,cub_transform_sum_ms,host_ms,sum_reduce_over_cuda_manual\n' > "$csv_file"

for n in 100 1000 10000 100000 1000000 10000000 100000000 1000000000; do
  printf '\n===== N=%s =====\n' "$n"
  "$exe" --resolution "$n" --repetitions "$repetitions" --timing-file "$csv_file"
done

printf '\nTiming data written to %s\n' "$csv_file"
