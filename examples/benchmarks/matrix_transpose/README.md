# Matrix transpose benchmark

Build with `make benchmark_matrix_transpose BOBA_CI=1`, or configure CMake with
`-DBOBA_ENABLE_BENCHMARKS=ON` and build `benchmark_matrix_transpose`.

```bash
./benchmark_matrix_transpose_cpu.out --rows 31 --cols 65
./benchmark_matrix_transpose_cpu.out --rows 1024 --cols 1024 --timing --repetitions 10
python3 examples/benchmarks/matrix_transpose/plot_matrix_transpose.py
```

Correctness checks cover both methods, preservation of the out-of-place input, and two
in-place transposes restoring the original shape and values. Expected values are constructed
on the host without using the transpose APIs.

Timings compare `Matrix::transpose()`, `Matrix::transpose_in_place()`, and
`Matrix::transpose_in_place<true>()` on `double` matrices. The default in-place path uses
the CUDA kernel for square matrices without allocating temporary storage. Rectangular
matrices and other backends use the copy-based path. `force_naive=true` always uses
the copy-based implementation.

The H100 run in `results_square/` was built with cuTENSOR enabled:

| Plot series | Implementation |
| --- | --- |
| Out of place: cuTENSOR | `transpose()` copies the input, then permutes through a temporary buffer using cuTENSOR. |
| In place: custom CUDA | BoBa's CUDA kernel swaps/transposes 32×32 tiles in shared memory without allocating a temporary matrix. |
| In place: cuTENSOR + copy back | `transpose_in_place<true>()` calls `transpose()`, then copies the result back into the original storage. |

RAJA is enabled in that build, but none of these transpose paths calls RAJA or CUB.
The template argument on `transpose_in_place<true>()` bypasses the custom in-place kernel;
it does not disable cuTENSOR inside `transpose()`. Without cuTENSOR, CUDA permutation
uses BoBa's elementwise CUDA loop.

Regenerate the H100 plot with implementation labels:

```bash
MPLBACKEND=Agg python3 examples/benchmarks/matrix_transpose/plot_matrix_transpose.py \
  examples/benchmarks/matrix_transpose/results_square/matrix_transpose_timings.csv \
  --permutation-implementation cuTENSOR
```

Each method is warmed up before timing. Input construction, input reset, host/device setup copies,
previous output destruction, and correctness checks happen outside the timer. Each measured call
includes the API's allocations and copies and waits for device completion. Each repetition starts
with the requested input shape, including rectangular matrices.

Run the CUDA square-matrix sweep:

```bash
examples/benchmarks/matrix_transpose/benchmark_matrix_transpose.bash
```

Set `BOBA_MATRIX_TRANSPOSE_BACKEND=cpu` or `hip` to select another backend.
`BOBA_MATRIX_TRANSPOSE_MAX_ELEMENTS` caps matrix size (default `100000000`),
`BOBA_MATRIX_TRANSPOSE_REPETITIONS` sets timed calls per method (default `10`), and
`BOBA_MATRIX_TRANSPOSE_JOBS` sets build parallelism (default `20`).
The sweep includes only square matrices, with dimensions 1, 10, 32, 33, 100, ..., 10000000,
subject to the element cap.

Results default to `examples/benchmarks/matrix_transpose/results/`: a timing CSV,
comparison plot, per-shape logs, and a CSV of skipped shapes. The driver appends to the CSV
when `--timing` is enabled; the sweep starts a fresh CSV. Override the driver's CSV with
`--timing-file`, or pass an output directory to the sweep script.
