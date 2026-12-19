// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file
 * @brief Frobenius norm scaling study. Run commands from the repository root.
 *
 * 1. Compilation (on a supported CUDA host):
 * @code{.sh}
 * make benchmark_norm_frobenius BOBA_CUDA=1 -j 20
 * @endcode
 * For CPU runs, use make benchmark_norm_frobenius BOBA_CI=1.
 * CMake also supports this target with -DBOBA_ENABLE_BENCHMARKS=ON and places
 * the executable in bin/; Make places it in the repository root.
 *
 * 2. Run the CUDA sweep from 100 to 1000000000 elements:
 * @code{.sh}
 * BOBA_REDUCTIONS_REPETITIONS=5 \
 *   examples/benchmarks/norm_frobenius/run_reductions_cuda_h100_sizes.sh ./benchmark_norm_frobenius_cuda_h100.out
 * @endcode
 * Use the executable suffix for your host, e.g. _cuda.out instead of _cuda_h100.out.
 * The sweep starts a fresh results/norm_frobenius_timings.csv.
 * A small CPU run appends to the same CSV:
 * @code{.sh}
 * ./benchmark_norm_frobenius_cpu.out --resolution 1000 --repetitions 5
 * @endcode
 *
 * 3. Postprocess with Python 3 and Matplotlib:
 * @code{.sh}
 * MPLBACKEND=Agg python3 examples/benchmarks/norm_frobenius/plot_reductions_timings.py
 * @endcode
 * The plotter reads this benchmark's results/norm_frobenius_timings.csv by default.
 *
 * 4. Image: examples/benchmarks/norm_frobenius/results/norm_frobenius_timings.png.
 * The runner accepts a CSV path as its second argument; the plotter accepts a
 * CSV path and --output to override its input and image locations.
 */

#include "../../tests/common.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>

#ifdef BOBA_CUDA
#include <cub/iterator/transform_input_iterator.cuh>
#endif

namespace
{

#ifdef BOBA_CUDA
/** @brief Measure the same allocation and result-copy costs as BoBa's CUB sum. */
double cub_frobenius(const boba::Vector<boba::default_execution_space, double>& vector)
{
  auto square = [] __boba_host_device__(double value) { return value * value; };
  cub::TransformInputIterator<double, decltype(square), const double*> input(vector.data(), square);
  double* output = nullptr;
  void* storage = nullptr;
  size_t storage_bytes = 0;
  boba::detail::cuda_assert(cudaMalloc(&output, sizeof(double)));
  boba::detail::cuda_assert(cub::DeviceReduce::Sum(storage, storage_bytes, input, output, vector.size()));
  boba::detail::cuda_assert(cudaMalloc(&storage, storage_bytes));
  boba::detail::cuda_assert(cub::DeviceReduce::Sum(storage, storage_bytes, input, output, vector.size()));
  double result = 0.0;
  boba::detail::cuda_assert(cudaMemcpy(&result, output, sizeof(double), cudaMemcpyDefault));
  boba::detail::cuda_assert(cudaFree(storage));
  boba::detail::cuda_assert(cudaFree(output));
  return std::sqrt(result);
}
#endif

template <typename norm_t>
double measure_norm(bool& check, norm_t norm, size_t repetitions, double expected)
{
  const double tolerance = 1.0e-12 * std::max(1.0, std::abs(expected));
  pass_or_fail(check, norm() - expected, tolerance);
  double elapsed_ms = 0.0;
  for (size_t trial = 0; trial < repetitions; ++trial)
  {
    boba::detail::device_sync();
    const auto start = std::chrono::steady_clock::now();
    const double result = norm();
    boba::detail::device_sync();
    elapsed_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    pass_or_fail(check, result - expected, tolerance);
  }
  return elapsed_ms / static_cast<double>(repetitions);
}

} // namespace

/**
 * @brief Times Frobenius norms, checks results against a host reference, and writes backend-labelled CSV rows.
 * @param argc Number of command-line arguments.
 * @param argv Benchmark size, repetitions, and optional CSV output arguments.
 * @return Check status after finalizing BoBa runtime state.
 */
int main(int argc, char* argv[])
{
  boba::init();
  size_t size = 1000;
  size_t repetitions = 5;
  std::string timing_file =
    (std::filesystem::path(__FILE__).parent_path() / "results" / "norm_frobenius_timings.csv").string();
  boba::argparser args(argc, argv);
  args.add_optional_argument(size, "-n", "--resolution", "Number of vector elements.");
  args.add_optional_argument(repetitions, "-r", "--repetitions", "Timed calls per implementation.");
  args.add_optional_argument(timing_file, "-o", "--timing-file", "Append timings to this CSV.");
  args.parse_check();

  if (size == 0 || repetitions == 0)
  {
    std::cerr << "Resolution and repetitions must be positive." << std::endl;
    boba::finalize();
    return 1;
  }

  const auto parent_path = std::filesystem::path(timing_file).parent_path();
  std::error_code directory_error;
  if (!parent_path.empty())
  {
    std::filesystem::create_directories(parent_path, directory_error);
  }
  if (directory_error)
  {
    std::cerr << "Cannot create results directory: " << directory_error.message() << std::endl;
    boba::finalize();
    return 1;
  }
  std::ofstream csv(timing_file, std::ios::app);
  if (!csv)
  {
    std::cerr << "Cannot open timing file: " << timing_file << std::endl;
    boba::finalize();
    return 1;
  }
  if (csv.tellp() == std::streampos(0))
  {
    csv << "N,repetitions,sum_reduce_backend,sum_reduce_ms,cuda_manual_ms,"
           "cub_transform_sum_ms,host_ms,sum_reduce_over_cuda_manual\n";
  }
  csv << std::setprecision(17);

  bool check = true;
  {
    boba::Vector<boba::host_space, double> host_vector({size});
    auto host_view = host_vector.view();
    double sum_squares = 0.0;
    for (boba::index_t i = 0; i < size; ++i)
    {
      const double value = 1.0 + static_cast<double>(i % 16) / 16.0;
      host_view(i) = value;
      sum_squares += value * value;
    }
    const double expected = std::sqrt(sum_squares);
    boba::Vector<boba::default_execution_space, double> vector(host_vector);
    const double backend_ms = measure_norm(check, [&]() { return boba::norm_frobenius<true>(vector); },
                                           repetitions, expected);
    double manual_ms = std::numeric_limits<double>::quiet_NaN();
    double cub_ms = std::numeric_limits<double>::quiet_NaN();
#ifdef BOBA_CUDA
    manual_ms = measure_norm(check, [&]() { return boba::norm_frobenius(vector); }, repetitions, expected);
    cub_ms = measure_norm(check, [&]() { return cub_frobenius(vector); }, repetitions, expected);
#endif
    const double host_ms = measure_norm(check, [&]() { return boba::norm_frobenius(host_vector); },
                                        repetitions, expected);
    const char* backend = boba::boba_cuda_enabled() ? "CUDA_manual" :
                          boba::boba_hip_enabled() ? "HIP_manual" : "CPU";
    csv << size << ',' << repetitions << ',' << backend << ',' << backend_ms << ','
        << manual_ms << ',' << cub_ms << ',' << host_ms << ',' << backend_ms / manual_ms << '\n';
  }
  csv.flush();
  check = check && static_cast<bool>(csv);
  boba::finalize();
  return final_check(check);
}
