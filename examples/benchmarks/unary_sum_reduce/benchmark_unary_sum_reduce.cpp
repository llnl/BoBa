// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file
 * @brief Unary sum reduction scaling study. Run commands from the repository root.
 *
 * 1. Compilation (on a supported CUDA host, with Umpire):
 * @code{.sh}
 * make benchmark_unary_sum_reduce BOBA_CUDA=1 BOBA_UMPIRE=1 -j 10
 * @endcode
 * For CPU runs, use make benchmark_unary_sum_reduce BOBA_CI=1.
 * CMake also supports this target with -DBOBA_ENABLE_BENCHMARKS=ON and places
 * the executable in bin/; Make places it in the repository root.
 *
 * 2. Run the CUDA sweep from 1000 to 1000000000 elements:
 * @code{.sh}
 * BOBA_REDUCTIONS_REPETITIONS=5 \
 *   examples/benchmarks/unary_sum_reduce/run_unary_sum_reduce_benchmark.sh \
 *   examples/benchmarks/unary_sum_reduce/results/unary_sum_reduce_timings.csv
 * @endcode
 * The runner rebuilds with CUDA/Umpire, starts a fresh CSV, and generates its plot.
 * Omit the CSV argument to use filenames containing the branch and commit.
 * A small CPU run appends to the CSV used above:
 * @code{.sh}
 * ./benchmark_unary_sum_reduce_cpu.out --resolution 1000 --repetitions 5
 * @endcode
 *
 * 3. To postprocess the CSV again, use Python 3 and Matplotlib:
 * @code{.sh}
 * MPLBACKEND=Agg python3 examples/benchmarks/unary_sum_reduce/plot_unary_sum_reduce.py \
 *   examples/benchmarks/unary_sum_reduce/results/unary_sum_reduce_timings.csv
 * @endcode
 * Multiple CSV arguments produce a comparison plot; --output overrides its path.
 *
 * 4. Image for the commands above:
 * examples/benchmarks/unary_sum_reduce/results/unary_sum_reduce_timings.png.
 * With the runner's default filenames, the matching branch/commit PNG is in
 * examples/benchmarks/unary_sum_reduce/results/.
 */

#include "../../tests/common.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace
{

template <typename reduction_t>
void measure_sum(bool& check, std::ostream& csv, const char* method, reduction_t reduction,
                 size_t size, size_t repetitions, double expected)
{
  const double tolerance = 1.0e-12 * std::max(1.0, std::abs(expected));
  pass_or_fail(check, reduction() - expected, tolerance);
  for (size_t trial = 0; trial < repetitions; ++trial)
  {
    boba::detail::device_sync();
    const auto start = std::chrono::steady_clock::now();
    const double result = reduction();
    boba::detail::device_sync();
    const double milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    csv << size << ',' << method << ',' << trial << ',' << milliseconds << ',' << result << '\n';
    pass_or_fail(check, result - expected, tolerance);
  }
}

} // namespace

/**
 * @brief Times scalar sums, checks results against a host reference, and writes backend-labelled CSV rows.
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
    (std::filesystem::path(__FILE__).parent_path() / "results" / "unary_sum_reduce_timings.csv").string();
  boba::argparser args(argc, argv);
  args.add_optional_argument(size, "-n", "--resolution", "Number of vector elements.");
  args.add_optional_argument(repetitions, "-r", "--repetitions", "Timed calls per implementation.");
  args.add_optional_argument(timing_file, "-o", "--timing-file", "Append samples to this CSV.");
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
    csv << "N,method,trial,elapsed_ms,result\n";
  }
  csv << std::setprecision(17);

  bool check = true;
  {
    boba::Vector<boba::host_space, double> host_vector({size});
    auto host_view = host_vector.view();
    double expected = 0.0;
    for (boba::index_t i = 0; i < size; ++i)
    {
      const double value = 1.0 + static_cast<double>(i % 16) / 16.0;
      host_view(i) = value;
      expected += value;
    }
    boba::Vector<boba::default_execution_space, double> vector(host_vector);

    if constexpr (boba::boba_cuda_enabled())
    {
      measure_sum(check, csv, "cub", [&]() { return boba::unary_sum_reduce<0>(vector); },
                  size, repetitions, expected);
      measure_sum(check, csv, "cuda_manual", [&]() { return boba::unary_sum_reduce<1>(vector); },
                  size, repetitions, expected);
    }
    if constexpr (boba::boba_hip_enabled())
    {
      measure_sum(check, csv, "hip_manual", [&]() { return boba::unary_sum_reduce<1>(vector); },
                  size, repetitions, expected);
    }
    measure_sum(check, csv, "host", [&]() { return boba::unary_sum_reduce(host_vector); },
                size, repetitions, expected);
  }
  csv.flush();
  check = check && static_cast<bool>(csv);
  boba::finalize();
  return final_check(check);
}
