// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file
 * @brief In-place and out-of-place matrix transpose scaling study.
 * Run commands from the repository root.
 *
 * 1. Compilation (on a supported CUDA host):
 * @code{.sh}
 * make benchmark_matrix_transpose BOBA_CUDA=1 -j 20
 * @endcode
 * For CPU runs, use make benchmark_matrix_transpose BOBA_CI=1.
 * CMake also supports this target with -DBOBA_ENABLE_BENCHMARKS=ON and places
 * the executable in bin/; Make places it in the repository root.
 *
 * 2. Run the CUDA sweep over square matrices:
 * @code{.sh}
 * BOBA_MATRIX_TRANSPOSE_MAX_ELEMENTS=100000000 BOBA_MATRIX_TRANSPOSE_REPETITIONS=10 \
 *   examples/benchmarks/matrix_transpose/benchmark_matrix_transpose.bash
 * @endcode
 * Matrix dimensions are 1, 10, 32, 33, 100, ..., 10000000; shapes above the element
 * cap are skipped. Set BOBA_MATRIX_TRANSPOSE_BACKEND=cpu or hip for another
 * backend, and BOBA_MATRIX_TRANSPOSE_JOBS to change build parallelism.
 * The runner rebuilds the executable, starts a fresh CSV, and generates its plot.
 * A small CPU run appends timings to the default CSV:
 * @code{.sh}
 * ./benchmark_matrix_transpose_cpu.out --rows 1024 --cols 1024 --timing --repetitions 10
 * @endcode
 * Each method is warmed up. Input setup/reset and correctness checks are outside
 * the timer; API allocations/copies and device completion are included. The
 * in_place method uses the CUDA kernel for square matrices and the copy-based
 * path otherwise; in_place_force_naive always uses transpose_in_place<true>().
 *
 * 3. To postprocess the CSV again, use Python 3 and Matplotlib:
 * @code{.sh}
 * MPLBACKEND=Agg python3 examples/benchmarks/matrix_transpose/plot_matrix_transpose.py
 * @endcode
 * The plotter reads this benchmark's results/matrix_transpose_timings.csv by default.
 *
 * 4. Image: examples/benchmarks/matrix_transpose/results/matrix_transpose_timings.png.
 * The same results directory contains matrix_transpose_timings.csv, per-shape
 * logs in logs/, and skipped_shapes.csv. Pass an output directory to the runner,
 * --timing-file to the driver, or a CSV path and --output to the plotter to
 * override these locations.
 */

#include "../../tests/common.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>

namespace
{

constexpr boba::execution_space space = boba::default_execution_space;
using matrix_t = boba::Matrix<space, double>;
using host_matrix_t = boba::Matrix<boba::host_space, double>;

void check_matrix(bool& check, const char* name, const matrix_t& actual, const host_matrix_t& expected)
{
  std::cout << name << std::endl;
  const bool same_shape = actual.sizes() == expected.sizes();
  pass_or_fail_bool(check, same_shape);
  if (same_shape)
  {
    host_matrix_t host_actual(actual);
    pass_or_fail(check, boba::norm_difference_frobenius(host_actual, expected), 1.0e-13);
  }
}

/** @brief Time completed API calls, excluding input reset and previous output destruction. */
template <bool force_naive = false>
double measure_transpose(bool& check, const matrix_t& input, const host_matrix_t& expected, bool in_place, size_t repetitions)
{
  matrix_t output;
  double elapsed_us = 0.0;
  for (size_t repetition = 0; repetition < repetitions; ++repetition)
  {
    if (in_place)
    {
      output = input;
    }
    else
    {
      output = matrix_t{};
    }
    boba::detail::device_sync();
    const auto start = std::chrono::steady_clock::now();
    if (in_place)
    {
      output.transpose_in_place<force_naive>();
    }
    else
    {
      output = input.transpose();
    }
    boba::detail::device_sync();
    elapsed_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
  }
  const char* method = in_place ? (force_naive ? "in_place_force_naive" : "in_place") : "out_of_place";
  check_matrix(check, method, output, expected);
  const double mean_us = elapsed_us / static_cast<double>(repetitions);
  std::cout << "timing backend=" << boba::default_execution_space_name()
            << " rows=" << input.rows() << " cols=" << input.cols() << " method=" << method
            << " mean_us=" << std::setprecision(17) << mean_us
            << " repetitions=" << repetitions << std::endl;
  return mean_us;
}

} // namespace

int main(int argc, char* argv[])
{
  boba::init();
  size_t rows = 128;
  size_t cols = 128;
  size_t repetitions = 100;
  bool timing = false;
  std::string timing_file =
    (std::filesystem::path(__FILE__).parent_path() / "results" / "matrix_transpose_timings.csv").string();

  boba::argparser args(argc, argv);
  args.add_optional_argument(rows, "-r", "--rows", "Number of matrix rows.");
  args.add_optional_argument(cols, "-c", "--cols", "Number of matrix columns.");
  args.add_optional_argument(timing, "-t", "--timing", "Measure mean wall time per transpose call.");
  args.add_optional_argument(repetitions, "-n", "--repetitions", "Timed calls per method.");
  args.add_optional_argument(timing_file, "-o", "--timing-file", "Append timings to this CSV.");
  args.parse_check();

  const size_t max_elements = std::numeric_limits<boba::index_t>::max() / sizeof(double);
  if (rows == 0 || cols == 0 || rows > max_elements / cols || (timing && repetitions == 0))
  {
    std::cerr << "Rows and columns must be positive, matrix storage must fit in index_t, "
              << "and timed repetitions must be positive." << std::endl;
    boba::finalize();
    return 1;
  }

  std::ofstream csv;
  if (timing)
  {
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
    csv.open(timing_file, std::ios::app);
    if (!csv)
    {
      std::cerr << "Cannot open timing file: " << timing_file << std::endl;
      boba::finalize();
      return 1;
    }
    if (csv.tellp() == std::streampos(0))
    {
      csv << "rows,cols,elements,backend,method,mean_us,repetitions\n";
    }
    csv << std::setprecision(17);
  }

  bool check = true;
  {
    host_matrix_t host_input({rows, cols});
    host_matrix_t expected({cols, rows});
    auto input_view = host_input.view();
    auto expected_view = expected.view();
    boba::loop<boba::host_space, 1>(boba::index_t{0}, input_view.size(), [=](boba::index_t i)
    {
      const auto mid = input_view.multiindex(i);
      const double value = static_cast<double>(i) + 1.0;
      input_view(mid) = value;
      expected_view({mid[1], mid[0]}) = value;
    });

    const matrix_t input(host_input);
    {
      auto output = input.transpose();
      check_matrix(check, "transpose", output, expected);
      check_matrix(check, "transpose preserves input", input, host_input);
      auto working = input;
      const auto* working_data = working.data();
      working.transpose_in_place();
      check_matrix(check, "transpose_in_place", working, expected);
      if (boba::boba_cuda_enabled() && rows == cols)
      {
        pass_or_fail_bool(check, working.data() == working_data);
      }
      working.transpose_in_place();
      check_matrix(check, "transpose_in_place twice restores input", working, host_input);
      working.transpose_in_place<true>();
      check_matrix(check, "transpose_in_place force_naive", working, expected);
      working.transpose_in_place<true>();
      check_matrix(check, "transpose_in_place force_naive twice restores input", working, host_input);
      working.conjugate_transpose_in_place();
      check_matrix(check, "conjugate_transpose_in_place", working, expected);
      working.conjugate_transpose_in_place<true>();
      check_matrix(check, "conjugate_transpose_in_place force_naive restores real input", working, host_input);
    }

    if (timing && check)
    {
      const double out_of_place_us = measure_transpose(check, input, expected, false, repetitions);
      const double in_place_us = measure_transpose(check, input, expected, true, repetitions);
      const double naive_us = measure_transpose<true>(check, input, expected, true, repetitions);
      check_matrix(check, "timing preserves input", input, host_input);
      if (check)
      {
        for (bool in_place : {false, true})
        {
          csv << rows << ',' << cols << ',' << rows * cols << ',' << boba::default_execution_space_name()
              << ',' << (in_place ? "in_place" : "out_of_place") << ','
              << (in_place ? in_place_us : out_of_place_us) << ',' << repetitions << '\n';
        }
        csv << rows << ',' << cols << ',' << rows * cols << ',' << boba::default_execution_space_name()
            << ",in_place_force_naive," << naive_us << ',' << repetitions << '\n';
      }
    }
  }
  if (timing)
  {
    csv.flush();
    check = check && static_cast<bool>(csv);
  }
  boba::finalize();
  return final_check(check);
}
