// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

#include <fstream>
#include <iomanip>
#include <limits>

/*
  Tests for reductions.

  Reductions are operations where you aggregate a sequence of numbers into a single number.
  For example, summations are a form of reductions.
*/

constexpr boba::execution_space space = boba::default_execution_space;

/**
 * @brief Checks transformed scalar reductions and the tensor APIs using them.
 * @param check Accumulated test status, updated with host-reference comparisons.
 * @param size Input length; CI includes empty, partial-block, and two-pass cases.
 * Small integer-valued float inputs give exact double sums at the tested CI sizes;
 * the 1e-13 tolerance allows rounding in the final square root for norms.
 * The square-plus-three transform detects accidental reapplication in pass two.
 */
void check_transform_reductions(bool& check, boba::index_t size)
{
  boba::Vector<boba::host_space, float> input({size});
  auto input_view = input.view();
  double expected_square_sum = 0;
  double expected_abs_sum = 0;
  double expected_sum = 0;
  double expected_negative_max = boba::lowest_value<double>();
  double expected_positive_min = boba::highest_value<double>();
  boba::index_t expected_count = 0;
  for (boba::index_t i = 0; i < size; ++i)
  {
    const float value = static_cast<float>(i % 7) - 3.0f;
    input_view(i) = value;
    const double x = static_cast<double>(value);
    expected_sum += x;
    expected_square_sum += x * x;
    expected_abs_sum += std::abs(x);
    expected_negative_max = std::max(expected_negative_max, -std::abs(x) - 1.0);
    expected_positive_min = std::min(expected_positive_min, std::abs(x) + 1.0);
    if (x > 0.0)
    {
      ++expected_count;
    }
  }
  const boba::Vector<space, float> device_input(input);
  const auto square_plus_three = [] __boba_host_device__(float value)
  {
    const double x = static_cast<double>(value);
    return x * x + 3.0;
  };
  const double transformed_sum = boba::transform_reduce<space, boba::detail::reduction_t::sum>(
    device_input.const_data(), size, square_plus_three);
  pass_or_fail(check, transformed_sum - (expected_square_sum + 3.0 * static_cast<double>(size)), 1.0e-13);

  // These extrema exercise neutral padding: all max candidates are negative and min candidates positive.
  const double negative_max = boba::transform_reduce<space, boba::detail::reduction_t::max>(
    device_input.const_data(), size, [] __boba_host_device__(float value) { return -boba::abs(static_cast<double>(value)) - 1.0; });
  const double positive_min = boba::transform_reduce<space, boba::detail::reduction_t::min>(
    device_input.const_data(), size, [] __boba_host_device__(float value) { return boba::abs(static_cast<double>(value)) + 1.0; });
  pass_or_fail(check, negative_max - expected_negative_max, 1.0e-13);
  pass_or_fail(check, positive_min - expected_positive_min, 1.0e-13);
  pass_or_fail_bool(check, device_input.number_nonzeros(0.0f) == expected_count);

  // Double tensors verify the public methods migrated from backend reducers without float-sum rounding.
  const boba::Vector<space, double> double_input(device_input);
  pass_or_fail(check, double_input.sum_reduce() - expected_sum, 1.0e-13);
  pass_or_fail(check, double_input.vector_one_norm() - expected_abs_sum, 1.0e-13);
  pass_or_fail(check, boba::norm_l1(double_input) - expected_abs_sum, 1.0e-13);
  pass_or_fail(check, boba::norm_frobenius(double_input) - std::sqrt(expected_square_sum), 1.0e-13);
  const double expected_max_abs = size > 0 ? 3.0 : boba::lowest_value<double>();
  const double expected_min_abs = size > 3 ? 0.0 : size > 0 ? 4.0 - static_cast<double>(size) : boba::highest_value<double>();
  pass_or_fail(check, double_input.max_abs_reduce() - expected_max_abs, 1.0e-13);
  pass_or_fail(check, double_input.min_abs_reduce() - expected_min_abs, 1.0e-13);
  boba::nan_check(double_input);

  // Check both components of complex sums and norms based on real squared magnitudes.
  boba::Vector<boba::host_space, boba::complex<double>> complex_input({size});
  auto complex_view = complex_input.view();
  for (boba::index_t i = 0; i < size; ++i)
  {
    const double value = static_cast<double>(input_view(i));
    complex_view(i) = boba::complex<double>{value, -value};
  }
  const boba::Vector<space, boba::complex<double>> device_complex(complex_input);
  const auto complex_sum = device_complex.sum_reduce();
  pass_or_fail(check, boba::real(complex_sum) - expected_sum, 1.0e-13);
  pass_or_fail(check, boba::imag(complex_sum) + expected_sum, 1.0e-13);
  pass_or_fail(check, boba::norm_frobenius(device_complex) - std::sqrt(2.0 * expected_square_sum), 1.0e-13);
  boba::nan_check(device_complex);
}

/**
 * @brief Checks fused reductions of three input types against independent scalar references.
 * @param check Accumulated status, updated by comparisons of small integer-valued results.
 * @param size Common array length; existing CI covers zero, one, partial blocks, and grid-stride traversal.
 * Two sums exercise repeated use of shared block storage; positive minima and negative maxima detect
 * incorrect padding identities. Nonlinear maps detect accidental transformation of workspace partials.
 * Migrated tensor reductions are compared against host formulas, including the near-zero skip convention.
 * At CI sizes every double reference is an exactly representable integer; 1e-13 rejects any unit error.
 */
template <boba::execution_space test_space>
void check_multi_transform_reductions(bool& check, boba::index_t size)
{
  using reduction = boba::detail::reduction_t;
  boba::Vector<boba::host_space, float> x({size});
  boba::Vector<boba::host_space, double> y({size});
  boba::Vector<boba::host_space, int> z({size});
  auto x_view = x.view();
  auto y_view = y.view();
  auto z_view = z.view();
  boba::Array<double, 4> expected{{0.0, 0.0, boba::highest_value<double>(), boba::lowest_value<double>()}};
  long long expected_integer_sum = 0;
  long long expected_integer_min = boba::highest_value<long long>();
  double expected_dot = 0.0;
  double expected_square_sum = 0.0;
  double expected_difference_square_sum = 0.0;
  double expected_difference_max = 0.0;
  double expected_relative_max = 0.0;
  int expected_integer_dot = 0;
  for (boba::index_t i = 0; i < size; ++i)
  {
    const int a = static_cast<int>(i % 7) - 3;
    const int b = static_cast<int>(i % 5) + 1;
    const int c = static_cast<int>(i % 3) - 1;
    x_view(i) = static_cast<float>(a);
    y_view(i) = static_cast<double>(b);
    z_view(i) = c;
    expected[0] += static_cast<double>(a * b + c * c + 3);
    expected[1] += static_cast<double>((a - b) * (a - b) + c);
    expected[2] = std::min(expected[2], static_cast<double>(std::abs(a - b) + std::abs(c) + 1));
    expected[3] = std::max(expected[3], -static_cast<double>(a * a + b * b + c * c + 1));
    const long long integer_value = static_cast<long long>(c) - 5;
    expected_integer_sum += integer_value;
    expected_integer_min = std::min(expected_integer_min, integer_value);
    expected_dot += static_cast<double>(a * b);
    expected_square_sum += static_cast<double>(a * a + 3);
    expected_difference_square_sum += static_cast<double>((a - b) * (a - b));
    expected_difference_max = std::max(expected_difference_max, static_cast<double>(std::abs(a - b)));
    if (a != 0)
    {
      expected_relative_max = std::max(expected_relative_max,
        2.0 * static_cast<double>(std::abs(a - b)) / static_cast<double>(std::abs(a) + std::abs(b)));
    }
    expected_integer_dot += c * c;
  }
  const boba::Vector<test_space, float> input_x(x);
  const boba::Vector<test_space, double> input_y(y);
  const boba::Vector<test_space, int> input_z(z);
  const double offset = 3.0;
  /** @brief Maps three scalar values to two sums, a positive minimum, and a negative maximum without side effects. */
  const auto map = [offset] __boba_host_device__(float a, double b, int c)
  {
    const double first = static_cast<double>(a);
    const double difference = first - b;
    const double third = static_cast<double>(c);
    return boba::Array<double, 4>{{first * b + third * third + offset,
      difference * difference + third, boba::abs(difference) + boba::abs(third) + 1.0,
      -(first * first + b * b + third * third + 1.0)}};
  };
  const auto result = boba::multi_transform_reduce<test_space, reduction::sum, reduction::sum, reduction::min, reduction::max>(
    size, map, input_x.const_data(), input_y.const_data(), input_z.const_data());
  for (size_t component = 0; component < expected.size(); ++component)
  {
    pass_or_fail(check, result[component] - expected[component], 1.0e-13);
  }

  // Two inputs and one output reduce to a dot product; the workspace must not reuse the input map.
  const auto [dot] = boba::multi_transform_reduce<test_space, reduction::sum>(size,
    [] __boba_host_device__(float a, double b) { return boba::Array<double, 1>{{static_cast<double>(a) * b}}; },
    input_x.const_data(), input_y.const_data());
  pass_or_fail(check, dot - expected_dot, 1.0e-13);

  // A single input/output covers the unary special case with a nonlinear transformation.
  const auto [square_sum] = boba::multi_transform_reduce<test_space, reduction::sum>(size,
    [] __boba_host_device__(float a)
    {
      const double value = static_cast<double>(a);
      return boba::Array<double, 1>{{value * value + 3.0}};
    },
    input_x.const_data());
  pass_or_fail(check, square_sum - expected_square_sum, 1.0e-13);

  // Signed 64-bit outputs exercise shuffle type normalization and negative sums independently of floating point.
  const auto [integer_sum, integer_min] = boba::multi_transform_reduce<test_space, reduction::sum, reduction::min>(size,
    [] __boba_host_device__(int c)
    {
      const long long value = static_cast<long long>(c) - 5;
      return boba::Array<long long, 2>{{value, value}};
    }, input_z.const_data());
  pass_or_fail_bool(check, integer_sum == expected_integer_sum);
  pass_or_fail_bool(check, integer_min == expected_integer_min);

  const boba::Vector<test_space, double> double_x(input_x);
  pass_or_fail(check, boba::norm_difference_inf(double_x, input_y) - expected_difference_max, 1.0e-13);
  pass_or_fail(check, boba::norm_difference_frobenius(double_x, input_y) - std::sqrt(expected_difference_square_sum), 1.0e-13);
  pass_or_fail(check, double_x.max_pointwise_relative_difference(input_y) - expected_relative_max, 1.0e-13);
  pass_or_fail(check, double_x.max_pointwise_relative_difference(double_x), 1.0e-13);
  // Integer inputs force the CUDA inner-product fallback rather than the vendor BLAS path.
  pass_or_fail_bool(check, boba::inner_product(input_z, input_z) == expected_integer_dot);

  // Null empty arrays are valid; the lambda must never execute, and each output keeps its own identity.
  const auto [empty_sum, empty_second_sum, empty_min, empty_max] =
    boba::multi_transform_reduce<test_space, reduction::sum, reduction::sum, reduction::min, reduction::max>(
    0, map, static_cast<const float*>(nullptr), static_cast<const double*>(nullptr), static_cast<const int*>(nullptr));
  pass_or_fail(check, empty_sum, 1.0e-13);
  pass_or_fail(check, empty_second_sum, 1.0e-13);
  pass_or_fail(check, empty_min - boba::highest_value<double>(), 1.0e-13);
  pass_or_fail(check, empty_max - boba::lowest_value<double>(), 1.0e-13);
}

/**
 * @brief Checks permutation-space conversion and complex tensor differences against analytic results.
 * @param check Accumulated test status.
 * Swapping two entries of a three-entry permutation creates exactly two mismatches.
 * Complex vectors [1+2i, -3+4i] and zero have difference norms 5 and sqrt(30).
 * A 1e-13 tolerance allows rounding in square roots; counts are compared exactly.
 */
void check_migrated_reduction_edges(bool& check)
{
  boba::PermutationMatrix<boba::host_space, boba::index_t> original({3});
  auto original_view = original.view();
  original_view(0) = 0;
  original_view(1) = 1;
  original_view(2) = 2;
  auto swapped = original;
  auto swapped_view = swapped.view();
  swapped_view(0) = 1;
  swapped_view(1) = 0;
  boba::PermutationMatrix<space, boba::index_t> device_original(original);
  boba::PermutationMatrix<space, boba::index_t> device_swapped(swapped);
  pass_or_fail_bool(check, device_original.norm_difference(device_swapped) == 2);
  pass_or_fail_bool(check, device_original.norm_difference(swapped) == 2);
  pass_or_fail_bool(check, original.norm_difference(device_swapped) == 2);
  pass_or_fail_bool(check, device_original.norm_difference(device_original) == 0);
  boba::PermutationMatrix<space, boba::index_t> empty({0});
  pass_or_fail_bool(check, empty.norm_difference(empty) == 0);

  boba::Vector<boba::host_space, boba::complex<double>> complex_input({2});
  auto complex_view = complex_input.view();
  complex_view(0) = {1.0, 2.0};
  complex_view(1) = {-3.0, 4.0};
  const boba::Vector<space, boba::complex<double>> device_complex(complex_input);
  boba::Vector<space, boba::complex<double>> zero({2});
  zero.fill_with_zeros();
  pass_or_fail(check, boba::norm_difference_inf(device_complex, zero) - 5.0, 1.0e-13);
  pass_or_fail(check, boba::norm_difference_frobenius(device_complex, zero) - std::sqrt(30.0), 1.0e-13);
  pass_or_fail(check, device_complex.max_pointwise_relative_difference(zero), 1.0e-13);
}

/**
 * @brief Checks location reductions against an independent first-winner host scan.
 * @param check Accumulated status.
 * @param size Input length; CI covers empty input, partial warps, multiple blocks, and grid-stride traversal.
 * Integer-valued inputs and transforms make values exact; 1e-13 permits ordinary floating comparisons.
 * Periodic extrema test deterministic ties and preservation of original indices through phase two.
 */
template <boba::execution_space test_space>
void check_arg_reductions(bool& check, boba::index_t size)
{
  using reduction = boba::detail::reduction_t;
  boba::Vector<boba::host_space, double> input({size});
  auto input_view = input.view();
  double expected_min = boba::highest_value<double>();
  double expected_max = boba::lowest_value<double>();
  double expected_abs_max = boba::lowest_value<double>();
  double expected_transform_min = boba::highest_value<double>();
  boba::index_t min_index = 0, max_index = 0, abs_index = 0, transform_index = 0;
  for (boba::index_t i = 0; i < size; ++i)
  {
    const double value = static_cast<double>(i % 13) - 6.0;
    input_view(i) = value;
    if (value < expected_min)
    {
      expected_min = value;
      min_index = i;
    }
    if (expected_max < value)
    {
      expected_max = value;
      max_index = i;
    }
    if (expected_abs_max < std::abs(value))
    {
      expected_abs_max = std::abs(value);
      abs_index = i;
    }
    const double transformed = value * value + static_cast<double>(i % 5) + 3.0;
    if (transformed < expected_transform_min)
    {
      expected_transform_min = transformed;
      transform_index = i;
    }
  }
  const boba::Vector<test_space, double> backend_input(input);
  const auto [minimum, minimum_index] = backend_input.min_loc_reduce();
  const auto [maximum, maximum_index] = backend_input.max_loc_reduce();
  const auto [absolute_maximum, absolute_index] = backend_input.max_abs_loc_reduce();
  pass_or_fail(check, minimum - expected_min, 1.0e-13);
  pass_or_fail(check, maximum - expected_max, 1.0e-13);
  pass_or_fail(check, absolute_maximum - expected_abs_max, 1.0e-13);
  pass_or_fail_bool(check, minimum_index == min_index && maximum_index == max_index && absolute_index == abs_index);

  const auto [transformed_minimum, transformed_index] = boba::arg_transform_reduce<test_space, reduction::min>(size,
    [] __boba_host_device__(boba::index_t i, double a, double b)
    {
      return a * b + static_cast<double>(i % 5) + 3.0;
    }, backend_input.const_data(), backend_input.const_data());
  pass_or_fail(check, transformed_minimum - expected_transform_min, 1.0e-13);
  pass_or_fail_bool(check, transformed_index == transform_index);

  // No-array maps exercise index ranges without materializing an index array.
  const auto [last_index] = boba::multi_transform_reduce_indexed<test_space, reduction::max>(size,
    [] __boba_host_device__(boba::index_t i) { return boba::Array<boba::index_t, 1>{{i}}; });
  pass_or_fail_bool(check, last_index == (size > 0 ? size - 1 : 0));
  const auto [constant, first_index] = boba::arg_transform_reduce<test_space, reduction::max>(size,
    [] __boba_host_device__(boba::index_t) { return -7.0; });
  pass_or_fail(check, constant - (size > 0 ? -7.0 : boba::lowest_value<double>()), 1.0e-13);
  pass_or_fail_bool(check, first_index == 0);
}

/**
 * @brief Checks identities, NaNs, infinities, wide integers, interpolation, and SVD index thresholds.
 * @param check Accumulated status; exact integer/index checks and 1e-13 real tolerances are used.
 * NaNs are ignored, infinities remain valid candidates, and repeated extrema (including signed zeros)
 * select the first input.
 * Grid [0,1,4,6] has cell ranges [1,3,2]. Singular values [10,2,1,0.1] with relative threshold 0.1
 * retain two values because comparisons are strict; an absolute threshold above all values retains one.
 */
template <boba::execution_space test_space>
void check_arg_reduction_edges(bool& check)
{
  using reduction = boba::detail::reduction_t;
  boba::Vector<boba::host_space, double> input({4});
  auto input_view = input.view();
  input_view(0) = std::numeric_limits<double>::quiet_NaN();
  input_view(1) = std::numeric_limits<double>::infinity();
  input_view(2) = -std::numeric_limits<double>::infinity();
  input_view(3) = std::numeric_limits<double>::infinity();
  const boba::Vector<test_space, double> backend_input(input);
  const auto [minimum, min_index] = backend_input.min_loc_reduce();
  const auto [maximum, max_index] = backend_input.max_loc_reduce();
  pass_or_fail_bool(check, std::isinf(minimum) && minimum < 0.0 && min_index == 2);
  pass_or_fail_bool(check, std::isinf(maximum) && maximum > 0.0 && max_index == 1);
  const auto [nan_value, nan_index] = boba::arg_transform_reduce<test_space, reduction::min>(4,
    [] __boba_host_device__(boba::index_t) { return std::numeric_limits<double>::quiet_NaN(); });
  pass_or_fail(check, nan_value - boba::highest_value<double>(), 1.0e-13);
  pass_or_fail_bool(check, nan_index == 0);
  // A legitimate identity-valued candidate must retain its index rather than look like padding.
  const auto [identity_value, identity_index] = boba::arg_transform_reduce<test_space, reduction::min>(4,
    [] __boba_host_device__(boba::index_t i)
    {
      return i == 2 ? boba::highest_value<double>() : std::numeric_limits<double>::quiet_NaN();
    });
  pass_or_fail(check, identity_value - boba::highest_value<double>(), 1.0e-13);
  pass_or_fail_bool(check, identity_index == 2);
  const auto [max_identity_value, max_identity_index] = boba::arg_transform_reduce<test_space, reduction::max>(4,
    [] __boba_host_device__(boba::index_t i)
    {
      return i == 2 ? boba::lowest_value<double>() : std::numeric_limits<double>::quiet_NaN();
    });
  pass_or_fail(check, max_identity_value - boba::lowest_value<double>(), 1.0e-13);
  pass_or_fail_bool(check, max_identity_index == 2);
  /** @brief Produces tied signed zeros after two ignored NaNs, so the first valid index must win. */
  const auto signed_zero = [] __boba_host_device__(boba::index_t i)
  {
    return i < 2 ? std::numeric_limits<double>::quiet_NaN() : i == 2 ? -0.0 : 0.0;
  };
  const auto [minimum_zero, minimum_zero_index] = boba::arg_transform_reduce<test_space, reduction::min>(4, signed_zero);
  const auto [maximum_zero, maximum_zero_index] = boba::arg_transform_reduce<test_space, reduction::max>(4, signed_zero);
  pass_or_fail_bool(check, std::signbit(minimum_zero) && std::signbit(maximum_zero) &&
    minimum_zero_index == 2 && maximum_zero_index == 2);

  const auto [wide_value, wide_index] = boba::arg_transform_reduce<test_space, reduction::max>(4,
    [] __boba_host_device__(boba::index_t i)
    {
      return boba::highest_value<unsigned long long>() - (i == 2 ? 0ULL : 1ULL);
    });
  pass_or_fail_bool(check, wide_value == boba::highest_value<unsigned long long>() && wide_index == 2);

  // Complex magnitudes are real candidates; tied 6+8i and -6-8i must select their first index.
  boba::Vector<boba::host_space, boba::complex<double>> complex_input({4});
  auto complex_view = complex_input.view();
  complex_view(0) = {3.0, 4.0};
  complex_view(1) = {-3.0, -4.0};
  complex_view(2) = {6.0, 8.0};
  complex_view(3) = {-6.0, -8.0};
  const boba::Vector<test_space, boba::complex<double>> backend_complex(complex_input);
  const auto [magnitude, magnitude_index] = backend_complex.max_abs_loc_reduce();
  pass_or_fail(check, magnitude - 10.0, 1.0e-13);
  pass_or_fail_bool(check, magnitude_index == 2);

  boba::Vector<boba::host_space, double> grid({4});
  auto grid_view = grid.view();
  grid_view(0) = 0.0;
  grid_view(1) = 1.0;
  grid_view(2) = 4.0;
  grid_view(3) = 6.0;
  boba::Vector<test_space, double> backend_grid(grid);
  const auto [estimate, cell] = boba::tensor_interpolation_error_estimator(backend_grid);
  pass_or_fail(check, estimate - 3.0, 1.0e-13);
  pass_or_fail_bool(check, cell == 1);
  boba::Vector<test_space, double> empty_grid({0});
  const auto [empty_estimate, empty_cell] = boba::tensor_interpolation_error_estimator(empty_grid);
  pass_or_fail(check, empty_estimate - boba::lowest_value<double>(), 1.0e-13);
  pass_or_fail_bool(check, empty_cell == 0);

  input_view(0) = 10.0;
  input_view(1) = 2.0;
  input_view(2) = 1.0;
  input_view(3) = 0.1;
  boba::SVD<test_space, double> svd;
  svd.S = boba::Vector<test_space, double>(input);
  svd.tolerance_relative = 0.1;
  svd.tolerance_absolute = 0.0;
  svd.truncate_singular_values();
  pass_or_fail_bool(check, svd.significant_singular_values == 2 && svd.S.size() == 2);
  svd.S = boba::Vector<test_space, double>(input);
  svd.tolerance_absolute = 20.0;
  svd.truncate_singular_values();
  pass_or_fail_bool(check, svd.significant_singular_values == 1 && svd.S.size() == 1);
}

/**
 * @brief Verifies legacy callback reducers preserve seeds, index offsets, and single callback execution.
 * @param check Accumulated status.
 * Over indices [3,7), sum(i)=18, min(-i)=-6, and max(-i)=-3. A tied initial extremum retains its location.
 * Six complex contributions (1,2) plus seed (3,4) give (9,16); marker counts detect double invocation.
 * Integer-valued double results are exact; 1e-13 allows standard floating comparisons.
 */
void check_native_callback_reducers(bool& check)
{
  double sum = 11.0;
  boba::sum_reduce<space>(sum, 3_z, 7_z,
    [] __boba_host_device__(boba::index_t i, boba::sum_reducer_operator<double>& local)
    {
      local += static_cast<double>(i);
    });
  pass_or_fail(check, sum - 29.0, 1.0e-13);
  boba::sum_reduce<space>(sum, 7_z, 3_z,
    [] __boba_host_device__(boba::index_t, boba::sum_reducer_operator<double>& local) { local += 100.0; });
  pass_or_fail(check, sum - 29.0, 1.0e-13);

  double minimum = 100.0;
  boba::index_t min_index = 99;
  boba::min_loc_reduce<space>(minimum, min_index, 3_z, 7_z,
    [] __boba_host_device__(boba::index_t i, boba::min_loc_reducer_operator<double>& local)
    {
      local.minloc(-static_cast<double>(i), i);
    });
  pass_or_fail(check, minimum + 6.0, 1.0e-13);
  pass_or_fail_bool(check, min_index == 6);
  double maximum = -3.0;
  boba::index_t max_index = 99;
  boba::max_loc_reduce<space>(maximum, max_index, 3_z, 7_z,
    [] __boba_host_device__(boba::index_t i, boba::max_loc_reducer_operator<double>& local)
    {
      local.maxloc(-static_cast<double>(i), i);
    });
  pass_or_fail(check, maximum + 3.0, 1.0e-13);
  pass_or_fail_bool(check, max_index == 99);

  boba::min_reducer_value<double> direct_minimum(100.0);
  boba::loop<space>(3_z, 7_z, direct_minimum,
    [] __boba_host_device__(boba::index_t i, boba::min_reducer_operator<double>& local)
    {
      local.min(-static_cast<double>(i));
    });
  pass_or_fail(check, direct_minimum.getVal() + 6.0, 1.0e-13);

  boba::Vector<space, boba::index_t> markers({8});
  markers.fill_with_zeros();
  const auto markers_view = markers.view();
  boba::complex<double> complex_sum{3.0, 4.0};
  /** @brief Adds one complex contribution and increments the marker for this original index exactly once. */
  const auto complex_callback = [=] __boba_host_device__(boba::index_t i,
    boba::sum_reducer_operator<boba::complex<double>>& local)
  {
    local += boba::complex<double>{1.0, 2.0};
    markers_view(i) += 1;
  };
  boba::sum_reduce<space>(complex_sum, 2_z, 8_z, complex_callback);
  pass_or_fail(check, boba::real(complex_sum) - 9.0, 1.0e-13);
  pass_or_fail(check, boba::imag(complex_sum) - 16.0, 1.0e-13);
  const boba::Vector<boba::host_space, boba::index_t> host_markers(markers);
  const auto host_markers_view = host_markers.const_view();
  for (boba::index_t i = 0; i < host_markers.size(); ++i)
  {
    pass_or_fail_bool(check, host_markers_view(i) == (i < 2 ? 0_z : 1_z));
  }
}

/**
 * @brief Runs scalar, multi-output, location, and native callback reduction checks against independent references.
 * @param argc Number of command-line arguments.
 * @param argv Arguments, including optional -n input length.
 * @return final_check status after initializing and finalizing the BoBa runtime.
 */
int main(int argc, char* argv[])
{

  boba::splash();
  boba::init();
  std::cout << "Tests for reductions " << std::endl;

  BOBA_CALI_EXTERNAL_MARK

  checkpoint();
  bool check = true;

  ::boba::argparser args(argc, argv);

  size_t N = 20;

  args.add_optional_argument(N,
                             "-n",
                             "--resolution",
                             "Number of elements.");

  args.parse_check();

  check_transform_reductions(check, N);
  check_multi_transform_reductions<space>(check, N);
  check_arg_reductions<space>(check, N);
  check_arg_reduction_edges<space>(check);
  check_native_callback_reducers(check);
  check_migrated_reduction_edges(check);
  if constexpr (space != boba::host_space)
  {
    check_multi_transform_reductions<boba::host_space>(check, N);
    check_arg_reductions<boba::host_space>(check, N);
    check_arg_reduction_edges<boba::host_space>(check);
  }

  {
    std::cout << " sum_{i=0}^{N} i " << std::endl;
    size_t summation = 0;
    ::boba::sum_reduce<space>(summation, 0_z, N + 1, [=] __boba_host_device__(size_t i, boba::sum_reducer_operator<size_t>& _summation)
    {
      _summation += i;
    });

    size_t exact = (N * (N + 1)) / 2;
    boba_print(summation);
    boba_print(exact);
    pass_or_fail(check, exact - summation, 1.0e-13);
    std::cout << std::endl;
  }

  {
    std::cout << " sum_{i=0}^{N} i^2  " << std::endl;
    size_t summation = 0;
    ::boba::sum_reduce<space>(summation, 0_z, N + 1, [=] __boba_host_device__(size_t i, boba::sum_reducer_operator<size_t>& _summation)
    {
      _summation += i * i;
    });

    size_t exact = (N * (N + 1) * (2 * N + 1)) / 6;
    boba_print(summation);
    boba_print(exact);
    pass_or_fail(check, exact - summation, 1.0e-13);
    std::cout << std::endl;
  }

  {
    std::cout << " min_{i=0}^{N} 7 + (3-i)^2  " << std::endl;
    double minimum = ::boba::highest_value<double>();
    size_t index = 0;

    ::boba::min_loc_reduce<space>(
      minimum, index, 0_z, 20_z, [=] __boba_host_device__(::boba::reducer_index_t i, ::boba::min_loc_reducer_operator<double> & local_minloc)
    {
      local_minloc.minloc(7.0 + boba::pow(3.0 - i, 2.0), i);
    });

    boba_print(minimum);
    boba_print(index);
    pass_or_fail(check, minimum - 7.0, 1.0e-13);
    pass_or_fail(check, index - 3, 1.0e-13);
    std::cout << std::endl;
  }

  {
    std::cout << " Check log2(2^p) = p " << std::endl;

    constexpr size_t largest_r = 1000;
    constexpr size_t largest_i = ::boba::log2(largest_r);

    double maximum = ::boba::lowest_value<double>();
    size_t index = 0;

    ::boba::max_loc_reduce<space>(
      maximum, index, 0_z, largest_i, [=] __boba_host_device__(::boba::reducer_index_t i, ::boba::max_loc_reducer_operator<double> & local_maxloc)
    {
      double di = static_cast<double>(i);
      double r = ::boba::pow(2.0, di);
      double ii = ::boba::log2(r);
      double error_loc = ::boba::abs(di - ii);
      local_maxloc.maxloc(error_loc, i);
    });

    boba_print(maximum);
    boba_print(index);
    pass_or_fail(check, maximum, 1.0e-13);

    std::cout << std::endl;
  }

  {
    std::cout << " sum_{i=0}^{N} i using unary_sum_reduce implementations" << std::endl;
    boba::Vector<boba::host_space, double> reduction_vector({N});
    reduction_vector.fill_with_random();
    boba::Vector<boba::default_execution_space, double> device_reduction_vector(reduction_vector);
    auto cub_result = boba::unary_sum_reduce<0>(device_reduction_vector);

    auto device_result = boba::unary_sum_reduce<1>(device_reduction_vector);

    // Selector 2 retains source compatibility: manual GPU reduction or sequential host reduction, like selector 1.
    auto compatibility_result = boba::unary_sum_reduce<2>(device_reduction_vector);

    auto host_result = boba::unary_sum_reduce(reduction_vector);

    double tolerance = 0.1;
    pass_or_fail(check, device_result - host_result, tolerance);
    pass_or_fail(check, cub_result - host_result, tolerance);
    pass_or_fail(check, device_result - compatibility_result, tolerance);
    pass_or_fail(check, cub_result - compatibility_result, tolerance);
    pass_or_fail(check, compatibility_result - host_result, tolerance);
    std::cout << std::endl;
  }

  {
    std::cout << " unary_max_reduce implementations with negative values" << std::endl;
    boba::Vector<boba::host_space, double> reduction_vector({N});
    auto reduction_view = reduction_vector.view();
    for (boba::index_t i = 0; i < N; ++i)
    {
      reduction_view(i) = -static_cast<double>(N - i);
    }
    boba::Vector<boba::default_execution_space, double> device_reduction_vector(reduction_vector);

    auto cub_result = boba::unary_max_reduce<0>(device_reduction_vector);
    auto device_result = boba::unary_max_reduce<1>(device_reduction_vector);
    // Selector 2 must match selector 1 and the analytic maximum (-1), or the identity for empty input.
    auto compatibility_result = boba::unary_max_reduce<2>(device_reduction_vector);
    auto host_result = boba::unary_max_reduce(reduction_vector);
    double exact = N > 0 ? -1.0 : boba::lowest_value<double>();

    pass_or_fail(check, host_result - exact, 1.0e-13);
    pass_or_fail(check, cub_result - host_result, 1.0e-13);
    pass_or_fail(check, device_result - host_result, 1.0e-13);
    pass_or_fail(check, cub_result - device_result, 1.0e-13);
    pass_or_fail(check, cub_result - compatibility_result, 1.0e-13);
    pass_or_fail(check, device_result - compatibility_result, 1.0e-13);
    pass_or_fail(check, compatibility_result - host_result, 1.0e-13);
    std::cout << std::endl;
  }

  {
    std::cout << " unary_min_reduce implementations with positive values" << std::endl;
    boba::Vector<boba::host_space, double> reduction_vector({N});
    auto reduction_view = reduction_vector.view();
    for (boba::index_t i = 0; i < N; ++i)
    {
      reduction_view(i) = static_cast<double>(N - i);
    }
    boba::Vector<boba::default_execution_space, double> device_reduction_vector(reduction_vector);

    auto cub_result = boba::unary_min_reduce<0>(device_reduction_vector);
    auto device_result = boba::unary_min_reduce<1>(device_reduction_vector);
    // Selector 2 must match selector 1 and the analytic minimum (+1), or the identity for empty input.
    auto compatibility_result = boba::unary_min_reduce<2>(device_reduction_vector);
    auto host_result = boba::unary_min_reduce(reduction_vector);
    double exact = N > 0 ? 1.0 : boba::highest_value<double>();

    pass_or_fail(check, host_result - exact, 1.0e-13);
    pass_or_fail(check, cub_result - host_result, 1.0e-13);
    pass_or_fail(check, device_result - host_result, 1.0e-13);
    pass_or_fail(check, cub_result - device_result, 1.0e-13);
    pass_or_fail(check, cub_result - compatibility_result, 1.0e-13);
    pass_or_fail(check, device_result - compatibility_result, 1.0e-13);
    pass_or_fail(check, compatibility_result - host_result, 1.0e-13);
    std::cout << std::endl;
  }

  {
    std::cout << " norm_frobenius using reductions" << std::endl;
    boba::Vector<boba::host_space, double> reduction_vector({N});
    reduction_vector.fill_with_random();
    boba::Vector<boba::default_execution_space, double> device_reduction_vector(reduction_vector);
    auto vector_view = device_reduction_vector.const_view();

    auto device_result = boba::norm_frobenius(device_reduction_vector);

    // The retained force_naive template argument uses the same transformed sum of squares.
    auto compatibility_result = boba::norm_frobenius<true>(device_reduction_vector);

    auto host_result = boba::norm_frobenius(reduction_vector);

    double tolerance = 0.1;
    pass_or_fail(check, device_result - host_result, tolerance);
    pass_or_fail(check, compatibility_result - host_result, tolerance);
    std::cout << std::endl;
  }

  boba::finalize();
  return final_check(check);
}
