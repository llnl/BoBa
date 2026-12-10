// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

#include <limits>
#include <span>
#include <type_traits>

/*
  Mirrors test_boba_tensor_train and test_tt_pow for runtime order, with dense
  references and fixed-order parity checks. Extents and interface ranks differ.
*/

constexpr boba::execution_space space = boba::default_execution_space;
using runtime_tt = boba::TensorTrain<0, space, double>;
constexpr double error_tolerance = 1.0e-10;

template <typename function_t>
void check_invalid_input(bool& check, function_t function)
{
  bool rejected = false;
  try
  {
    function();
  }
  catch (const std::runtime_error&)
  {
    rejected = true;
  }
  pass_or_fail_bool(check, rejected);
}

template <size_t power>
void check_power(const runtime_tt& train, const boba::Vector<space, double>& dense, bool& check)
{
  auto expected = dense;
  auto expected_view = expected.view();
  boba::loop<space, 1>(expected.size(), [=] __boba_host_device__(size_t i)
  {
    const double value = expected_view(i);
    double result = 1.0;
    for (size_t p = 0; p < power; p++)
    {
      result *= value;
    }
    expected_view(i) = result;
  });
  const auto direct = boba::elementwise_power<power>(train, false);
  const auto iterative = boba::elementwise_power<power>(train, true);
  pass_or_fail(check, boba::norm_difference_inf(direct.decompress(), expected), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(iterative.decompress(), expected), error_tolerance);
}

template <size_t dimension>
void check_runtime_parity(size_t resolution, bool& check)
{
  auto sizes = boba::filled_array<dimension>(resolution);
  for (size_t d = 0; d < dimension; d++)
  {
    sizes[d] += d;
  }
  const std::vector<boba::index_t> runtime_sizes(sizes.begin(), sizes.end());
  boba_print(dimension);

  boba::TensorTrain<dimension, space, double> fixed(sizes);
  for (size_t d = 0; d < dimension; d++)
  {
    const size_t left_rank = d == 0 ? 1_z : 2_z + (d - 1) % 2;
    const size_t right_rank = d + 1 == dimension ? 1_z : 2_z + d % 2;
    fixed.cores[d].resize({left_rank, sizes[d], right_rank});
    auto core_view = fixed.cores[d].view();
    boba::loop<space, 3>(core_view.sizes(), [=] __boba_host_device__(boba::Array<size_t, 3> mid)
    {
      core_view(mid) = (0.1 + 0.03 * static_cast<double>(mid[0]) +
                        0.02 * static_cast<double>(mid[1]) - 0.01 * static_cast<double>(mid[2]));
    });
  }
  const auto tensor = fixed.decompress();
  boba::Vector<space, double> dense({tensor.size()});
  dense.reshape(tensor);

  runtime_tt train;
  pass_or_fail_bool(check, train.get_dimension() == 0);
  train.resize(runtime_sizes);
  train.compress(tensor);
  pass_or_fail_bool(check, train.get_dimension() == dimension);
  pass_or_fail_bool(check, train.sizes() == runtime_sizes);
  pass_or_fail_bool(check, train.ranks().size() == dimension + 1);
  pass_or_fail_bool(check, train.get_ranks_left().size() == dimension);
  pass_or_fail_bool(check, train.get_ranks_right().size() == dimension);
  pass_or_fail(check, boba::norm_difference_inf(train.decompress(), dense), error_tolerance);

  const auto flattened_train = boba::compress_to_TensorTrain(dense, runtime_sizes);
  const auto shaped_train = boba::compress_to_TensorTrain(tensor, runtime_sizes);
  pass_or_fail(check, boba::norm_difference_frobenius(train, flattened_train), error_tolerance);
  pass_or_fail(check, boba::norm_difference_frobenius(train, shaped_train), error_tolerance);

  runtime_tt manual(runtime_sizes);
  for (size_t d = 0; d < dimension; d++)
  {
    manual.cores[d] = fixed.cores[d];
  }
  pass_or_fail(check, boba::norm_difference_inf(manual.decompress(), dense), error_tolerance);
  pass_or_fail(check, boba::norm_frobenius(manual) - boba::norm_frobenius(dense), error_tolerance);
  pass_or_fail(check, boba::inner_product(train, manual) - boba::elementwise_product(dense, dense).sum_reduce(), error_tolerance);
  const auto fixed_left_ranks = fixed.get_ranks_left();
  pass_or_fail_bool(check, manual.get_ranks_left() == std::vector<size_t>(fixed_left_ranks.begin(), fixed_left_ranks.end()));

  auto indices = runtime_sizes;
  for (auto& index : indices)
  {
    index--;
  }
  boba::Tensor<dimension, boba::host_space, double> host_tensor(tensor);
  pass_or_fail(check, train.unroll_value(indices) - host_tensor(sizes - boba::filled_array<dimension>(1_z)), error_tolerance);

  auto ones = runtime_tt(runtime_sizes);
  ones.fill_with(1.0);
  auto expected_ones = dense;
  expected_ones.fill_with(1.0);
  pass_or_fail(check, boba::norm_difference_inf(ones.decompress(), expected_ones), error_tolerance);
  auto zeros = runtime_tt(runtime_sizes);
  zeros.compress(0.0 * dense);
  pass_or_fail(check, boba::norm_frobenius(zeros), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf((train + ones).decompress(), dense + expected_ones), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf((train - ones).decompress(), dense - expected_ones), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf((-train).decompress(), -dense), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf((2.0 * train).decompress(), 2.0 * dense), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(boba::elementwise_product(train, manual).decompress(), boba::elementwise_product(dense, dense)), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(boba::elementwise_square(manual).decompress(), boba::elementwise_product(dense, dense)), error_tolerance);

  auto copy = manual;
  copy.multiply_scalars(std::vector<double>(dimension, 2.0));
  pass_or_fail(check, boba::norm_difference_inf(copy.decompress(), static_cast<double>(boba::pow(2_z, dimension)) * dense), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(manual.decompress(), dense), error_tolerance);
  copy = manual;
  copy.orthogonalize();
  pass_or_fail(check, boba::norm_difference_inf(copy.decompress(), dense), error_tolerance);
  copy.round();
  pass_or_fail(check, boba::norm_difference_inf(copy.decompress(), dense), error_tolerance);

  auto rank_limited = ones + ones;
  rank_limited.max_ranks.assign(dimension + 1, 1_z);
  rank_limited.round();
  for (auto rank : rank_limited.ranks())
  {
    pass_or_fail_bool(check, rank == 1);
  }
  pass_or_fail(check, boba::norm_difference_inf(rank_limited.decompress(), 2.0 * expected_ones), error_tolerance);

  const auto dense_cdf = boba::cumulative_sum(tensor);
  auto expected_cdf = dense;
  expected_cdf.reshape(dense_cdf);
  const auto cdf = boba::cumulative_sum(manual);
  pass_or_fail_bool(check, cdf.ranks() == manual.ranks());
  pass_or_fail(check, boba::norm_difference_inf(cdf.decompress(), expected_cdf), error_tolerance);
  boba::nan_check(manual);

  const std::vector<runtime_tt> sequence{train, 2.0 * train, 3.0 * train};
  const auto sum_vector = boba::sum_and_round(sequence);
  const auto sum_span = boba::sum_and_round(std::span<const runtime_tt>{sequence});
  const auto sum_list = boba::sum_and_round({train, 2.0 * train, 3.0 * train});
  pass_or_fail(check, boba::norm_difference_inf(sum_vector.decompress(), 6.0 * dense), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(sum_span.decompress(), 6.0 * dense), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(sum_list.decompress(), 6.0 * dense), error_tolerance);

  for (size_t position = 0; position <= dimension; position++)
  {
    const auto inserted = manual.insert_dimension(position);
    pass_or_fail_bool(check, inserted.get_dimension() == dimension + 1);
    pass_or_fail(check, boba::norm_difference_inf(inserted.decompress(), dense), error_tolerance);
    const auto merged = inserted.partial_decompress(position == 0 ? 1 : position);
    pass_or_fail_bool(check, merged.get_dimension() == dimension);
    pass_or_fail(check, boba::norm_difference_inf(merged.decompress(), dense), error_tolerance);
  }

  auto start = runtime_sizes;
  auto end = runtime_sizes;
  for (auto& index : start)
  {
    index = 1;
  }
  const auto crop = train.unroll_subtensor(start, end);
  boba::Vector<space, double> expected_crop({crop.size()});
  auto crop_view = expected_crop.view();
  const auto tensor_view = tensor.const_view();
  const boba::Multiindexer<dimension> crop_indexer(sizes - boba::filled_array<dimension>(1_z));
  boba::loop<space, 1>(expected_crop.size(), [=] __boba_host_device__(size_t i)
  {
    crop_view(i) = tensor_view(crop_indexer.multiindex(i) + boba::filled_array<dimension>(1_z));
  });
  pass_or_fail(check, boba::norm_difference_inf(crop, expected_crop), error_tolerance);
  runtime_tt subtrain;
  auto crop_sizes = runtime_sizes;
  for (auto& extent : crop_sizes)
  {
    extent--;
  }
  subtrain.resize(crop_sizes);
  subtrain.compress(crop);
  auto reconstructed = zeros;
  reconstructed.add_subtrain(subtrain, start);
  pass_or_fail(check, boba::norm_difference_inf(reconstructed.unroll_subtensor(start, end), expected_crop), error_tolerance);

  const auto transformed = train.apply_function_elementwise(
    [] __boba_host_device__(double x)
  {
    return x * x + 1.0;
  },
    std::vector<size_t>(dimension, 2_z));
  pass_or_fail(check, boba::norm_difference_inf(transformed.decompress(), boba::elementwise_product(dense, dense) + expected_ones), error_tolerance);

  check_power<0>(manual, dense, check);
  check_power<1>(manual, dense, check);
  check_power<2>(manual, dense, check);
  check_power<3>(manual, dense, check);
  check_power<4>(manual, dense, check);
}

void check_factors_and_invalid_inputs(bool& check)
{
  std::vector<boba::Vector<space, double>> factors;
  factors.emplace_back(boba::Array<size_t, 1>{3});
  factors.emplace_back(boba::Array<size_t, 1>{4});
  factors[0].fill_with(2.0);
  factors[1].set_to_basis({1});
  const auto train = boba::make_tt_from_vectors(factors);
  const auto expected = boba::tensor_product(factors[0], factors[1]);
  pass_or_fail(check, boba::norm_difference_inf(train.decompress(), expected), error_tolerance);

  check_invalid_input(check, [&]
  {
    runtime_tt empty;
    boba::norm_frobenius(empty);
  });
  check_invalid_input(check, [&]
  {
    runtime_tt invalid(std::vector<size_t>{});
  });
  check_invalid_input(check, [&]
  {
    runtime_tt invalid({2, 0});
  });
  check_invalid_input(check, [&]
  {
    boba::elementwise_product(train, runtime_tt({3}));
  });
  check_invalid_input(check, [&]
  {
    boba::elementwise_product(train, runtime_tt({3, 5}));
  });
  check_invalid_input(check, [&]
  {
    boba::sum_and_round(std::vector<runtime_tt>{});
  });
  auto invalid = train;
  invalid.cores.back().fill_with(std::numeric_limits<double>::quiet_NaN());
  check_invalid_input(check, [&]
  {
    boba::nan_check(invalid);
  });
}

void check_many_cores_and_zero_ranks(bool& check)
{
  runtime_tt train(std::vector<size_t>(40, 1_z));
  for (size_t d = 0; d < train.get_dimension(); d++)
  {
    train.cores[d].resize({d == 0 ? 1_z : 2_z, 1_z, d + 1 == train.get_dimension() ? 1_z : 2_z});
    train.cores[d].fill_with(0.5);
  }
  boba::Vector<space, double> expected({1});
  expected.fill_with(0.25);
  const auto product = boba::elementwise_product(train, train);
  pass_or_fail(check, boba::norm_difference_inf(product.decompress(), expected), error_tolerance);
  pass_or_fail(check, boba::norm_frobenius(train) - 0.5, error_tolerance);

  runtime_tt zero_rank({3, 4});
  zero_rank.cores[0].resize({1, 3, 0});
  zero_rank.cores[1].resize({0, 4, 1});
  expected.resize(12_z);
  expected.fill_with_zeros();
  const auto zero_product = boba::elementwise_product(zero_rank, zero_rank);
  const auto zero_square = boba::elementwise_square(zero_rank);
  const auto zero_power = boba::elementwise_power_direct<3>(zero_rank);
  pass_or_fail(check, boba::norm_difference_inf(zero_product.decompress(), expected), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(zero_square.decompress(), expected), error_tolerance);
  pass_or_fail(check, boba::norm_difference_inf(zero_power.decompress(), expected), error_tolerance);
}

template <typename real_t>
void check_fft(bool& check)
{
  using complex_t = boba::complex<real_t>;
  boba::TensorTrain<0, space, complex_t> train({3, 4});
  for (auto& core : train.cores)
  {
    auto core_view = core.view();
    boba::loop<space, 1>(core.size(), [=] __boba_host_device__(size_t i)
    {
      core_view(i) = complex_t{static_cast<real_t>(i + 1), static_cast<real_t>(0.5)};
    });
  }
  boba::Tensor<2, space, complex_t> dense({3, 4});
  dense.reshape(train.decompress());
  const double tolerance = std::is_same_v<real_t, float> ? 1.0e-4 : error_tolerance;
  boba::TensorTrain<0, space, complex_t> single_mode({3});
  single_mode.fill_with(complex_t{static_cast<real_t>(1), static_cast<real_t>(2)});
  const auto difference_norm = boba::norm_difference_frobenius(single_mode, single_mode * complex_t{static_cast<real_t>(0)});
  static_assert(std::is_same_v<std::remove_cv_t<decltype(difference_norm)>, real_t>);
  pass_or_fail(check, difference_norm - boba::sqrt(static_cast<real_t>(15)), tolerance);
  for (size_t axis = 0; axis < train.get_dimension(); axis++)
  {
    const auto transformed = boba::fft_along_dimension(train, axis, boba::fft_operation::forward);
    const auto dense_fft = boba::fft_along_dimension<2, space, real_t>(dense, axis, boba::fft_operation::forward);
    auto expected = train.decompress();
    expected.reshape(dense_fft);
    pass_or_fail(check, boba::norm_difference_inf(transformed.decompress(), expected), tolerance);
    const auto restored = boba::fft_along_dimension(transformed, axis, boba::fft_operation::backward);
    pass_or_fail(check, boba::norm_difference_inf(restored.decompress(), train.decompress()), tolerance);
  }
  check_invalid_input(check, [&]
  {
    const auto invalid = boba::fft_along_dimension(train, 2, boba::fft_operation::forward);
  });
}

int main(int argc, char* argv[])
{
  boba::splash();
  boba::init();
  BOBA_CALI_EXTERNAL_MARK
  bool check = true;
  size_t resolution = 3;
  boba::argparser args(argc, argv);
  args.add_optional_argument(resolution, "-n", "--resolution", "Smallest physical extent (at least two).");
  args.parse_check();
  boba_always_assert_ge(resolution, 2_z, "Cropped tests need at least two entries per axis");

  check_runtime_parity<1>(resolution, check);
  check_runtime_parity<2>(resolution, check);
  check_runtime_parity<3>(resolution, check);
  check_runtime_parity<4>(resolution, check);
  check_runtime_parity<5>(resolution, check);
  check_factors_and_invalid_inputs(check);
  check_many_cores_and_zero_ranks(check);
  check_fft<double>(check);
  check_fft<float>(check);

  boba::finalize();
  return final_check(check);
}
