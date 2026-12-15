// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

#include <atomic>
#include <random>

/*
  Tests BoBa's implementation of the TT-Cross algorithm
*/

constexpr boba::execution_space space = ::boba::default_execution_space;
constexpr boba::execution_space host_space = ::boba::host_space;
constexpr boba::tictoc_units tictoc_units = boba::tictoc_units::microseconds;

boba::Vector<space, double> make_one(size_t N)
{
  ::boba::Vector<space, double> one({N});
  one.fill_with(1.0);
  return one;
}

boba::Vector<space, double> make_i_vec(size_t N)
{
  ::boba::Vector<space, double> i_vec({N});
  auto i_vec_view = i_vec.view();
  ::boba::detail::loop<boba::default_execution_space>(0, N, [=] __boba_host_device__(size_t i)
  {
    i_vec_view(i) = static_cast<double>(i);
  });
  return i_vec;
}

template <typename data_t>
void test_dynamic_entry_evaluation(bool& check)
{
  boba::TensorTrain<3, host_space, data_t> input({3, 4, 2});
  input.cores[0].resize({1, 3, 3});
  input.cores[1].resize({3, 4, 2});
  input.cores[2].resize({2, 2, 1});
  std::mt19937_64 generator(42);
  for (auto& core : input.cores)
  {
    core.fill_with_random(generator);
  }
  const auto dense = input.decompress();
  const auto dense_view = dense.const_view();
  const boba::DynamicTensorTrainView<3, data_t> input_view(input);
  double error = 0.0;
  for (size_t k = 0; k < dense_view.size(); ++k)
  {
    error = boba::max(error, boba::abs(input_view.unroll_value(dense_view.multiindex(k)) - dense_view(k)));
    error = boba::max(error, boba::abs(input_view.unroll_value(k) - dense_view(k)));
  }
  pass_or_fail(check, error, 1.0e-12);

  boba::TensorTrain<1, host_space, data_t> single_site({3});
  single_site.cores[0].fill_with_random(generator);
  const auto single_site_core = single_site.cores[0].const_view();
  const boba::DynamicTensorTrainView<1, data_t> single_site_view(single_site);
  for (size_t k = 0; k < single_site.sizes(0); ++k)
  {
    pass_or_fail(check, boba::abs(single_site_view.unroll_value(k) - single_site_core(k)), 1.0e-12);
  }
}

void benchmark_cross(bool& check, size_t N, size_t repetitions, bool tt_input, bool deim, size_t kickrank)
{
  BOBA_CALI_EXTERNAL_MARK

  constexpr size_t dimension = 4;
  const boba::Array<size_t, dimension> sizes{N, N + 1, N + 2, N + 3};
  boba::TensorTrain<dimension, host_space, double> input(sizes);
  input.cores[0].resize({1, sizes[0], 2});
  input.cores[1].resize({2, sizes[1], 2});
  input.cores[2].resize({2, sizes[2], 2});
  input.cores[3].resize({2, sizes[3], 1});
  for (size_t d = 0; d < dimension; ++d)
  {
    auto core_view = input.cores[d].view();
    const double scale = 1.0 / static_cast<double>(sizes[d]);
    boba::loop<host_space, 1>(core_view.size(), [=] __boba_host_device__(size_t k)
    {
      auto [left, mode, right] = core_view.multiindex(k);
      const double x = scale * static_cast<double>(mode);
      if (d == 0)
      {
        core_view(k) = right == 0 ? 1.0 : x;
      }
      else if (d == dimension - 1)
      {
        core_view(k) = left == 0 ? 1.0 + x : 1.0;
      }
      else
      {
        core_view(k) = left == right ? 1.0 : (left == 0 ? x : 0.0);
      }
    });
  }
  const boba::DynamicTensorTrainView<dimension, double> input_view(input);
  auto exact = [=](boba::Array<size_t, dimension> indices)
  {
    double value = 1.0;
    for (size_t d = 0; d < dimension; ++d)
    {
      value += static_cast<double>(indices[d]) / static_cast<double>(sizes[d]);
    }
    return 1.0 / value;
  };
  auto function = [=](boba::Array<size_t, dimension> indices)
  {
    return 1.0 / input_view.unroll_value(indices);
  };
  boba::TensorTrain<dimension, host_space, double> initial_guess(sizes);
  std::mt19937_64 initial_generator(42);
  for (auto& core : initial_guess.cores)
  {
    core.fill_with_random(initial_generator);
  }
  boba::DMRGCross<double> cross;
  cross.kickrank = kickrank;
  cross.submatrix_selection_type = deim ? boba::DMRGCross<double>::SubmatrixSelectionType::DEIM
                                       : boba::DMRGCross<double>::SubmatrixSelectionType::MAXVOL;
  double total_ms = 0.0;
  boba::TicToc<tictoc_units> timer;
  for (size_t repetition = 0; repetition < repetitions; ++repetition)
  {
    std::mt19937_64 generator(123);
    timer.tic();
    auto result = tt_input ? cross.apply(initial_guess, function, generator)
                           : cross.apply(initial_guess, exact, generator);
    const double elapsed_ms = static_cast<double>(timer.timing()) / 1000.0;
    total_ms += elapsed_ms;
    boba::DynamicTensorTrainView<dimension, double> result_view(result);
    std::mt19937_64 sample_generator(456);
    double relative_error = 0.0;
    for (size_t sample = 0; sample < 256; ++sample)
    {
      boba::Array<size_t, dimension> indices;
      for (size_t d = 0; d < dimension; ++d)
      {
        indices[d] = sample_generator() % sizes[d];
      }
      const double expected = exact(indices);
      relative_error = boba::max(relative_error, boba::abs(result_view.unroll_value(indices) - expected) / expected);
    }
    std::cout << "cross_benchmark repetition=" << repetition << " ms=" << elapsed_ms
              << " sampled_relative_error=" << relative_error << " ranks=" << result.ranks() << '\n';
    pass_or_fail(check, relative_error, 2.0e-6);
  }
  std::cout << "cross_benchmark mean_ms=" << total_ms / static_cast<double>(repetitions) << '\n';
}

int main(int argc, char* argv[])
{

  boba::splash();
  boba::init();
  boba_print("Tests for BoBa's DMRGCross implementations");

  BOBA_CALI_EXTERNAL_MARK

  bool check = true;

  size_t N = 4;
  size_t repetitions = 3;
  size_t kickrank = 2;
  bool benchmark = false;
  bool tt_input = false;
  bool deim = false;
  boba::argparser args(argc, argv);
  args.add_optional_argument(N, "-N", "--resolution", "First mode size for the cross benchmark.");
  args.add_optional_argument(repetitions, "-R", "--repetitions", "Number of seeded benchmark repetitions.");
  args.add_optional_argument(kickrank, "-K", "--kickrank", "Cross benchmark enrichment rank.");
  args.add_optional_argument(benchmark, "-B", "--benchmark", "Run the four-dimensional reciprocal benchmark.");
  args.add_optional_argument(tt_input, "-I", "--tt-input", "Evaluate the benchmark function through a tensor train.");
  args.add_optional_argument(deim, "-D", "--deim", "Use DEIM in the cross benchmark.");
  args.parse_check();
  if (benchmark)
  {
    boba_always_assert(N > 0 && repetitions > 0, "Benchmark sizes and repetitions must be positive.");
    benchmark_cross(check, N, repetitions, tt_input, deim, kickrank);
    boba::finalize();
    return final_check(check);
  }

  test_dynamic_entry_evaluation<double>(check);
  test_dynamic_entry_evaluation<std::complex<double>>(check);

  boba::Array<size_t, 3> sizes{N, N + 7, N + 3};

  // Baseline
  // Make a function f = f(i, j, k) = i + j + k
  // Fill tensor with function
  auto function = [=](::boba::Array<size_t, 3> ijk)
  {
    return ::boba::sum(ijk);
  };
  ::boba::Tensor<3, host_space, double> function_tensor(sizes);
  {
    auto function_tensor_view = function_tensor.view();

    ::boba::detail::loop<boba::default_execution_space>(0, function_tensor_view.size(), [=] __boba_host_device__(size_t I)
    {
      auto mid = function_tensor_view.multiindex(I);
      function_tensor_view(I) = function(mid);
    });
  }
  auto function_norm = ::boba::norm_inf(function_tensor);

  // Example 1 - MAXVOL (default)
  // Make a function f = f(i, j, k) = i + j + k
  // Use cross to make tt approximating f
  {
    std::cout << "\n=== Example 1: DMRGCross with MAXVOL (default) ===" << std::endl;

    ::boba::TensorTrain<3, host_space, double> tt_initial_guess(sizes);
    tt_initial_guess.fill_with_zeros();

    checkpoint();
    tt_initial_guess.cores[0].resize({1, sizes[0], 1});
    tt_initial_guess.cores[1].resize({1, sizes[1], 3});
    tt_initial_guess.cores[2].resize({3, sizes[2], 1});
    tt_initial_guess.cores[0].fill_with_random();
    tt_initial_guess.cores[1].fill_with_random();
    tt_initial_guess.cores[2].fill_with_random();

    boba::DMRGCross<double> make_tt_from_arbitrary_function;
    // Set to MAXVOL (if unset, this is currently the default)
    make_tt_from_arbitrary_function.submatrix_selection_type =
      boba::DMRGCross<double>::SubmatrixSelectionType::MAXVOL;

    auto ytt = make_tt_from_arbitrary_function.apply(tt_initial_guess, function);
    ytt.rename("ytt");
    auto ytt_decompress = ytt.decompress();
    auto ytt_decompress_view = ytt_decompress.const_view();

    // Validate ytt
    double error = ::boba::lowest_value<double>();
    size_t index = 0;

    ::boba::max_loc_reduce<boba::default_execution_space>(
      error, index, 0_z, ytt_decompress_view.size(), [=] __boba_host_device__(::boba::reducer_index_t index_A, ::boba::max_loc_reducer_operator<double> & local_error)
    {
      const size_t index_A_size = static_cast<size_t>(index_A);
      auto mid_A = ytt_decompress_view.multiindex(index_A_size);

      double expected = function(mid_A);
      double computed = ytt_decompress_view(index_A_size);
      double error_loc = ::boba::abs(computed - expected);
      local_error.maxloc(error_loc, index_A);
    });

    double error_inf_norm = error / function_norm;

    std::cout << "MAXVOL Error (inf norm): " << error_inf_norm << std::endl;
    pass_or_fail(check, error_inf_norm, 1.0e-9);
  }

  // Example 2 - MAXVOL (default)
  // Make a function f = f(x) = x
  // Make a tt xtt = i + j + k
  // Use cross to make a tensor train approximating f(xtt)
  {
    std::cout << "\n=== Example 2: DMRGCross with MAXVOL on tensor train input ===" << std::endl;

    ::boba::TensorTrain<3, host_space, double> tt_initial_guess(sizes);
    tt_initial_guess.fill_with_zeros();

    tt_initial_guess.cores[0].resize({1, sizes[0], 2});
    tt_initial_guess.cores[1].resize({2, sizes[1], 3});
    tt_initial_guess.cores[2].resize({3, sizes[2], 1});

    tt_initial_guess.cores[0].fill_with_random();
    tt_initial_guess.cores[1].fill_with_random();
    tt_initial_guess.cores[2].fill_with_random();

    auto input_tt =
      ::boba::make_tt_from_vectors<3, space, double>({make_i_vec(sizes[0]), make_one(sizes[1]), make_one(sizes[2])}) + ::boba::make_tt_from_vectors<3, space, double>({make_one(sizes[0]), make_i_vec(sizes[1]), make_one(sizes[2])}) + ::boba::make_tt_from_vectors<3, space, double>({make_one(sizes[0]), make_one(sizes[1]), make_i_vec(sizes[2])});

    boba::DynamicTensorTrainView<3, double> input_tt_view(input_tt);

    auto cross_func = [=](::boba::Array<size_t, 3> ijk)
    {
      return input_tt_view.unroll_value(ijk);
    };

    boba::DMRGCross<double> apply_tt_to_arbitrary_function;
    apply_tt_to_arbitrary_function.submatrix_selection_type =
      boba::DMRGCross<double>::SubmatrixSelectionType::MAXVOL;

    auto ytt = apply_tt_to_arbitrary_function.apply(tt_initial_guess, cross_func);
    ytt.rename("ytt");
    auto ytt_decompress = ytt.decompress();
    auto ytt_decompress_view = ytt_decompress.const_view();

    // Validate ytt
    double error_inf_norm = ::boba::lowest_value<double>();
    size_t index = 0;

    ::boba::max_loc_reduce<boba::default_execution_space>(
      error_inf_norm, index, 0_z, ytt_decompress_view.size(), [=] __boba_host_device__(::boba::reducer_index_t index_A, ::boba::max_loc_reducer_operator<double> & local_error)
    {
      const size_t index_A_size = static_cast<size_t>(index_A);
      auto mid_A = ytt_decompress_view.multiindex(index_A_size);
      double expected = boba::sum(mid_A);
      double computed = ytt_decompress_view(index_A_size);
      double error_loc = ::boba::abs(computed - expected);
      local_error.maxloc(error_loc, index_A);
    });

    error_inf_norm /= function_norm;

    std::cout << "MAXVOL Error (inf norm): " << error_inf_norm << std::endl;
    pass_or_fail(check, error_inf_norm, 1.0e-9);
  }

  // Example 3 - DEIM
  // Make a function f = f(i, j, k) = i + j + k
  // Use cross with DEIM to make tt approximating f
  {
    std::cout << "\n=== Example 3: DMRGCross with DEIM ===" << std::endl;

    ::boba::TensorTrain<3, host_space, double> tt_initial_guess(sizes);
    tt_initial_guess.fill_with_zeros();

    checkpoint();
    tt_initial_guess.cores[0].resize({1, sizes[0], 1});
    tt_initial_guess.cores[1].resize({1, sizes[1], 3});
    tt_initial_guess.cores[2].resize({3, sizes[2], 1});
    tt_initial_guess.cores[0].fill_with_random();
    tt_initial_guess.cores[1].fill_with_random();
    tt_initial_guess.cores[2].fill_with_random();

    boba::DMRGCross<double> make_tt_from_arbitrary_function;
    // Set to DEIM
    make_tt_from_arbitrary_function.submatrix_selection_type =
      boba::DMRGCross<double>::SubmatrixSelectionType::DEIM;

    auto ytt = make_tt_from_arbitrary_function.apply(tt_initial_guess, function);
    ytt.rename("ytt_deim");
    auto ytt_decompress = ytt.decompress();
    auto ytt_decompress_view = ytt_decompress.const_view();

    // Validate ytt
    double error = ::boba::lowest_value<double>();
    size_t index = 0;

    ::boba::max_loc_reduce<boba::default_execution_space>(
      error, index, 0_z, ytt_decompress_view.size(), [=] __boba_host_device__(::boba::reducer_index_t index_A, ::boba::max_loc_reducer_operator<double> & local_error)
    {
      const size_t index_A_size = static_cast<size_t>(index_A);
      auto mid_A = ytt_decompress_view.multiindex(index_A_size);

      double expected = function(mid_A);
      double computed = ytt_decompress_view(index_A_size);
      double error_loc = ::boba::abs(computed - expected);
      local_error.maxloc(error_loc, index_A);
    });

    double error_inf_norm = error / function_norm;

    std::cout << "DEIM Error (inf norm): " << error_inf_norm << std::endl;
    pass_or_fail(check, error_inf_norm, 1.0e-9);
  }

  // Example 4 - DEIM
  // Make a function f = f(x) = x
  // Make a tt xtt = i + j + k
  // Use cross with DEIM to make a tensor train approximating f(xtt)
  {
    std::cout << "\n=== Example 4: DMRGCross with DEIM on tensor train input ===" << std::endl;

    ::boba::TensorTrain<3, host_space, double> tt_initial_guess(sizes);
    tt_initial_guess.fill_with_zeros();

    tt_initial_guess.cores[0].resize({1, sizes[0], 2});
    tt_initial_guess.cores[1].resize({2, sizes[1], 3});
    tt_initial_guess.cores[2].resize({3, sizes[2], 1});

    tt_initial_guess.cores[0].fill_with_random();
    tt_initial_guess.cores[1].fill_with_random();
    tt_initial_guess.cores[2].fill_with_random();

    auto input_tt =
      ::boba::make_tt_from_vectors<3, space, double>({make_i_vec(sizes[0]), make_one(sizes[1]), make_one(sizes[2])}) + ::boba::make_tt_from_vectors<3, space, double>({make_one(sizes[0]), make_i_vec(sizes[1]), make_one(sizes[2])}) + ::boba::make_tt_from_vectors<3, space, double>({make_one(sizes[0]), make_one(sizes[1]), make_i_vec(sizes[2])});

    boba::DynamicTensorTrainView<3, double> input_tt_view(input_tt);

    auto cross_func = [=](::boba::Array<size_t, 3> ijk)
    {
      return input_tt_view.unroll_value(ijk);
    };

    boba::DMRGCross<double> apply_tt_to_arbitrary_function;
    // Set to DEIM
    apply_tt_to_arbitrary_function.submatrix_selection_type =
      boba::DMRGCross<double>::SubmatrixSelectionType::DEIM;

    auto ytt = apply_tt_to_arbitrary_function.apply(tt_initial_guess, cross_func);
    ytt.rename("ytt_deim");
    auto ytt_decompress = ytt.decompress();
    auto ytt_decompress_view = ytt_decompress.const_view();

    // Validate ytt
    double error_inf_norm = ::boba::lowest_value<double>();
    size_t index = 0;

    ::boba::max_loc_reduce<boba::default_execution_space>(
      error_inf_norm, index, 0_z, ytt_decompress_view.size(), [=] __boba_host_device__(::boba::reducer_index_t index_A, ::boba::max_loc_reducer_operator<double> & local_error)
    {
      const size_t index_A_size = static_cast<size_t>(index_A);
      auto mid_A = ytt_decompress_view.multiindex(index_A_size);
      double expected = boba::sum(mid_A);
      double computed = ytt_decompress_view(index_A_size);
      double error_loc = ::boba::abs(computed - expected);
      local_error.maxloc(error_loc, index_A);
    });

    error_inf_norm /= function_norm;

    std::cout << "DEIM Error (inf norm): " << error_inf_norm << std::endl;
    pass_or_fail(check, error_inf_norm, 1.0e-9);
  }

  // The end bond is sampled once per turn, including the single bond of a two-site train.
  {
    std::atomic<size_t> evaluations{0};
    auto constant_function = [&](auto)
    {
      evaluations.fetch_add(1, std::memory_order_relaxed);
      return 1.0;
    };

    ::boba::TensorTrain<3, host_space, double> initial_guess({2, 2, 2});
    initial_guess.fill_with(1.0);
    boba::DMRGCross<double> cross;
    cross.kickrank = 0;
    cross.max_sweeps = 2;
    cross.convergence_tolerance = 0.0;
    auto result = cross.apply(initial_guess, constant_function);
    pass_or_fail_bool(check, evaluations.load() == 12);
    pass_or_fail(check, ::boba::norm_difference_frobenius(result.decompress(), initial_guess.decompress()), 1.0e-9);

    evaluations.store(0);
    ::boba::TensorTrain<4, host_space, double> four_site_guess({2, 2, 2, 2});
    four_site_guess.fill_with(1.0);
    auto four_site_result = cross.apply(four_site_guess, constant_function);
    pass_or_fail_bool(check, evaluations.load() == 20);
    pass_or_fail(check, ::boba::norm_difference_frobenius(four_site_result.decompress(), four_site_guess.decompress()), 1.0e-9);

    evaluations.store(0);
    ::boba::TensorTrain<2, host_space, double> two_site_guess({2, 2});
    two_site_guess.fill_with(1.0);
    auto two_site_result = cross.apply(two_site_guess, constant_function);
    pass_or_fail_bool(check, evaluations.load() == 4);
    pass_or_fail(check, ::boba::norm_difference_frobenius(two_site_result.decompress(), two_site_guess.decompress()), 1.0e-9);

    cross.convergence_tolerance = 1.0e-7;
    auto zero_result = cross.apply(initial_guess, [](auto) { return 0.0; });
    pass_or_fail(check, ::boba::norm_frobenius(zero_result.decompress()), 1.0e-12);
  }

  {
    const ::boba::Array<size_t, 4> four_site_sizes{2, 3, 2, 3};
    ::boba::TensorTrain<4, host_space, double> initial_guess(four_site_sizes);
    std::mt19937_64 random_generator(42);
    for (auto& core : initial_guess.cores)
    {
      core.fill_with_random(random_generator);
    }
    auto additive_function = [](::boba::Array<size_t, 4> indices)
    {
      return 1.0 + static_cast<double>(::boba::sum(indices));
    };

    ::boba::Tensor<4, host_space, double> expected(four_site_sizes);
    auto expected_view = expected.view();
    ::boba::loop<host_space, 1>(expected_view.size(), [=] __boba_host_device__(size_t i)
    {
      expected_view(i) = additive_function(expected_view.multiindex(i));
    });

    boba::DMRGCross<double> cross;
    auto result = cross.apply(initial_guess, additive_function, random_generator);
    auto relative_error = ::boba::norm_difference_frobenius(result.decompress(), expected) /
                          ::boba::norm_frobenius(expected);
    pass_or_fail(check, relative_error, 1.0e-9);
  }

  std::cout << "\n=== Summary ===" << std::endl;
  std::cout << "Both MAXVOL and DEIM submatrix selection algorithms tested successfully" << std::endl;

  boba::finalize();
  return final_check(check);
}
