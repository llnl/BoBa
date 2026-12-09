// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

constexpr boba::execution_space space = boba::default_execution_space;

template <size_t dimension, typename compressed_t>
void check_linear_prefix_sum(bool& check, const compressed_t& input, const compressed_t& result,
                            const boba::Tensor<dimension, space, double>& original,
                            const boba::Tensor<dimension, space, double>& exact)
{
  const auto error = boba::norm_difference_frobenius(exact, result.decompress());
  const auto exact_norm = boba::norm_frobenius(exact);
  const auto relative_error = error / (exact_norm > 0.0 ? exact_norm : 1.0);

  pass_or_fail_bool(check, result.sizes() == original.sizes());
  pass_or_fail_bool(check, result.name() == input.name() + "_linear_prefix_sum");
  pass_or_fail(check, relative_error, 1.0e-12);
  pass_or_fail(check, boba::norm_difference_frobenius(original, input.decompress()), 1.0e-12);
}

template <size_t dimension>
void test_cpd_linear_prefix_sum(
  bool& check, const boba::CanonicalPolyadicDecomposition<dimension, space, double>& input,
  const boba::Tensor<dimension, space, double>& original,
  const boba::Tensor<dimension, space, double>& exact)
{
  const auto cpd_result = boba::linear_prefix_sum(input);
  pass_or_fail_bool(check, cpd_result.rank() == dimension * input.rank());
  check_linear_prefix_sum(check, input, cpd_result, original, exact);
}

template <size_t dimension>
void test_tucker_linear_prefix_sum(
  bool& check, const boba::Tucker<dimension, space, double>& input,
  const boba::Tensor<dimension, space, double>& original,
  const boba::Tensor<dimension, space, double>& exact)
{
  const auto tucker_result = boba::linear_prefix_sum(input);
  boba::Array<boba::index_t, dimension> expected_ranks;
  size_t addition_core_entries = input.R_core.size();
  for (size_t d = 0; d < dimension; ++d)
  {
    expected_ranks[d] = (d == 0 ? 1_z : 2_z) * input.get_ranks(d)
      + (d + 1 < dimension ? 1_z : 0_z);
    addition_core_entries *= dimension;
    pass_or_fail_bool(check, tucker_result.get_ranks(d) == expected_ranks[d]);
  }
  pass_or_fail_bool(check, tucker_result.R_core.sizes() == expected_ranks);
  pass_or_fail_bool(check, tucker_result.R_core.size() <= addition_core_entries);
  std::cout << " Tucker prefix sum core entries: input=" << input.R_core.size()
            << ", addition=" << addition_core_entries
            << ", shared_basis=" << tucker_result.R_core.size() << std::endl;
  check_linear_prefix_sum(check, input, tucker_result, original, exact);
}

template <size_t dimension>
void test_linear_prefix_sum_case(bool& check, const boba::Array<boba::index_t, dimension>& sizes)
{
  using tucker_t = boba::Tucker<dimension, space, double>;
  using cpd_t = boba::CanonicalPolyadicDecomposition<dimension, space, double>;

  tucker_t tucker_input(sizes);
  tucker_input.rename("tucker_linear_prefix_sum_input");
  boba::Array<boba::index_t, dimension> ranks;
  for (size_t d = 0; d < dimension; ++d)
  {
    ranks[d] = boba::min(sizes[d], static_cast<boba::index_t>(2 + d % 2));
    tucker_input.cores[d].resize({sizes[d], ranks[d]});
    auto core_view = tucker_input.cores[d].view();
    boba::loop<space, 2>(core_view.sizes(),
                         [=] __boba_host_device__(boba::Array<boba::index_t, 2> ij)
    {
      const double sign = (ij[0] + ij[1] + d) % 2 == 0 ? 1.0 : -1.0;
      core_view(ij) = sign * (0.25 + 0.1 * static_cast<double>(ij[0])
                                  + 0.05 * static_cast<double>(ij[1]));
    });
  }
  tucker_input.R_core.resize(ranks);
  auto central_core_view = tucker_input.R_core.view();
  boba::loop<space, 1>(central_core_view.size(), [=] __boba_host_device__(size_t i)
  {
    const double sign = i % 3 == 0 ? -1.0 : 1.0;
    central_core_view(i) = sign * (0.5 + 0.02 * static_cast<double>(i));
  });

  cpd_t cpd_input(sizes);
  cpd_input.rename("cpd_linear_prefix_sum_input");
  cpd_input.m_weights = boba::flatten(tucker_input.R_core);
  const auto central_core_const_view = tucker_input.R_core.const_view();
  for (size_t d = 0; d < dimension; ++d)
  {
    // Each central-core entry supplies one CPD term with the corresponding factor columns.
    cpd_input.m_cores[d].resize({sizes[d], cpd_input.rank()});
    auto cpd_core_view = cpd_input.m_cores[d].view();
    const auto tucker_core_view = tucker_input.cores[d].const_view();
    boba::loop<space, 2>(cpd_core_view.sizes(),
                         [=] __boba_host_device__(boba::Array<boba::index_t, 2> ij)
    {
      const auto core_index = central_core_const_view.multiindex(ij[1]);
      cpd_core_view(ij) = tucker_core_view({ij[0], core_index[d]});
    });
  }

  const auto original = tucker_input.decompress();
  const auto exact = boba::linear_prefix_sum(original);
  test_cpd_linear_prefix_sum(check, cpd_input, original, exact);
  test_tucker_linear_prefix_sum(check, tucker_input, original, exact);

  tucker_input.R_core.fill_with_zeros();
  cpd_input.m_weights.fill_with_zeros();
  auto zero = original;
  zero.fill_with_zeros();
  test_cpd_linear_prefix_sum(check, cpd_input, zero, zero);
  test_tucker_linear_prefix_sum(check, tucker_input, zero, zero);
}

int main()
{
  boba::splash();
  boba::init();

  bool check = true;

  test_linear_prefix_sum_case<1>(check, {4});
  test_linear_prefix_sum_case<2>(check, {3, 4});
  test_linear_prefix_sum_case<3>(check, {3, 4, 5});
  test_linear_prefix_sum_case<4>(check, {3, 4, 5, 2});
  test_linear_prefix_sum_case<5>(check, {3, 4, 5, 2, 3});
  test_linear_prefix_sum_case<1>(check, {1});
  test_linear_prefix_sum_case<3>(check, {1, 3, 4});
  test_linear_prefix_sum_case<3>(check, {3, 1, 4});
  test_linear_prefix_sum_case<3>(check, {3, 4, 1});
  test_linear_prefix_sum_case<3>(check, {1, 1, 1});

  boba::finalize();
  return final_check(check);
}
