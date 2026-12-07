// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

#include <vector>

/*
  Tests the CanonicalPolyadicDecomposition class
*/

constexpr boba::execution_space space = ::boba::default_execution_space;
constexpr boba::tictoc_units tictoc_units = boba::tictoc_units::milliseconds;

template <size_t dimension>
void test_tucker_conversion(bool& check)
{
  auto sizes = boba::filled_array<dimension>(2_z);
  for (size_t d = 0; d < dimension; d++)
  {
    sizes[d] += d;
  }
  using cpd_t = boba::CanonicalPolyadicDecomposition<dimension, space, double>;
  for (const size_t rank : {0_z, 1_z, 4_z})
  {
    cpd_t cpd(sizes);
    cpd.m_weights.resize({rank});
    auto weights = cpd.m_weights.view();
    boba::loop<space, 1>(rank, [=] __boba_host_device__(size_t r)
    {
      weights(r) = r % 2 == 0 ? static_cast<double>(r + 2) : -static_cast<double>(r + 2);
    });
    for (size_t d = 0; d < dimension; d++)
    {
      cpd.m_cores[d].resize({sizes[d], rank});
      auto factor = cpd.m_cores[d].view();
      boba::loop<space, 2>(factor.sizes(), [=] __boba_host_device__(boba::Array<size_t, 2> mid)
      {
        factor(mid) = 1.0 + static_cast<double>(mid[0] + d) / static_cast<double>(mid[1] + 2);
      });
    }
    auto tucker = boba::cpd_to_tucker(cpd);
    pass_or_fail_bool(check, tucker.sizes() == sizes);
    if (rank == 0)
    {
      pass_or_fail(check, boba::norm_frobenius(tucker.decompress()), 1.0e-12);
    }
    else
    {
      auto expected = cpd.decompress();
      pass_or_fail(check, boba::norm_difference_frobenius(tucker.decompress(), expected) / boba::norm_frobenius(expected), 1.0e-12);
      pass_or_fail_bool(check, tucker.R_core.sizes() == boba::filled_array<dimension>(rank));
      auto core = boba::Tensor<dimension, boba::host_space, double>(tucker.R_core);
      auto core_view = core.const_view();
      for (size_t entry = 0; entry < core.size(); entry++)
      {
        const auto mid = core_view.multiindex(entry);
        bool diagonal = true;
        for (size_t d = 1; d < dimension; d++)
        {
          diagonal = diagonal && mid[d] == mid[0];
        }
        const double weight = mid[0] % 2 == 0 ? static_cast<double>(mid[0] + 2) : -static_cast<double>(mid[0] + 2);
        if (std::abs(core_view(entry) - (diagonal ? weight : 0.0)) > 1.0e-14)
        {
          pass_or_fail_bool(check, false);
          break;
        }
      }
      tucker.cores[0].fill_with_zeros();
      pass_or_fail(check, boba::norm_difference_frobenius(cpd.decompress(), expected), 1.0e-12);
    }
  }
}

template <size_t dimension>
void test_addition(const boba::Array<size_t, dimension>& sizes, bool& check)
{
  using cpd_t = boba::CanonicalPolyadicDecomposition<dimension, space, double>;

  constexpr size_t rank_A = 2;
  constexpr size_t rank_B = 3;

  cpd_t cpd_A(sizes);
  cpd_t cpd_B(sizes);

  cpd_A.m_weights.resize(rank_A);
  cpd_A.m_weights.fill_with_random();
  cpd_B.m_weights.resize(rank_B);
  cpd_B.m_weights.fill_with_random();

  for (size_t d = 0; d < dimension; d++)
  {
    cpd_A.m_cores[d].resize({sizes[d], rank_A});
    cpd_A.m_cores[d].fill_with_random();
    cpd_B.m_cores[d].resize({sizes[d], rank_B});
    cpd_B.m_cores[d].fill_with_random();
  }

  const auto expected = cpd_A.decompress() + cpd_B.decompress();

  const auto cpd_sum = cpd_A + cpd_B;
  const auto addition_error = boba::norm_difference_frobenius(cpd_sum.decompress(), expected);
  const auto addition_error_relative = addition_error / boba::norm_frobenius(expected);

  pass_or_fail_bool(check, cpd_sum.rank() == rank_A + rank_B);
  pass_or_fail(check, addition_error_relative, 1.0e-12);

  auto cpd_sum_in_place = cpd_A;
  cpd_sum_in_place += cpd_B;
  const auto in_place_error = boba::norm_difference_frobenius(cpd_sum_in_place.decompress(), expected);
  const auto in_place_error_relative = in_place_error / boba::norm_frobenius(expected);

  pass_or_fail_bool(check, cpd_sum_in_place.rank() == rank_A + rank_B);
  pass_or_fail(check, in_place_error_relative, 1.0e-12);
}

template <size_t dimension>
void run_test(size_t size_base, size_t rank, bool& check, bool conversion_only)
{
  if (conversion_only)
  {
    test_tucker_conversion<dimension>(check);
    return;
  }
  checkpoint();
  boba_print("");
  boba_print("-------------------------------------------");
  boba_print(dimension);
  boba_print(rank);
  auto sizes = boba::filled_array<dimension>(size_base);

  for (size_t d = 0; d < dimension; d++)
  {
    sizes[d] += 2 * d;
  }

  boba_print(sizes);
  test_tucker_conversion<dimension>(check);
  test_addition(sizes, check);
  checkpoint();
  boba::Tensor<dimension, space, double> tensor(sizes);

  auto tensor_view = tensor.view();

  ::boba::TicToc<tictoc_units> timer;

  timer.tic();
  // Fill tensor with values
  checkpoint();
  ::boba::loop<space, 1>(tensor_view.size(),
                         [=] __boba_host_device__(size_t I)
  {
    auto mid = tensor_view.multiindex(I);
    auto N = tensor_view.size();
    double value = 1.0;
    for (size_t d1 = 0; d1 < dimension; d1++)
    {
      for (size_t d2 = 0; d2 < dimension; d2++)
      {
        value += mid[d1] * mid[d2] / static_cast<double>(N * N);
      }
    }

    tensor_view(I) = value;
  });
  timer.end_and_print("tensor generation");

  timer.tic();
  {
    checkpoint();
    boba::CanonicalPolyadicDecomposition<dimension, space, double> cpd(tensor.sizes());

    cpd.ALS_tolerance_absolute = 1.0e-07;
    cpd.ALS_tolerance_relative = 1.0e-07;

    checkpoint();
    auto iterations_taken = cpd.compress(tensor, rank);

    checkpoint();
    auto cpd_before_normalization = cpd.decompress();

    checkpoint();
    cpd.normalize_factors_into_weights();

    checkpoint();
    auto cpd_decompress = cpd.decompress();

    checkpoint();
    auto normalization_error = boba::norm_difference_frobenius(cpd_before_normalization, cpd_decompress);
    auto normalization_error_relative = normalization_error / ::boba::norm_frobenius(tensor);

    checkpoint();
    auto error_l2 = boba::norm_difference_frobenius(cpd_decompress, tensor);
    auto error_l2_relative = error_l2 / ::boba::norm_frobenius(tensor);

    boba_print(normalization_error);
    boba_print(normalization_error_relative);
    boba_print(error_l2);
    boba_print(error_l2_relative);
    boba_print(iterations_taken);

    auto tolerance_modifier = pow(10.0, static_cast<double>(dimension));
    pass_or_fail(check, normalization_error_relative, 1.0e-12 * tolerance_modifier);
    pass_or_fail(check, error_l2_relative, 1.0e-7 * tolerance_modifier);
  }
  timer.end_and_print("compression and error checking");
}

/**
 * \brief
 * Driver of the Canonical Polyadic (CP) decomposition
 */

int main(int argc, char* argv[])
{
  boba::splash();
  boba::init();

  size_t rank = 7;
  size_t size_base = 7;
  bool check = true;
  bool conversion_only = false;
  size_t dimension = 0;

  ::boba::argparser args(argc, argv);

  args.add_optional_argument(rank,
                             "-r",
                             "--rank",
                             "CP decomposition Rank.");

  args.add_optional_argument(size_base,
                             "-s",
                             "--size_base",
                             "Relative size of tensor extents for test.");

  args.add_optional_argument(dimension,
                             "-D",
                             "--dimension",
                             "Dimensionality of CPD example.");

  args.add_optional_argument(conversion_only,
                             "",
                             "--conversion-only",
                             "Check exact CPD-to-Tucker conversion without fitting with ALS.");

  args.parse_check();

  if ((dimension == 1) or (dimension == 0))
  {
    run_test<1>(size_base, rank, check, conversion_only);
  }
  if ((dimension == 2) or (dimension == 0))
  {
    run_test<2>(size_base, rank, check, conversion_only);
  }
  if ((dimension == 3) or (dimension == 0))
  {
    run_test<3>(size_base, rank, check, conversion_only);
  }
  if ((dimension == 4) or (dimension == 0))
  {
    run_test<4>(size_base, rank, check, conversion_only);
  }
  if ((dimension == 5) or (dimension == 0))
  {
    run_test<5>(size_base, rank, check, conversion_only);
  }
  if ((dimension == 6) or (dimension == 0))
  {
    run_test<6>(size_base, rank, check, conversion_only);
  }

  boba::finalize();
  return final_check(check);
}
