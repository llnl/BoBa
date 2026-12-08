// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/boba.hpp"

#include <cmath>

namespace boba
{
/**
 * \brief
 * Automatically constructs a ttm to compress the input matrix
 */

template <size_t dimension, execution_space space, typename data_t>
TensorTrainMatrix<dimension, space, data_t> compress_to_TensorTrainMatrix(
  const Matrix<space, data_t>& input_matrix,
  Array<size_t, dimension> rows,
  Array<size_t, dimension> cols,
  data_t svd_tolerance_relative = -1.0,
  data_t svd_tolerance_absolute = -1.0)
{
  BOBA_CALI_MARK
  TensorTrainMatrix<dimension, space, data_t> new_ttm(rows, cols);
  if (svd_tolerance_relative > 0.0)
  {
    new_ttm.svd_tolerance_relative = svd_tolerance_relative;
  }
  if (svd_tolerance_absolute > 0.0)
  {
    new_ttm.svd_tolerance_absolute = svd_tolerance_absolute;
  }
  new_ttm.compress(input_matrix);
  return new_ttm;
}

/**
 * \brief
 * Constructs a rank-one ttm from a sequence of matrices
 */

template <size_t dimension, execution_space space, typename data_t>
TensorTrainMatrix<dimension, space, data_t> make_ttm_from_matrices(Array<Matrix<space, data_t>, dimension> const& matrices)
{
  Array<size_t, dimension> rows;
  Array<size_t, dimension> cols;
  for (size_t d = 0; d < dimension; d++)
  {
    rows[d] = matrices[d].rows();
    cols[d] = matrices[d].cols();
  }

  TensorTrainMatrix<dimension, space, data_t> new_ttm(rows, cols);
  new_ttm.fill_with_zeros();

  for (size_t d = 0; d < dimension; d++)
  {
    new_ttm.cores[d].reshape(matrices[d]);
  }
  return new_ttm;
}

/**
 * @brief Construct the sum of one matrix acting along each tensor mode.
 *
 * Factors must be nonempty square matrices; mode sizes may differ. Mode zero
 * is the fastest-varying coordinate. Each term uses identities in the other
 * modes. Terms are added and rounded once with the supplied tolerances, storing
 * only factors and TT cores in the input execution space.
 */
template <size_t dimension, execution_space space, typename data_t>
[[nodiscard]]
TensorTrainMatrix<dimension, space, data_t> make_ttm_kronecker_sum(
  const Array<Matrix<space, data_t>, dimension>& matrices,
  real_type_t<data_t> relative_tolerance = static_cast<real_type_t<data_t>>(1.0e-12),
  real_type_t<data_t> absolute_tolerance = static_cast<real_type_t<data_t>>(1.0e-12))
{
  static_assert(dimension > 0, "A Kronecker sum requires at least one mode.");
  boba_always_assert(std::isfinite(relative_tolerance) && relative_tolerance >= 0 &&
                     std::isfinite(absolute_tolerance) && absolute_tolerance >= 0,
                     "Kronecker-sum tolerances must be finite and nonnegative.");

  Array<Matrix<space, data_t>, dimension> identities;
  for (size_t d = 0; d < dimension; ++d)
  {
    boba_always_assert(matrices[d].rows() > 0 && matrices[d].rows() == matrices[d].cols(),
                       "Kronecker-sum factors must be nonempty square matrices.");
    identities[d].resize(matrices[d].sizes());
    identities[d].set_to_identity_matrix();
  }

  TensorTrainMatrix<dimension, space, data_t> result;
  for (size_t d = 0; d < dimension; ++d)
  {
    auto factors = identities;
    factors[d] = matrices[d];
    auto term = make_ttm_from_matrices(factors);
    if (d == 0)
    {
      result = std::move(term);
    }
    else
    {
      result += term;
    }
  }
  result.svd_tolerance_relative = relative_tolerance;
  result.svd_tolerance_absolute = absolute_tolerance;
  result.round();
  return result;
}

} // namespace boba
