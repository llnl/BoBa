// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"
#include "BOBA/TensorTrain/TensorTrainMatrix_sparse_compression.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
using Matrix = boba::Matrix<boba::host_space, double>;
using SparseMatrix = boba::CSRMatrix<boba::host_space, double>;

/** CSR and BCOO input preserve scattered support and support TT application. */
void check_sparse_matrix_compression(bool& check)
{
  Matrix expected({6, 8});
  expected.fill_with_zeros();
  auto expected_view = expected.view();
  expected_view({0, 0}) = 4.0;
  expected_view({5, 7}) = 1.0e-6;
  const auto matrix = boba::from_dense_csr<boba::host_space>(expected);
  const boba::Array<size_t, 2> row_modes{3, 2}, col_modes{2, 4};
  const auto sparse = boba::compress_sparse_matrix_to_sparse_tt(
    matrix, row_modes, col_modes, 1.0e-12, 0.0);
  pass_or_fail(check, boba::norm_difference_frobenius(sparse.decompress(), expected), 1.0e-12);
  pass_or_fail_bool(check, sparse.ranks(1) == 2);
  pass_or_fail_bool(check, sparse.get_number_elements() < boba::to_dense(sparse).get_number_elements());

  // Rectangular blocks differ from the tensor mode sizes and contain explicit zeros.
  const auto bcoo_matrix = boba::from_dense_bcoo<boba::host_space>(expected, 2, 4);
  const auto bcoo_sparse = boba::compress_sparse_matrix_to_sparse_tt(
    bcoo_matrix, row_modes, col_modes, 1.0e-12, 0.0);
  pass_or_fail(check, boba::norm_difference_frobenius(bcoo_sparse.decompress(), expected), 1.0e-12);
  pass_or_fail_bool(check, bcoo_sparse.ranks(1) == 2);

  boba::TensorTrain<2, boba::host_space, double> input({2, 4});
  input.fill_with(1.0);
  boba::Tensor<2, boba::host_space, double> expected_action({3, 2});
  expected_action.fill_with_zeros();
  auto action_view = expected_action.view();
  action_view(0) = 4.0;
  action_view(5) = 1.0e-6;
  pass_or_fail(check, boba::norm_difference_frobenius((sparse * input).decompress(), expected_action), 1.0e-12);
  pass_or_fail(check, boba::norm_difference_frobenius((bcoo_sparse * input).decompress(), expected_action), 1.0e-12);

  const auto truncated = boba::compress_sparse_matrix_to_sparse_tt<2>(
    bcoo_matrix, {3, 2}, {2, 4}, 1.0e-3, 0.0);
  expected_view({5, 7}) = 0.0;
  pass_or_fail(check, boba::norm_difference_frobenius(truncated.decompress(), expected), 1.0e-12);
  pass_or_fail_bool(check, truncated.ranks(1) == 1);

  const boba::CSRMatrix<boba::host_space, double> empty(6, 8);
  const auto zero = boba::compress_sparse_matrix_to_sparse_tt_2d(
    empty, {3, 2}, {2, 4}, 1.0e-12, 0.0);
  pass_or_fail_bool(check, zero.get_number_elements() == 0 && zero.ranks(1) == 1);
  pass_or_fail(check, boba::norm_frobenius(zero.decompress()), 1.0e-12);
  const boba::BCOOMatrix<boba::host_space, double> empty_bcoo(2, 4, 3, 2);
  const auto bcoo_zero = boba::compress_sparse_matrix_to_sparse_tt(empty_bcoo, row_modes, col_modes);
  pass_or_fail_bool(check, bcoo_zero.get_number_elements() == 0 && bcoo_zero.ranks(1) == 1);

  bool rejected = false;
  try
  {
    boba::compress_sparse_matrix_to_sparse_tt_2d(matrix, {2, 4}, {3, 2});
  }
  catch (const std::runtime_error&)
  {
    rejected = true;
  }
  pass_or_fail_bool(check, rejected);
}

/** Check matrix reconstruction independently of the compressor's unfolding. */
void check_reconstruction(bool& check, const SparseMatrix& matrix,
                          boba::Array<size_t, 2> row_modes,
                          boba::Array<size_t, 2> col_modes,
                          const Matrix& expected, size_t expected_rank = 0,
                          double relative_tolerance = 1.0e-12,
                          double absolute_tolerance = 0.0)
{
  const auto tt = boba::compress_sparse_matrix_to_sparse_tt(
    matrix, row_modes, col_modes, relative_tolerance, absolute_tolerance);
  const double error = boba::norm_difference_frobenius(tt.decompress(), expected);
  pass_or_fail(check, error, 1.0e-11 * (1.0 + boba::norm_frobenius(expected)));
  pass_or_fail_bool(check, tt.core_rows() == row_modes);
  pass_or_fail_bool(check, tt.core_cols() == col_modes);
  if (expected_rank > 0)
  {
    pass_or_fail_bool(check, tt.ranks(1) == expected_rank);
  }
}

/** A rectangular Kronecker product with scattered support. */
void check_rectangular_product(bool& check)
{
  const boba::Multiindexer<2> rows({3, 2}), cols({2, 4});
  Matrix left({3, 2}), right({2, 4});
  left.fill_with_zeros();
  right.fill_with_zeros();
  auto left_view = left.view();
  auto right_view = right.view();
  left_view({0, 0}) = 1.0;
  left_view({2, 0}) = -2.0;
  left_view({1, 1}) = 3.0;
  right_view({0, 0}) = 2.0;
  right_view({1, 2}) = -1.0;
  right_view({0, 3}) = 0.5;
  Matrix expected({rows.size(), cols.size()});
  auto expected_view = expected.view();
  for (size_t col = 0; col < cols.size(); ++col)
  {
    const auto [cx, cy] = cols.multiindex(col);
    for (size_t row = 0; row < rows.size(); ++row)
    {
      const auto [rx, ry] = rows.multiindex(row);
      const double value = left_view({rx, cx}) * right_view({ry, cy});
      expected_view({row, col}) = value;
    }
  }
  const auto matrix = boba::from_dense_csr<boba::host_space>(expected);
  check_reconstruction(check, matrix, rows.sizes(), cols.sizes(), expected, 1);
}

/** Two orthogonal unfolding entries exercise relative and absolute truncation. */
void check_truncation(bool& check)
{
  const boba::Multiindexer<2> rows({2, 3}), cols({3, 2});
  Matrix expected({rows.size(), cols.size()});
  expected.fill_with_zeros();
  auto view = expected.view();
  view({rows.index({0, 0}), cols.index({0, 0})}) = 4.0;
  view({rows.index({1, 2}), cols.index({2, 1})}) = 1.0e-6;
  const auto matrix = boba::from_dense_csr<boba::host_space>(expected);
  check_reconstruction(check, matrix, rows.sizes(), cols.sizes(), expected, 2);
  view({rows.index({1, 2}), cols.index({2, 1})}) = 0.0;
  check_reconstruction(check, matrix, rows.sizes(), cols.sizes(), expected, 1, 1.0e-3);
  check_reconstruction(check, matrix, rows.sizes(), cols.sizes(), expected, 1, 0.0, 2.0e-6);
}

/** Empty matrices retain nonempty TT ranks. */
void check_zero_matrices(bool& check)
{
  Matrix expected({6, 8});
  expected.fill_with_zeros();
  check_reconstruction(check, SparseMatrix(6, 8), {3, 2}, {2, 4}, expected, 1);
}

/** A fully populated rectangular matrix also works when no support can be removed. */
void check_full_support(bool& check)
{
  Matrix expected({6, 8});
  auto view = expected.view();
  for (size_t col = 0; col < 8; ++col)
  {
    for (size_t row = 0; row < 6; ++row)
    {
      const double value = std::sin(0.7 * static_cast<double>(row) +
                                     0.3 * static_cast<double>(col)) +
                           0.1 * static_cast<double>(row * col);
      view({row, col}) = value;
    }
  }
  check_reconstruction(check, boba::from_dense_csr<boba::host_space>(expected), {3, 2}, {2, 4}, expected);
}

/** Singleton physical modes retain matrix ordering and nonempty TT ranks. */
void check_singleton_modes(bool& check)
{
  Matrix expected({3, 4});
  expected.fill_with_zeros();
  auto view = expected.view();
  view({0, 3}) = 2.0;
  view({2, 1}) = -3.0;
  auto matrix = boba::from_dense_csr<boba::host_space>(expected);
  check_reconstruction(check, matrix, {1, 3}, {4, 1}, expected);
  check_reconstruction(check, matrix, {3, 1}, {1, 4}, expected);

  matrix.m_values.fill_with_zeros();
  const auto zero = boba::compress_sparse_matrix_to_sparse_tt(
    matrix, {3, 1}, {1, 4}, 1.0e-12, 0.0);
  expected.fill_with_zeros();
  pass_or_fail(check, boba::norm_difference_frobenius(zero.decompress(), expected), 1.0e-12);
  pass_or_fail_bool(check, zero.get_number_elements() == 0 && zero.ranks(1) == 1);
}

/** Invalid modes, values, and tolerances fail before factorization. */
void check_invalid_inputs(bool& check)
{
  auto rejects = [&](const SparseMatrix& matrix,
                     boba::Array<size_t, 2> rows, boba::Array<size_t, 2> cols,
                     double relative_tolerance, double absolute_tolerance)
  {
    bool rejected = false;
    try
    {
      const auto result = boba::compress_sparse_matrix_to_sparse_tt(
        matrix, rows, cols, relative_tolerance, absolute_tolerance);
      boba::detail::ignore(result);
    }
    catch (const std::runtime_error&)
    {
      rejected = true;
    }
    pass_or_fail_bool(check, rejected);
  };
  const SparseMatrix empty(4, 4);
  rejects(empty, {0, 2}, {2, 2}, 1.0e-12, 0.0);
  rejects(empty, {2, 0}, {2, 2}, 1.0e-12, 0.0);
  rejects(empty, {2, 2}, {0, 2}, 1.0e-12, 0.0);
  rejects(empty, {2, 2}, {2, 0}, 1.0e-12, 0.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  Matrix values({4, 4});
  values.fill_with(1.0);
  auto invalid = boba::from_dense_csr<boba::host_space>(values);
  invalid.m_values.fill_with(nan);
  rejects(invalid, {2, 2}, {2, 2}, 1.0e-12, 0.0);
  invalid.m_values.fill_with(infinity);
  rejects(invalid, {2, 2}, {2, 2}, 1.0e-12, 0.0);
  rejects(empty, {2, 2}, {2, 2}, -1.0, 0.0);
  rejects(empty, {2, 2}, {2, 2}, 0.0, -1.0);
  rejects(empty, {2, 2}, {2, 2}, nan, 0.0);
  rejects(empty, {2, 2}, {2, 2}, 0.0, nan);
  rejects(empty, {2, 2}, {2, 2}, infinity, 0.0);
  rejects(empty, {2, 2}, {2, 2}, 0.0, infinity);
}
} // namespace

int main()
{
  boba::init();
  bool check = true;
  check_sparse_matrix_compression(check);
  check_rectangular_product(check);
  check_truncation(check);
  check_zero_matrices(check);
  check_full_support(check);
  check_singleton_modes(check);
  check_invalid_inputs(check);
  boba::finalize();
  return final_check(check);
}
