// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#if !defined(BOBA_CUDA) && !defined(BOBA_HIP)

#include "BOBA/boba.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace boba
{

namespace detail
{

inline void validate_sparse_tt_modes_and_tolerances(
  Array<size_t, 2> row_modes, Array<size_t, 2> col_modes,
  double relative_tolerance, double absolute_tolerance)
{
  boba_always_assert(row_modes[0] > 0 && row_modes[1] > 0 &&
                     col_modes[0] > 0 && col_modes[1] > 0,
                     "Sparse TT matrix modes must be positive.");
  checked_linear_size(Array<index_t, 4>{row_modes[0], row_modes[1], col_modes[0], col_modes[1]});
  boba_always_assert(std::isfinite(relative_tolerance) && relative_tolerance >= 0.0 &&
                     std::isfinite(absolute_tolerance) && absolute_tolerance >= 0.0,
                     "Sparse TT compression tolerances must be nonnegative.");
}

/**
 * @brief Shared two-mode factorization for host sparse matrix inputs.
 *
 * Mode products must match the matrix dimensions. Coordinates use the first
 * mode fastest; the SVD unfolding groups (row_0, col_0) and (row_1, col_1).
 * Only nonzero support enters the reduced dense SVD. Sparse cores are built
 * directly from its factors, without allocating padded dense cores or a full
 * dense matrix. Only exact zeros are omitted from the cores; approximation is
 * controlled by the SVD tolerances. Empty support returns a rank-one zero TTM.
 * Requires finite values. Compression is currently unavailable in GPU builds.
 */
inline boba::SparseTensorTrainMatrix<2, boba::host_space, double>
compress_sparse_tensor_to_sparse_tt_2d(
  const boba::SparseTensor<2, boba::host_space, double>& matrix,
  boba::Array<size_t, 2> row_modes, boba::Array<size_t, 2> col_modes,
  double relative_tolerance = 1.0e-12, double absolute_tolerance = 0.0)
{
  validate_sparse_tt_modes_and_tolerances(row_modes, col_modes, relative_tolerance, absolute_tolerance);
  boba_always_assert(matrix.sizes(0) == boba::product(row_modes) &&
                     matrix.sizes(1) == boba::product(col_modes),
                     "Sparse TT mode products must match the matrix dimensions.");
  const auto matrix_values = matrix.values().const_view();
  for (size_t entry = 0; entry < matrix.nnz(); ++entry)
  {
    boba_always_assert(std::isfinite(matrix_values(entry)), "Sparse TT matrix entry is invalid.");
  }
  const auto sparse_matrix = boba::filter_small_entries(matrix, 0.0);
  const boba::Array<index_t, 4> tensor_sizes{row_modes[0], row_modes[1], col_modes[0], col_modes[1]};
  const auto tensor = boba::fold(sparse_matrix, tensor_sizes, {0, 1}, {2, 3});
  const auto unfolded = boba::unfold(tensor, {0, 2}, {1, 3});
  const auto unfolded_view = unfolded.const_view();
  const auto unfolded_values = unfolded.values().const_view();
  const boba::Multiindexer<2> left_modes({row_modes[0], col_modes[0]});
  const boba::Multiindexer<2> right_modes({row_modes[1], col_modes[1]});
  constexpr size_t unused = std::numeric_limits<size_t>::max();
  std::vector<size_t> left_map(left_modes.size(), unused);
  std::vector<size_t> right_map(right_modes.size(), unused);
  for (size_t entry = 0; entry < unfolded.nnz(); ++entry)
  {
    const auto [left, right] = unfolded_view.entry_multiindex(entry);
    left_map[left] = 0;
    right_map[right] = 0;
  }
  std::vector<size_t> active_left, active_right;
  for (size_t i = 0; i < left_map.size(); ++i)
  {
    if (left_map[i] == unused)
    {
      continue;
    }
    left_map[i] = active_left.size();
    active_left.push_back(i);
  }
  for (size_t i = 0; i < right_map.size(); ++i)
  {
    if (right_map[i] == unused)
    {
      continue;
    }
    right_map[i] = active_right.size();
    active_right.push_back(i);
  }
  boba::SparseTensorTrainMatrix<2, boba::host_space, double> result(row_modes, col_modes);
  if (unfolded.nnz() == 0)
  {
    return result;
  }

  boba::Matrix<boba::host_space, double> reduced(
    {active_left.size(), active_right.size()});
  reduced.fill_with_zeros();
  auto reduced_view = reduced.view();
  for (size_t entry = 0; entry < unfolded.nnz(); ++entry)
  {
    const auto [left, right] = unfolded_view.entry_multiindex(entry);
    reduced_view({left_map[left], right_map[right]}) = unfolded_values(entry);
  }
  boba::SVD<boba::host_space, double> svd;
  svd.tolerance_relative = relative_tolerance;
  svd.tolerance_absolute = absolute_tolerance;
  svd(reduced);
  const size_t rank = svd.significant_singular_values;
  const boba::Multiindexer<4> left_core({1, row_modes[0], col_modes[0], rank});
  const boba::Multiindexer<4> right_core({rank, row_modes[1], col_modes[1], 1});
  boba::Vector<boba::host_space, index_t> left_keys({active_left.size() * rank});
  boba::Vector<boba::host_space, double> left_values({left_keys.size()});
  boba::Vector<boba::host_space, index_t> right_keys({active_right.size() * rank});
  boba::Vector<boba::host_space, double> right_values({right_keys.size()});
  auto left_keys_view = left_keys.view();
  auto left_values_view = left_values.view();
  auto right_keys_view = right_keys.view();
  auto right_values_view = right_values.view();
  const auto u = svd.U.const_view();
  const auto v = svd.V.const_view();
  const auto singular_values = svd.S.const_view();
  size_t left_entries = 0;
  for (size_t k = 0; k < rank; ++k)
  {
    for (size_t i = 0; i < active_left.size(); ++i)
    {
      const auto [rx, cx] = left_modes.multiindex(active_left[i]);
      const double value = u({i, k});
      if (std::abs(value) > 0.0)
      {
        left_keys_view(left_entries) = left_core.index({0, rx, cx, k});
        left_values_view(left_entries++) = value;
      }
    }
  }
  size_t right_entries = 0;
  for (size_t i = 0; i < active_right.size(); ++i)
  {
    const auto [ry, cy] = right_modes.multiindex(active_right[i]);
    for (size_t k = 0; k < rank; ++k)
    {
      const double value = singular_values(k) * v({i, k});
      if (std::abs(value) > 0.0)
      {
        right_keys_view(right_entries) = right_core.index({k, ry, cy, 0});
        right_values_view(right_entries++) = value;
      }
    }
  }
  left_keys.resize(left_entries);
  left_values.resize(left_entries);
  right_keys.resize(right_entries);
  right_values.resize(right_entries);
  result.cores[0] = boba::SparseTensor<4, boba::host_space, double>(
    left_core.sizes(), std::move(left_keys), std::move(left_values));
  result.cores[1] = boba::SparseTensor<4, boba::host_space, double>(
    right_core.sizes(), std::move(right_keys), std::move(right_values));
  return result;
}

} // namespace detail

/**
 * @brief Compress a host CSR matrix into a two-mode sparse tensor-train matrix.
 *
 * Uses a reduced SVD of the nonzero support, with first-mode-fastest ordering
 * and the supplied truncation tolerances. Requires valid CSR storage and
 * finite values. No full dense matrix or padded dense cores are allocated.
 * Empty support returns a rank-one zero TTM.
 */
inline boba::SparseTensorTrainMatrix<2, boba::host_space, double>
compress_sparse_matrix_to_sparse_tt_2d(
  const boba::CSRMatrix<boba::host_space, double>& matrix,
  boba::Array<size_t, 2> row_modes, boba::Array<size_t, 2> col_modes,
  double relative_tolerance = 1.0e-12, double absolute_tolerance = 0.0)
{
  return detail::compress_sparse_tensor_to_sparse_tt_2d(
    boba::convert_to_SparseTensor(matrix), row_modes, col_modes,
    relative_tolerance, absolute_tolerance);
}

/**
 * @brief Compress a host CSR matrix into a sparse TTM with dimension modes.
 *
 * Currently requires dimension == 2; support for higher dimensions is planned.
 * Uses compress_sparse_matrix_to_sparse_tt_2d with the same tolerances.
 * Dimension is inferred from the mode arrays, defaulting to two
 * when their sizes are supplied as initializer lists.
 */
template <size_t dimension = 2>
inline boba::SparseTensorTrainMatrix<dimension, boba::host_space, double>
compress_sparse_matrix_to_sparse_tt(
  const boba::CSRMatrix<boba::host_space, double>& matrix,
  boba::Array<size_t, dimension> row_modes, boba::Array<size_t, dimension> col_modes,
  double relative_tolerance = 1.0e-12, double absolute_tolerance = 0.0)
{
  static_assert(dimension == 2,
                "Sparse TT compression currently requires dimension == 2; support for higher dimensions is planned.");
  if constexpr (dimension == 2)
  {
    return boba::compress_sparse_matrix_to_sparse_tt_2d(
      matrix, row_modes, col_modes, relative_tolerance, absolute_tolerance);
  }
}

/**
 * @brief Compress a host BCOO matrix into a sparse TTM with dimension modes.
 *
 * Block sizes need not match tensor mode sizes. Scalar coordinates are mapped
 * from the block grid into the shared reduced-SVD factorization, without a
 * full dense matrix. Exact zeros within stored blocks are ignored.
 * Requires valid BCOO storage and finite values.
 * Currently requires dimension == 2; support for higher dimensions is planned.
 */
template <size_t dimension = 2>
inline boba::SparseTensorTrainMatrix<dimension, boba::host_space, double>
compress_sparse_matrix_to_sparse_tt(
  const boba::BCOOMatrix<boba::host_space, double>& matrix,
  boba::Array<size_t, dimension> row_modes, boba::Array<size_t, dimension> col_modes,
  double relative_tolerance = 1.0e-12, double absolute_tolerance = 0.0)
{
  static_assert(dimension == 2,
                "Sparse TT compression currently requires dimension == 2; support for higher dimensions is planned.");
  if constexpr (dimension == 2)
  {
    detail::validate_sparse_tt_modes_and_tolerances(row_modes, col_modes, relative_tolerance, absolute_tolerance);
    boba_always_assert(matrix.m_rows_per_block > 0 && matrix.m_cols_per_block > 0,
                       "Sparse TT BCOO block dimensions must be positive.");
    detail::checked_linear_size(boba::Array<index_t, 4>{
      matrix.m_rows_per_block, matrix.m_block_grid_rows, matrix.m_cols_per_block, matrix.m_block_grid_cols});
    boba_always_assert(matrix.rows() == boba::product(row_modes) &&
                       matrix.cols() == boba::product(col_modes),
                       "Sparse TT mode products must match the matrix dimensions.");
    boba_always_assert(matrix.m_indices.sizes(1) == 2 &&
                       matrix.m_values.sizes(0) == matrix.m_rows_per_block &&
                       matrix.m_values.sizes(1) == matrix.m_cols_per_block &&
                       matrix.m_values.sizes(2) == matrix.nonzero_blocks(),
                       "Sparse TT BCOO storage has inconsistent shapes.");
    const auto block_indices = matrix.m_indices.const_view();
    const auto block_values = matrix.m_values.const_view();
    const boba::Multiindexer<2> block_rows({matrix.m_rows_per_block, matrix.m_block_grid_rows});
    const boba::Multiindexer<2> block_cols({matrix.m_cols_per_block, matrix.m_block_grid_cols});
    const boba::Multiindexer<2> matrix_sizes({matrix.rows(), matrix.cols()});
    boba::Vector<boba::host_space, index_t> keys({matrix.nnz()});
    boba::Vector<boba::host_space, double> values({matrix.nnz()});
    auto keys_view = keys.view();
    auto values_view = values.view();
    size_t nonzero_entries = 0;
    for (size_t block = 0; block < matrix.nonzero_blocks(); ++block)
    {
      const auto p = block_indices({block, 0});
      const auto q = block_indices({block, 1});
      boba_always_assert(p < matrix.m_block_grid_rows && q < matrix.m_block_grid_cols,
                         "Sparse TT BCOO block coordinate is out of bounds.");
      for (size_t v = 0; v < matrix.m_cols_per_block; ++v)
      {
        for (size_t u = 0; u < matrix.m_rows_per_block; ++u)
        {
          const double value = block_values({u, v, block});
          boba_always_assert(std::isfinite(value), "Sparse TT matrix entry is invalid.");
          if (std::abs(value) > 0.0)
          {
            keys_view(nonzero_entries) = matrix_sizes.index({block_rows.index({u, p}), block_cols.index({v, q})});
            values_view(nonzero_entries++) = value;
          }
        }
      }
    }
    keys.resize(nonzero_entries);
    values.resize(nonzero_entries);
    const boba::SparseTensor<2, boba::host_space, double> sparse_matrix(
      matrix_sizes.sizes(), std::move(keys), std::move(values));
    return detail::compress_sparse_tensor_to_sparse_tt_2d(
      sparse_matrix, row_modes, col_modes, relative_tolerance, absolute_tolerance);
  }
}

} // namespace boba

#endif // !defined(BOBA_CUDA) && !defined(BOBA_HIP)
