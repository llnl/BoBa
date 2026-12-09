// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/sparse/BCOOMatrix.hpp"
#include "BOBA/sparse/COOMatrix.hpp"
#include "BOBA/sparse/CSRMatrix.hpp"
#include "BOBA/sparse/ELLPACKMatrix.hpp"
#include "BOBA/sparse/sparse_io_common.hpp"

namespace boba::sparse_detail
{

template <execution_space space, typename data_t>
struct io_traits<COOMatrix<space, data_t>>
{
  static constexpr std::string_view default_name = "COOMatrix";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    const auto shape = io_shape(input.shape(), io);
    io("_indices", input.m_indices);
    io("_values", input.m_values);
    if constexpr (!std::is_const_v<object_t>)
    {
      input.m_rows = shape[0];
      input.m_cols = shape[1];
      boba_always_assert_equal(input.m_indices.sizes(0), input.nnz(), "COO index/value count mismatch");
      boba_always_assert(input.m_indices.size() == 0 || input.m_indices.sizes(1) == 2, "COO indices need two columns");
    }
  }
};

template <execution_space space, typename data_t>
struct io_traits<CSRMatrix<space, data_t>>
{
  static constexpr std::string_view default_name = "CSRMatrix";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    const auto shape = io_shape(input.shape(), io);
    io("_row_offsets", input.m_row_offsets);
    io("_column_indices", input.m_column_indices);
    io("_values", input.m_values);
    if constexpr (!std::is_const_v<object_t>)
    {
      input.m_rows = shape[0];
      input.m_cols = shape[1];
      boba_always_assert_equal(input.m_column_indices.size(), input.nnz(), "CSR index/value count mismatch");
      boba_always_assert(input.m_row_offsets.size() == input.m_rows + 1 ||
                           (input.m_rows == 0 && input.m_row_offsets.empty()),
                         "CSR row offset count mismatch");
    }
  }
};

template <execution_space space, typename data_t>
struct io_traits<ELLPACKMatrix<space, data_t>>
{
  static constexpr std::string_view default_name = "ELLPACKMatrix";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    const auto shape = io_shape(Array<index_t, 3>{input.m_rows, input.m_cols, input.m_width}, io);
    io("_column_indices", input.m_column_indices);
    io("_values", input.m_values);
    if constexpr (!std::is_const_v<object_t>)
    {
      input.m_rows = shape[0];
      input.m_cols = shape[1];
      input.m_width = shape[2];
      boba_always_assert_equal(input.m_column_indices.sizes(), input.m_values.sizes(), "ELLPACK storage shape mismatch");
      boba_always_assert_equal(input.m_values.sizes(), (Array<index_t, 2>{input.m_rows, input.m_width}), "ELLPACK slot shape mismatch");
    }
  }
};

template <execution_space space, typename data_t>
struct io_traits<BCOOMatrix<space, data_t>>
{
  static constexpr std::string_view default_name = "BCOOMatrix";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    const auto shape = io_shape(Array<index_t, 4>{input.m_rows_per_block, input.m_cols_per_block, input.m_block_grid_rows, input.m_block_grid_cols}, io);
    io("_indices", input.m_indices);
    io("_values", input.m_values);
    if constexpr (!std::is_const_v<object_t>)
    {
      input.m_rows_per_block = shape[0];
      input.m_cols_per_block = shape[1];
      input.m_block_grid_rows = shape[2];
      input.m_block_grid_cols = shape[3];
      boba_always_assert_equal(input.m_values.sizes(),
                               (Array<index_t, 3>{shape[0], shape[1], input.m_indices.sizes(0)}),
                               "BCOO block shape mismatch");
      boba_always_assert(input.m_indices.size() == 0 || input.m_indices.sizes(1) == 2, "BCOO indices need two columns");
    }
  }
};

} // namespace boba::sparse_detail
