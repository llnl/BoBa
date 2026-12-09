// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/sparse/sparse_io_common.hpp"
#include "BOBA/tensors/BCOOTensor.hpp"

namespace boba::sparse_detail
{

template <size_t dimension, execution_space space, typename data_t>
struct io_traits<BCOOTensor<dimension, space, data_t>>
{
  static constexpr std::string_view default_name = "BCOOTensor";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    const auto sizes = io_shape(input.sizes(), io);
    if constexpr (std::is_const_v<object_t>)
    {
      io("_indices", input.m_indices);
      io("_values", input.m_values);
    }
    else
    {
      Matrix<space, index_t> indices;
      Tensor<3, space, data_t> values;
      io("_indices", indices);
      io("_values", values);
      if (indices.sizes() == Array<index_t, 2>{0_z, 0_z} && values.sizes() == Array<index_t, 3>{0_z, 0_z, 0_z})
      {
        boba_always_assert_equal(sizes, filled_array<dimension>(0_z), "Empty BCOO storage has nonzero extents");
        const auto name = input.name();
        input = BCOOTensor<dimension, space, data_t>{};
        input.rename(name);
      }
      else
      {
        input = BCOOTensor<dimension, space, data_t>(sizes, indices, values, input.name());
      }
    }
  }
};

} // namespace boba::sparse_detail
