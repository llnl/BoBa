// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/sparse/sparse_io_common.hpp"
#include "BOBA/tensors/SparseTensor.hpp"

namespace boba::sparse_detail
{

template <size_t dimension, execution_space space, typename data_t>
struct io_traits<SparseTensor<dimension, space, data_t>>
{
  static constexpr std::string_view default_name = "SparseTensor";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    const auto sizes = io_shape(input.sizes(), io);
    if constexpr (std::is_const_v<object_t>)
    {
      io("_linear_indices", input.linear_indices());
      io("_values", input.values());
    }
    else
    {
      Vector<space, index_t> indices;
      Vector<space, data_t> values;
      io("_linear_indices", indices);
      io("_values", values);
      input = SparseTensor<dimension, space, data_t>(sizes, std::move(indices), std::move(values), input.name());
    }
  }
};

} // namespace boba::sparse_detail
