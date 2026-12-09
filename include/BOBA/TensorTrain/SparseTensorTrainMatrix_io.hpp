// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/TensorTrain/SparseTensorTrainMatrix.hpp"
#include "BOBA/tensors/BCOOTensor_io.hpp"
#include "BOBA/tensors/SparseTensor_io.hpp"

namespace boba::sparse_detail
{

template <size_t dimension, execution_space space, typename data_t, typename core_t>
struct io_traits<SparseTensorTrainMatrix<dimension, space, data_t, core_t>>
{
  static constexpr std::string_view default_name = "SparseTensorTrainMatrix";

  template <typename object_t, typename io_t>
  static void fields(object_t& input, io_t& io)
  {
    for (size_t d = 0; d < dimension; ++d)
    {
      const auto prefix = "_core_" + std::to_string(d);
      auto core_io = [&io, &prefix](std::string const& suffix, auto& array)
      {
        io(prefix + suffix, array);
      };
      io_traits<core_t>::fields(input.cores[d], core_io);
    }
  }
};

} // namespace boba::sparse_detail
