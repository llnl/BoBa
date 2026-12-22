// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba::detail
{
/** @brief Copy a host tensor to complex values without changing its shape or scalar precision. */
template <size_t dimension, typename data_t>
Tensor<dimension, host_space, std::complex<real_type_t<data_t>>> general_eigen_complex_tensor(
  const Tensor<dimension, host_space, data_t>& input)
{
  using complex_t = std::complex<real_type_t<data_t>>;
  Tensor<dimension, host_space, complex_t> output(input.sizes());
  const auto source = input.const_view();
  auto target = output.view();
  ::boba::loop<host_space, 1>(source.size(), [=](index_t i)
  {
    target(i) = complex_t(source(i));
  });
  return output;
}

/** @brief Copy COO stored values to complex, preserving extents and every stored index including explicit zeros. */
template <typename data_t>
SparseTensor<4, host_space, std::complex<real_type_t<data_t>>> general_eigen_complex_core(
  const SparseTensor<4, host_space, data_t>& input)
{
  using complex_t = std::complex<real_type_t<data_t>>;
  Vector<host_space, complex_t> values({input.nnz()});
  const auto source = input.values().const_view();
  auto target = values.view();
  ::boba::loop<host_space, 1>(source.size(), [=](index_t i)
  {
    target(i) = complex_t(source(i));
  });
  return {input.sizes(), input.linear_indices(), std::move(values)};
}

/** @brief Copy BCOO rank blocks to complex while preserving their physical coordinates and sparse storage. */
template <typename data_t>
BCOOTensor<4, host_space, std::complex<real_type_t<data_t>>> general_eigen_complex_core(
  const BCOOTensor<4, host_space, data_t>& input)
{
  BCOOTensor<4, host_space, std::complex<real_type_t<data_t>>> output(input.sizes());
  output.m_indices = input.m_indices;
  output.m_values = general_eigen_complex_tensor(input.m_values);
  return output;
}

/** @brief Copy dense operator cores to complex without merging cores or assembling a full matrix. */
template <size_t dimension, typename data_t>
TensorTrainMatrix<dimension, host_space, std::complex<real_type_t<data_t>>> general_eigen_complex_operator(
  const TensorTrainMatrix<dimension, host_space, data_t>& input)
{
  TensorTrainMatrix<dimension, host_space, std::complex<real_type_t<data_t>>> output;
  for (size_t d = 0; d < dimension; ++d)
  {
    output.cores[d] = general_eigen_complex_tensor(input.cores[d]);
  }
  return output;
}

/** @brief Promote native sparse TT cores to complex without changing COO or BCOO storage format. */
template <size_t dimension, typename data_t, typename core_t>
auto general_eigen_complex_operator(const SparseTensorTrainMatrix<dimension, host_space, data_t, core_t>& input)
{
  using complex_core_t = decltype(general_eigen_complex_core(std::declval<const core_t&>()));
  SparseTensorTrainMatrix<dimension, host_space, std::complex<real_type_t<data_t>>, complex_core_t> output;
  for (size_t d = 0; d < dimension; ++d)
  {
    output.cores[d] = general_eigen_complex_core(input.cores[d]);
  }
  return output;
}

/** @brief Promote every block's stored core values, rejecting malformed block layouts before allocation. */
template <typename operator_t>
auto general_eigen_complex_blocks(const BlockOperator<operator_t>& input)
{
  if (input.block_rows == 0 || input.block_rows != input.block_cols ||
      input.operator_blocks.size() != input.block_rows * input.block_cols)
  {
    throw std::invalid_argument("General block DMRG requires a nonempty square block layout");
  }
  using complex_operator_t = decltype(general_eigen_complex_operator(std::declval<const operator_t&>()));
  BlockOperator<complex_operator_t> output(input.block_rows, input.block_cols);
  for (size_t block = 0; block < input.operator_blocks.size(); ++block)
  {
    output.operator_blocks[block] = general_eigen_complex_operator(input.operator_blocks[block]);
  }
  return output;
}

/** @brief Copy a scalar initial TT to complex with exactly its original core ranks and values. */
template <size_t dimension, typename data_t>
TensorTrain<dimension, host_space, std::complex<real_type_t<data_t>>> general_eigen_complex_vector(
  const TensorTrain<dimension, host_space, data_t>& input)
{
  TensorTrain<dimension, host_space, std::complex<real_type_t<data_t>>> output;
  for (size_t d = 0; d < dimension; ++d)
  {
    output.cores[d] = general_eigen_complex_tensor(input.cores[d]);
  }
  return output;
}

/** @brief Copy a well-formed block initial vector to complex without modifying or normalizing its components. */
template <size_t dimension, typename data_t>
auto general_eigen_complex_vector(const BlockVector<TensorTrain<dimension, host_space, data_t>>& input)
{
  if (input.block_size != input.vector_blocks.size())
  {
    throw std::invalid_argument("General block DMRG initial vector has an invalid component layout");
  }
  BlockVector<TensorTrain<dimension, host_space, std::complex<real_type_t<data_t>>>> output(input.block_size);
  for (size_t component = 0; component < input.block_size; ++component)
  {
    output(component) = general_eigen_complex_vector(input(component));
  }
  return output;
}
} // namespace boba::detail
#endif
