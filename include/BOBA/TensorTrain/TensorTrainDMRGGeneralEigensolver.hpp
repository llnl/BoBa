// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/TensorTrain/TensorTrainDMRGGeneralEigensolverBlock.hpp"
#include "BOBA/TensorTrain/TensorTrainGeneralEigenResult.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/** @brief General scalar TT eigensolver; uses the same Schur sweep engine as the block solver through one block. */
template <typename data_t>
struct TensorTrainDMRGGeneralEigensolver : TensorTrainDMRGGeneralEigensolverBlock<data_t>
{
  using complex_t = std::complex<real_type_t<data_t>>;
  using base_t = TensorTrainDMRGGeneralEigensolverBlock<data_t>;

  /** @brief Solve a dense real or complex TT operator from random TTs, returning complex eigenpairs and Schur vectors. */
  template <size_t dimension, typename input_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  TensorTrainGeneralEigenResult<dimension, complex_t> solve(
    const TensorTrainMatrix<dimension, host_space, input_t>& a, random_generator_t& generator) const
  {
    BlockOperator<TensorTrainMatrix<dimension, host_space, input_t>> blocks(1, 1);
    blocks({0, 0}) = a;
    return scalar_result(base_t::solve(blocks, generator));
  }

  /** @brief Solve a native sparse TT operator through one block without densifying its COO or BCOO cores. */
  template <size_t dimension, typename input_t, typename core_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  TensorTrainGeneralEigenResult<dimension, complex_t> solve(
    const SparseTensorTrainMatrix<dimension, host_space, input_t, core_t>& a, random_generator_t& generator) const
  {
    BlockOperator<SparseTensorTrainMatrix<dimension, host_space, input_t, core_t>> blocks(1, 1);
    blocks({0, 0}) = a;
    return scalar_result(base_t::solve(blocks, generator));
  }

  /** @brief Solve from a copied nonzero real or complex TT initial vector; operator and start remain unchanged. */
  template <size_t dimension, typename operator_t, typename initial_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  TensorTrainGeneralEigenResult<dimension, complex_t> solve(
    const operator_t& a, const TensorTrain<dimension, host_space, initial_t>& initial,
    random_generator_t& generator) const
  {
    BlockOperator<operator_t> blocks(1, 1);
    blocks({0, 0}) = a;
    BlockVector<TensorTrain<dimension, host_space, initial_t>> start(1);
    start(0) = initial;
    return scalar_result(base_t::solve(blocks, start, generator));
  }

private:
  /** @brief Unwrap one-block states and transfer Schur factors and all convergence diagnostics without copies. */
  template <size_t dimension>
  static TensorTrainGeneralEigenResult<dimension, complex_t> scalar_result(
    TensorTrainGeneralEigenResultBlock<dimension, complex_t> block)
  {
    TensorTrainGeneralEigenResult<dimension, complex_t> result;
    for (auto& vector : block.eigenvectors)
    {
      result.eigenvectors.push_back(std::move(vector(0)));
    }
    for (auto& vector : block.schur_vectors)
    {
      result.schur_vectors.push_back(std::move(vector(0)));
    }
    result.eigenvalues = std::move(block.eigenvalues);
    result.residuals = std::move(block.residuals);
    result.schur_form = std::move(block.schur_form);
    result.subspace_residual = block.subspace_residual;
    result.sweeps = block.sweeps;
    result.dense_local_solves = block.dense_local_solves;
    result.iterative_local_solves = block.iterative_local_solves;
    result.unconverged_local_solves = block.unconverged_local_solves;
    result.local_iterations = block.local_iterations;
    result.local_operator_applications = block.local_operator_applications;
    result.max_local_size = block.max_local_size;
    result.subspace_converged = block.subspace_converged;
    result.converged = block.converged;
    return result;
  }
};
} // namespace boba
#endif
