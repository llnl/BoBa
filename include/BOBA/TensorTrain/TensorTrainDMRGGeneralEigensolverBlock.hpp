// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/TensorTrain/TensorTrainDMRGEigensolverBlock.hpp"
#include "BOBA/TensorTrain/general_eigen_promotion.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/**
 * @brief General non-symmetric block TT eigensolver using one- or two-site Schur sweeps on CPU/Eigen.
 * Real and complex inputs return complex states. Dense/COO/BCOO cores remain in their native formats.
 * Components may have unequal physical grids and ranks; empty blocks mean zero. Small local spaces
 * use ordered dense Schur decompositions; larger spaces use restarted matrix-free block Arnoldi.
 * Select eigenvalue_target explicitly when largest magnitude rather than smallest real part is wanted.
 * Rank and iteration limits can leave converged=false. Strong nonnormality can amplify spectral errors
 * despite small residuals; defective operators can yield dependent recovered eigenvectors.
 * Invalid inputs raise invalid_argument; loss of requested independent Schur columns raises runtime_error.
 */
template <typename data_t>
struct TensorTrainDMRGGeneralEigensolverBlock
  : TensorTrainDMRGEigensolverBlock<std::complex<real_type_t<data_t>>, false>
{
  using complex_t = std::complex<real_type_t<data_t>>;
  using base_t = TensorTrainDMRGEigensolverBlock<complex_t, false>;

  /** @brief Solve dense real or complex operator blocks from random TTs, preserving the caller's operator. */
  template <size_t dimension, typename input_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t> &&
             std::same_as<real_type_t<input_t>, real_type_t<data_t>>)
  TensorTrainGeneralEigenResultBlock<dimension, complex_t> solve(
    const BlockOperator<TensorTrainMatrix<dimension, host_space, input_t>>& a,
    random_generator_t& generator) const
  {
    if constexpr (std::same_as<input_t, complex_t>)
    {
      return base_t::solve(a, generator);
    }
    else
    {
      return base_t::solve(detail::general_eigen_complex_blocks(a), generator);
    }
  }

  /** @brief Solve native COO or BCOO blocks, promoting only stored values when the operator is real. */
  template <size_t dimension, typename input_t, typename core_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t> &&
             std::same_as<real_type_t<input_t>, real_type_t<data_t>>)
  TensorTrainGeneralEigenResultBlock<dimension, complex_t> solve(
    const BlockOperator<SparseTensorTrainMatrix<dimension, host_space, input_t, core_t>>& a,
    random_generator_t& generator) const
  {
    if constexpr (std::same_as<input_t, complex_t>)
    {
      return base_t::solve(a, generator);
    }
    else
    {
      return base_t::solve(detail::general_eigen_complex_blocks(a), generator);
    }
  }

  /**
   * @brief Seed the first Schur column with a nonzero real or complex block TT, randomizing additional columns.
   * Copies the initial vector; zero components and empty operator rows are allowed when dimensions are supplied.
   */
  template <size_t dimension, typename operator_t, typename initial_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t> &&
             std::same_as<real_type_t<initial_t>, real_type_t<data_t>>)
  TensorTrainGeneralEigenResultBlock<dimension, complex_t> solve(
    const BlockOperator<operator_t>& a,
    const BlockVector<TensorTrain<dimension, host_space, initial_t>>& initial,
    random_generator_t& generator) const
  {
    static_assert(std::same_as<real_type_t<typename operator_t::data_t>, real_type_t<data_t>>);
    const auto start = detail::general_eigen_complex_vector(initial);
    if constexpr (std::same_as<typename operator_t::data_t, complex_t>)
    {
      return base_t::solve(a, start, generator);
    }
    else
    {
      return base_t::solve(detail::general_eigen_complex_blocks(a), start, generator);
    }
  }
};
} // namespace boba
#endif
