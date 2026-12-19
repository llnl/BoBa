// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/blocks/BlockVector.hpp"

namespace boba
{
/** @brief Ordered block TT eigenpairs, certified after truncation and a global Ritz rotation. */
template <size_t dimension, typename data_t>
struct TensorTrainEigenResultBlock
{
  /// Each eigenvector has unit norm over all components; individual components need not.
  std::vector<BlockVector<TensorTrain<dimension, host_space, data_t>>> eigenvectors;
  Vector<host_space, real_type_t<data_t>> eigenvalues;
  /// ||A*x-lambda*x|| / max(1, |lambda|), summed over all block components.
  Vector<host_space, real_type_t<data_t>> residuals;
  size_t sweeps = 0;
  size_t dense_local_solves = 0;
  size_t iterative_local_solves = 0;
  size_t unconverged_local_solves = 0;
  size_t local_iterations = 0;
  size_t local_operator_applications = 0;
  size_t max_local_size = 0;
  bool converged = false;
};
} // namespace boba
