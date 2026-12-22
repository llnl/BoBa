// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/blocks/BlockVector.hpp"

namespace boba
{
/**
 * @brief General block TT eigenpairs and an orthonormal invariant-subspace approximation.
 * Schur vectors are independent even for defective operators; recovered eigenvectors may be dependent.
 * All vectors use global block normalization. Residuals do not certify spectral accuracy for nonnormal A.
 */
template <size_t dimension, typename data_t>
struct TensorTrainGeneralEigenResultBlock
{
  std::vector<BlockVector<TensorTrain<dimension, host_space, data_t>>> eigenvectors;
  std::vector<BlockVector<TensorTrain<dimension, host_space, data_t>>> schur_vectors;
  Matrix<host_space, data_t> schur_form;
  Vector<host_space, data_t> eigenvalues;
  /// Per-eigenvector ||A*x-lambda*x|| / max(1, |lambda|), after unit global normalization.
  Vector<host_space, real_type_t<data_t>> residuals;
  /// ||A*X-X*T||_F / max(1, ||T||_F) for the returned Schur vectors.
  real_type_t<data_t> subspace_residual = std::numeric_limits<real_type_t<data_t>>::infinity();
  size_t sweeps = 0;
  size_t dense_local_solves = 0;
  size_t iterative_local_solves = 0;
  size_t unconverged_local_solves = 0;
  size_t local_iterations = 0;
  size_t local_operator_applications = 0;
  size_t max_local_size = 0;
  bool subspace_converged = false;
  /// Both the subspace residual and every recovered eigenpair satisfy the requested tolerance.
  bool converged = false;
};
} // namespace boba
