// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

namespace boba
{
/** @brief General scalar TT eigenpairs, orthonormal Schur vectors, and full-residual diagnostics. */
template <size_t dimension, typename data_t>
struct TensorTrainGeneralEigenResult
{
  std::vector<TensorTrain<dimension, host_space, data_t>> eigenvectors;
  std::vector<TensorTrain<dimension, host_space, data_t>> schur_vectors;
  Matrix<host_space, data_t> schur_form;
  Vector<host_space, data_t> eigenvalues;
  Vector<host_space, real_type_t<data_t>> residuals;
  real_type_t<data_t> subspace_residual = std::numeric_limits<real_type_t<data_t>>::infinity();
  size_t sweeps = 0;
  size_t dense_local_solves = 0;
  size_t iterative_local_solves = 0;
  size_t unconverged_local_solves = 0;
  size_t local_iterations = 0;
  size_t local_operator_applications = 0;
  size_t max_local_size = 0;
  bool subspace_converged = false;
  bool converged = false;
};
} // namespace boba
