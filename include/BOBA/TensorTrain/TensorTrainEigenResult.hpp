// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

namespace boba
{
/**
 * @brief Ordered TT eigenpairs and convergence diagnostics after the final truncation.
 * These are ordinary scalar TTs, each with its own last core; the moving state
 * index used inside the solver is not part of the returned TT representation.
 * Values and residuals come from the final forward-pass certificate. A rank or
 * sweep limit can leave converged=false while still providing these approximations.
 */
template <size_t dimension, typename data_t>
struct TensorTrainEigenResult
{
  /// Separate unit-norm TTs, ordered by ascending eigenvalue after the final block rotation.
  std::vector<TensorTrain<dimension, host_space, data_t>> eigenvectors;
  /// Real eigenvalue estimates from the final block Rayleigh-Ritz rotation.
  Vector<host_space, real_type_t<data_t>> eigenvalues;
  /// ||A*x-lambda*x|| / max(1, |lambda|), with unit-norm x.
  Vector<host_space, real_type_t<data_t>> residuals;
  /// Completed forward passes; backward passes occur only between forward passes.
  size_t sweeps = 0;
  /// Local optimization solves over both sweep directions; excludes certification rotations.
  size_t dense_local_solves = 0;
  /// Local LOBPCG calls over both directions, including calls that missed their tolerance.
  size_t iterative_local_solves = 0;
  /// Local LOBPCG solves that missed their tolerance; later sweeps may still converge.
  size_t unconverged_local_solves = 0;
  /// Total LOBPCG search-space updates over all local solves.
  size_t local_iterations = 0;
  /// Matrix-free local operator calls, including residual-truncation trials.
  size_t local_operator_applications = 0;
  /// Largest local projected dimension encountered in either sweep direction.
  size_t max_local_size = 0;
  /// Every final scaled TT residual satisfies convergence_tolerance.
  bool converged = false;
};
} // namespace boba
