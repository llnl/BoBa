// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

namespace boba
{
/**
 * @brief Lowest Ritz pairs, ordered algebraically, and independently evaluated residual norms.
 * A valid solve returns its final approximation even when converged=false because
 * the iteration budget was exhausted or no new independent directions remained.
 * Entries at the same index refer to one state; repeated eigenvalues may have
 * different orthonormal bases across runs, so vector-by-vector comparison is unsuitable.
 */
template <typename data_t>
struct HermitianEigenResult
{
  /// Unit-norm columns corresponding to the ascending eigenvalues.
  Matrix<host_space, data_t> eigenvectors;
  /// Real Ritz values, with multiplicity, in the order of the eigenvector columns.
  Vector<host_space, real_type_t<data_t>> eigenvalues;
  /// Absolute ||A*x-lambda*x||, evaluated with a fresh operator application.
  Vector<host_space, real_type_t<data_t>> residual_norms;
  /// Search-space updates performed; zero for an initially converged block or dense fallback.
  size_t iterations = 0;
  /// Every returned state satisfies the solver's absolute-plus-relative residual test.
  bool converged = false;
  /// A was assembled by applying the callback to the identity when n < 5*b.
  bool used_dense_fallback = false;
};
} // namespace boba
