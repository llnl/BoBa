// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/**
 * @brief Dense Hermitian eigendecomposition with ascending real eigenvalues.
 *
 * Columns of eigenvectors are orthonormal. The input must be Hermitian; the
 * factorization averages it with its adjoint to remove roundoff asymmetry.
 * Currently implemented for host matrices through the Eigen backend.
 * DMRG and LOBPCG use this interface for dense local and Rayleigh-Ritz problems;
 * backend matrix types and factorization details remain in boba_eigen.hpp.
 * This is a full dense decomposition: every eigenpair is computed, then callers
 * select the leading columns when they need only a few states. For a complex
 * Hermitian input the eigenvectors are complex but the eigenvalues remain real.
 * Within a repeated eigenspace any orthonormal basis is valid; callers must not
 * rely on a particular sign, phase, or ordering of vectors inside that eigenspace.
 */
template <execution_space space, typename data_t>
struct HermitianEigen
{
  /// Columns satisfy A*V=V*diag(eigenvalues) and V^H*V=I up to numerical error.
  Matrix<space, data_t> eigenvectors;
  /// Ascending algebraic order, including multiplicities and negative eigenvalues.
  Vector<space, real_type_t<data_t>> eigenvalues;

  /**
   * @brief Factor a finite nonempty square matrix without modifying it.
   * Replaces the stored decomposition. Shape/non-finite errors throw invalid_argument;
   * a failed backend eigensolve throws runtime_error. Symmetrization handles roundoff
   * asymmetry and is not a check that a general input operator is Hermitian.
   */
  void operator()(const Matrix<space, data_t>& input)
  {
    static_assert(space == host_space, "HermitianEigen currently supports host matrices only");
    detail::factor_hermitian_eigen(input, eigenvectors, eigenvalues);
  }
};
} // namespace boba
#endif
