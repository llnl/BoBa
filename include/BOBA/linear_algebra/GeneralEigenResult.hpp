// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

namespace boba
{
/** @brief A matrix-free general eigensolve's orthonormal Schur basis and absolute residuals. */
template <typename data_t>
struct GeneralEigenResult
{
  Matrix<host_space, data_t> schur_vectors;
  Matrix<host_space, data_t> schur_form;
  Vector<host_space, data_t> eigenvalues;
  Vector<host_space, real_type_t<data_t>> residual_norms;
  size_t iterations = 0;
  size_t restarts = 0;
  bool converged = false;
};
} // namespace boba
