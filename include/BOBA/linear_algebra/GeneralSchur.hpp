// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/backends/boba_eigen_schur.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/** @brief Ordered complex Schur decomposition of a general host matrix, including real inputs. */
template <typename data_t>
struct GeneralSchur
{
  using complex_t = std::complex<real_type_t<data_t>>;
  Matrix<host_space, complex_t> schur_vectors;
  Matrix<host_space, complex_t> schur_form;
  Vector<host_space, complex_t> eigenvalues;

  /**
   * @brief Replace the factors with A*Q=Q*T, ordering the diagonal by target; input is unchanged.
   * Invalid targets or non-finite/non-square inputs raise invalid_argument; backend failures raise runtime_error.
   */
  void operator()(const Matrix<host_space, data_t>& input,
                  EigenvalueTarget target = EigenvalueTarget::smallest_real_part)
  {
    detail::factor_general_schur(input, schur_vectors, schur_form, eigenvalues, target);
  }

  /** @brief Return normalized right eigenvectors in eigenvalue order; they need not be independent. */
  Matrix<host_space, complex_t> eigenvectors() const
  {
    return schur_vectors * detail::schur_right_eigenvectors(schur_form, eigenvalues);
  }
};
} // namespace boba
#endif
