// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/linear_algebra/EigenvalueTarget.hpp"

#include <algorithm>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
#include <Eigen/Eigenvalues>

namespace boba::detail
{
/** @brief Compare finite eigenvalues by the requested extremal target, breaking ties deterministically. */
template <typename complex_t>
bool general_eigenvalue_precedes(complex_t a, complex_t b, EigenvalueTarget target)
{
  if (target == EigenvalueTarget::largest_magnitude)
  {
    if (std::abs(a) > std::abs(b))
    {
      return true;
    }
    if (std::abs(a) < std::abs(b))
    {
      return false;
    }
  }
  if (a.real() < b.real())
  {
    return true;
  }
  if (a.real() > b.real())
  {
    return false;
  }
  return a.imag() < b.imag();
}

/**
 * @brief Swap adjacent complex Schur eigenvalues by a unitary similarity, updating the Schur vectors.
 * The first rotation column is the second eigenvalue's eigenvector in the two-by-two block.
 * Scaling prevents overflow; identical uncoupled eigenvalues may exchange coordinate axes.
 */
template <typename eigen_matrix_t>
void swap_schur_eigenvalues(eigen_matrix_t& form, eigen_matrix_t& vectors, Eigen::Index first)
{
  using complex_t = typename eigen_matrix_t::Scalar;
  using real_t = real_type_t<complex_t>;
  const auto a = form(first, first), b = form(first, first + 1), d = form(first + 1, first + 1);
  const real_t scale = std::max({std::abs(a), std::abs(b), std::abs(d)});
  complex_t x = scale > real_t(0) ? b / scale : complex_t(0);
  complex_t y = scale > real_t(0) ? d / scale - a / scale : complex_t(0);
  const real_t norm = std::hypot(std::abs(x), std::abs(y));
  if (norm > real_t(0))
  {
    x /= norm;
    y /= norm;
  }
  else
  {
    x = complex_t(0);
    y = complex_t(1);
  }
  Eigen::Matrix<complex_t, 2, 2> rotation;
  rotation << x, -std::conj(y), y, std::conj(x);
  form.middleCols(first, 2) = (form.middleCols(first, 2) * rotation).eval();
  form.middleRows(first, 2) = (rotation.adjoint() * form.middleRows(first, 2)).eval();
  vectors.middleCols(first, 2) = (vectors.middleCols(first, 2) * rotation).eval();
  form(first + 1, first) = complex_t(0);
}

/**
 * @brief Factor a finite square real or complex matrix into an ordered complex Schur decomposition.
 * Returns owned BoBa factors A*Q=Q*T; neither symmetrization nor operator densification occurs here.
 */
template <typename data_t>
void factor_general_schur(
  const Matrix<host_space, data_t>& input,
  Matrix<host_space, std::complex<real_type_t<data_t>>>& vectors,
  Matrix<host_space, std::complex<real_type_t<data_t>>>& form,
  Vector<host_space, std::complex<real_type_t<data_t>>>& values,
  EigenvalueTarget target)
{
  using complex_t = std::complex<real_type_t<data_t>>;
  using eigen_matrix_t = Eigen::Matrix<complex_t, Eigen::Dynamic, Eigen::Dynamic>;
  const auto input_map = get_const_eigen_map(input);
  if (input.rows() == 0 || input.rows() != input.cols() || !input_map.allFinite() ||
      (target != EigenvalueTarget::smallest_real_part && target != EigenvalueTarget::largest_magnitude))
  {
    throw std::invalid_argument("General Schur decomposition requires a finite square matrix and valid target");
  }
  const eigen_matrix_t matrix = input_map.template cast<complex_t>();
  Eigen::ComplexSchur<eigen_matrix_t> decomposition(matrix);
  if (decomposition.info() != Eigen::Success)
  {
    throw std::runtime_error("General Schur decomposition failed");
  }
  eigen_matrix_t t = decomposition.matrixT(), q = decomposition.matrixU();
  std::vector<size_t> order(input.rows()), positions(input.rows());
  std::iota(order.begin(), order.end(), size_t(0));
  positions = order;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b)
  {
    return general_eigenvalue_precedes(t(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(a)),
                                      t(static_cast<Eigen::Index>(b), static_cast<Eigen::Index>(b)), target);
  });
  for (size_t destination = 0; destination < order.size(); ++destination)
  {
    size_t source = destination;
    while (positions[source] != order[destination])
    {
      ++source;
    }
    while (source > destination)
    {
      swap_schur_eigenvalues(t, q, static_cast<Eigen::Index>(source - 1));
      std::swap(positions[source], positions[source - 1]);
      --source;
    }
  }
  if (!t.allFinite() || !q.allFinite())
  {
    throw std::runtime_error("Non-finite general Schur factors");
  }
  vectors.resize(input.sizes());
  form.resize(input.sizes());
  values.resize({input.rows()});
  get_eigen_map(vectors) = q;
  get_eigen_map(form) = t;
  get_eigen_map(values) = t.diagonal();
}

/**
 * @brief Recover unit-norm right eigenvectors of a Schur form in its diagonal order.
 * Defective matrices can yield dependent eigenvectors; the Schur vectors remain a valid orthonormal basis.
 */
template <typename complex_t>
Matrix<host_space, complex_t> schur_right_eigenvectors(
  const Matrix<host_space, complex_t>& form, const Vector<host_space, complex_t>& values)
{
  using eigen_matrix_t = Eigen::Matrix<complex_t, Eigen::Dynamic, Eigen::Dynamic>;
  if (form.rows() == 0 || form.rows() != form.cols() || values.size() != form.rows() ||
      !get_const_eigen_map(form).allFinite() || !get_const_eigen_map(values).allFinite())
  {
    throw std::invalid_argument("Schur eigenvector recovery requires finite nonempty compatible factors");
  }
  Eigen::ComplexEigenSolver<eigen_matrix_t> eig(get_const_eigen_map(form));
  if (eig.info() != Eigen::Success || !eig.eigenvectors().allFinite())
  {
    throw std::runtime_error("Schur eigenvector recovery failed");
  }
  Matrix<host_space, complex_t> output(form.sizes());
  auto output_map = get_eigen_map(output);
  const auto ordered = values.const_view();
  std::vector<bool> used(form.cols(), false);
  for (size_t col = 0; col < form.cols(); ++col)
  {
    size_t match = 0;
    real_type_t<complex_t> distance = std::numeric_limits<real_type_t<complex_t>>::infinity();
    for (size_t candidate = 0; candidate < form.cols(); ++candidate)
    {
      const auto error = std::abs(eig.eigenvalues()(static_cast<Eigen::Index>(candidate)) - ordered(col));
      if (!used[candidate] && error < distance)
      {
        distance = error;
        match = candidate;
      }
    }
    used[match] = true;
    output_map.col(static_cast<Eigen::Index>(col)) = eig.eigenvectors().col(static_cast<Eigen::Index>(match)).normalized();
  }
  return output;
}
} // namespace boba::detail
#endif
