// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/linear_algebra/GeneralSchur.hpp"
#include "BOBA/linear_algebra/GeneralEigenResult.hpp"
#include "BOBA/linear_algebra/HermitianEigen_utilities.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/**
 * @brief Restarted block Arnoldi with ordered Schur extraction, using only matrix-valued operator actions.
 * The retained orthonormal columns satisfy A*X=X*T at convergence. Operators may be nonnormal;
 * residuals certify an approximate invariant subspace, not that every desired eigenvalue was found.
 */
template <typename data_t>
struct KrylovSchur
{
  static_assert(std::same_as<data_t, std::complex<real_type_t<data_t>>>);
  using real_t = real_type_t<data_t>;
  using matrix_t = Matrix<host_space, data_t>;

  EigenvalueTarget target = EigenvalueTarget::smallest_real_part;
  real_t tolerance_relative = real_t(1.0e-8);
  real_t tolerance_absolute = real_t(1.0e-12);
  size_t max_iterations = 100;
  /// Maximum Arnoldi basis columns; enlarged to b+1 when necessary, and bounded by the local dimension.
  size_t max_subspace_size = 32;

  /**
   * @brief Solve from finite independent initial columns, returning b Schur vectors and their triangular form.
   * apply must preserve row count and batch width and return finite entries. Zero iterations evaluates
   * the initial span only. max_iterations counts basis expansions; a fresh action certifies every exit.
   */
  template <typename operator_t>
  GeneralEigenResult<data_t> solve(const operator_t& apply, const matrix_t& initial) const
  {
    if (initial.cols() == 0 || initial.rows() < initial.cols() || max_subspace_size == 0 ||
        !std::isfinite(tolerance_relative) || !std::isfinite(tolerance_absolute) ||
        tolerance_relative < real_t(0) || tolerance_absolute < real_t(0) ||
        (target != EigenvalueTarget::smallest_real_part && target != EigenvalueTarget::largest_magnitude))
    {
      throw std::invalid_argument("Invalid Krylov-Schur dimensions, target, or tolerances");
    }
    const size_t n = initial.rows(), b = initial.cols();
    const size_t capacity = std::min(n, std::max(max_subspace_size, b < n ? b + 1 : b));
    /** @brief Apply a variable-width batch and reject malformed or non-finite callback output. */
    auto checked_apply = [&](const matrix_t& input)
    {
      auto output = apply(input);
      if (output.rows() != n || output.cols() != input.cols())
      {
        throw std::invalid_argument("Krylov-Schur operator returned incompatible dimensions");
      }
      if (!detail::eigensolver_all_finite(output))
      {
        throw std::runtime_error("Krylov-Schur operator returned non-finite entries");
      }
      return output;
    };
    auto basis = detail::orthogonal_basis(initial);
    if (basis.cols() != b)
    {
      throw std::invalid_argument("Krylov-Schur initial columns must be independent");
    }
    auto image = checked_apply(basis);
    matrix_t x, ax;
    GeneralEigenResult<data_t> result;
    for (size_t iteration = 0;; ++iteration)
    {
      GeneralSchur<data_t> eig;
      eig(basis.conjugate_transpose() * image, target);
      const auto coefficients = eig.schur_vectors.get_submatrix({0, basis.cols()}, {0, b});
      x = basis * coefficients;
      ax = image * coefficients;
      result.schur_form = eig.schur_form.get_submatrix({0, b}, {0, b});
      result.eigenvalues = eig.eigenvalues.get_subvector({0, b});
      result.iterations = iteration;
      if (certify(ax, x, result) || iteration == max_iterations)
      {
        break;
      }
      if (basis.cols() == capacity)
      {
        basis = x;
        image = ax;
        ++result.restarts;
      }
      auto extra = detail::orthogonal_complement(basis, image);
      if (extra.cols() == 0)
      {
        break;
      }
      const size_t count = std::min(extra.cols(), capacity - basis.cols());
      if (count < extra.cols())
      {
        extra = extra.get_submatrix({0, n}, {0, count});
      }
      image = concatenate_columns(image, checked_apply(extra));
      basis = concatenate_columns(basis, extra);
    }
    ax = checked_apply(x);
    certify(ax, x, result);
    result.schur_vectors = std::move(x);
    return result;
  }

private:
  /** @brief Update absolute Schur residuals and convergence using the cached or freshly computed A*X. */
  bool certify(const matrix_t& ax, const matrix_t& x, GeneralEigenResult<data_t>& result) const
  {
    result.residual_norms = matrix_row_norms((ax - x * result.schur_form).transpose());
    const auto norms = result.residual_norms.const_view();
    const auto image_norms = matrix_row_norms(ax.transpose());
    const auto scales = image_norms.const_view();
    const auto values = result.eigenvalues.const_view();
    result.converged = true;
    for (size_t state = 0; state < x.cols(); ++state)
    {
      result.converged = result.converged && std::isfinite(norms(state)) &&
                         norms(state) <= tolerance_absolute + tolerance_relative *
                           std::max(std::abs(values(state)), scales(state));
    }
    return result.converged;
  }
};
} // namespace boba
#endif
