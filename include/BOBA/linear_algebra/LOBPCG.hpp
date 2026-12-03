// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/linear_algebra/HermitianEigen.hpp"
#include "BOBA/linear_algebra/HermitianEigenResult.hpp"
#include "BOBA/linear_algebra/HermitianEigen_utilities.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/**
 * @brief CPU block eigensolver for the algebraically smallest Hermitian eigenpairs.
 *
 * Implements the locally optimal space span{X, T(AX-X Lambda), P} from
 * Knyazev, SIAM J. Sci. Comput. 23 (2001), doi:10.1137/S1064827500366124.
 *
 * @par Iteration flow
 * X holds b orthonormal approximate eigenvectors in an n-dimensional space.
 * Rayleigh-Ritz in X gives the current eigenvalues Lambda and residuals
 * R=AX-X*Lambda. Precondition the unconverged residual columns, remove their
 * components in X, and add independent directions P from the previous update.
 * Rayleigh-Ritz in this enlarged space selects the next b lowest states.
 * Rank-revealing orthogonalization makes the projected mass matrix identity,
 * even when residuals or previous directions become linearly dependent.
 * The b smallest eigenpairs of Q^H*A*Q minimize the sum of Rayleigh quotients
 * over the trial space Q=[X,W,P]. Only this small dense problem is factorized
 * during iteration; the original operator is accessed through its action.
 *
 * @par Working blocks
 * x and ax are n-by-b and represent X and A*X. directions stores the previous
 * update's component outside the old X, with zero columns before the first update.
 * basis has at most 3*b columns; rank filtering may reduce that count. coefficients
 * maps its columns to the next b states. Thus this algorithm works for b=1 as
 * well as for blocks containing repeated or closely spaced eigenvalues.
 *
 * @par Operator and stopping contracts
 * Operators accept and return host Matrices, applying to every column; the
 * number of columns may change between calls. An optional preconditioner applies
 * a Hermitian positive-definite approximate inverse. Each unit-norm state must
 * satisfy ||A*x-lambda*x|| <= tolerance_absolute + tolerance_relative *
 * max(|lambda|, ||A*x||). Residuals are recomputed with a fresh application of A
 * before setting result.converged; reaching max_iterations may return false.
 * No global matrix is assembled unless n < 5*b and max_iterations > 0, when
 * applying A to the identity supplies a dense fallback through HermitianEigen.
 * Requires the CPU/Eigen backend; CUDA/HIP builds are not supported.
 * The operator itself may be indefinite: "smallest" means most negative first,
 * rather than closest to zero. The preconditioner must still be positive definite.
 * Residual convergence alone cannot prove that the initial/search space overlaps
 * every desired lowest eigendirection; callers can supply a randomized starting block.
 */
template <typename data_t>
struct LOBPCG
{
  using real_t = real_type_t<data_t>;
  using matrix_t = Matrix<host_space, data_t>;

  /// Per-state relative residual tolerance, scaled by max(|lambda|, ||A*x||).
  real_t tolerance_relative = real_t(1.0e-8);
  /// Absolute residual floor for small or zero eigenvalues.
  real_t tolerance_absolute = real_t(1.0e-12);
  /// Maximum search-space updates; the initial Ritz evaluation is iteration zero.
  size_t max_iterations = 100;

  /**
   * @brief Solve from a full-column-rank initial block without preconditioning.
   * Zero iterations performs Rayleigh-Ritz and checks residuals within the initial
   * span, without expanding it or using the dense fallback.
   */
  template <typename operator_t>
  HermitianEigenResult<data_t> solve(const operator_t& apply, const matrix_t& initial) const
  {
    return solve(apply, initial, [](const matrix_t& residual)
    {
      return residual;
    });
  }

  /**
   * @brief Solve using the supplied inverse preconditioner.
   *
   * Callbacks must preserve matrix shape and return finite entries. They must accept
   * batches of varying width: b current states, only the active residuals, the new
   * search directions, or n columns for the dense fallback. Hermiticity and positive
   * definiteness are mathematical contracts, not checked by these callback wrappers.
   *
   * @param apply Hermitian operator action on an n-by-k matrix.
   * @param initial Finite n-by-b matrix with independent columns, b <= n.
   * @param precondition Positive-definite inverse action on active residual columns.
   * @return Ascending Ritz values, column eigenvectors, and absolute residual norms.
   */
  template <typename operator_t, typename preconditioner_t>
  HermitianEigenResult<data_t> solve(
    const operator_t& apply, const matrix_t& initial, const preconditioner_t& precondition) const
  {
    // 1. Validate the initial space and wrap callbacks so dimension or finite-value
    // errors are caught before they enter a projected eigendecomposition.
    if (initial.cols() == 0 || initial.rows() < initial.cols() ||
        !std::isfinite(tolerance_relative) || !std::isfinite(tolerance_absolute) ||
        tolerance_relative < real_t(0) || tolerance_absolute < real_t(0))
    {
      throw std::invalid_argument("Invalid LOBPCG dimensions or tolerances");
    }
    const size_t n = initial.rows(), b = initial.cols();
    auto checked_apply = [&](const auto& operation, const matrix_t& input)
    {
      auto output = operation(input);
      if (output.rows() != n || output.cols() != input.cols())
      {
        throw std::invalid_argument("LOBPCG operator returned incompatible dimensions");
      }
      if (!detail::eigensolver_all_finite(output))
      {
        throw std::runtime_error("LOBPCG operator returned non-finite values");
      }
      return output;
    };

    // 2. Start with an orthonormal block. For a large block relative to n, use a
    // full dense solve; otherwise only the initial operator image AX is needed.
    auto x = detail::orthogonal_basis(initial);
    if (x.cols() != b)
    {
      // SVD may find fewer independent columns than requested eigenpairs. A smaller
      // solve would change the caller's request, so reject that initial block.
      throw std::invalid_argument("LOBPCG initial block must have independent columns");
    }
    HermitianEigenResult<data_t> result;

    // The trial problem can reach 3*b columns. When b is large relative to n,
    // repeated projected solves and orthogonalizations approach dense-solve cost.
    // The 5*b cutoff is a practical fallback threshold, not a convergence theorem.
    // Skip it for max_iterations=0 so that mode still evaluates only the initial span.
    if (n / b < 5 && max_iterations > 0)
    {
      matrix_t identity({n, n});
      identity.set_to_identity_matrix();
      HermitianEigen<host_space, data_t> eig;
      eig(checked_apply(apply, identity));
      x = eig.eigenvectors.get_submatrix({0, n}, {0, b});
      result.used_dense_fallback = true;
    }
    auto ax = checked_apply(apply, x);

    // No previous search history exists yet. Empty direction blocks are legitimate
    // inputs to orthogonal_complement and disappear naturally from the first basis.
    matrix_t directions({n, 0});
    for (size_t iteration = 0;; ++iteration)
    {
      // 3. Rayleigh-Ritz within X: rotate X and its cached image AX together so
      // each column has a matching eigenvalue and residual for the stopping test.
      // x^H*ax is only b-by-b. Rotating both blocks by the same unitary matrix
      // preserves ax=A*x without another expensive operator call.
      HermitianEigen<host_space, data_t> eig;
      eig(x.conjugate_transpose() * ax);
      x = x * eig.eigenvectors;
      ax = ax * eig.eigenvectors;
      result.eigenvalues = std::move(eig.eigenvalues);

      // Converged columns stay in X but do not supply correction vectors. This
      // allows the block to rotate together, including within repeated eigenspaces.
      matrix_t scaled;
      apply_as_diagonal_right(result.eigenvalues, x, scaled);
      const auto residual = ax - scaled;
      result.residual_norms = matrix_row_norms(residual.transpose());
      const auto image_norms = matrix_row_norms(ax.transpose());
      const auto values_view = result.eigenvalues.const_view();
      const auto residuals_view = result.residual_norms.const_view();
      const auto image_norms_view = image_norms.const_view();
      Vector<host_space, index_t> active({b});
      auto active_view = active.view();
      size_t active_count = 0;
      for (size_t j = 0; j < b; ++j)
      {
        // ||A*x|| keeps the scale meaningful even when the Rayleigh quotient is
        // small through cancellation. The absolute term handles an actual zero mode.
        const real_t threshold = tolerance_absolute + tolerance_relative *
                                                        std::max(std::abs(values_view(j)), image_norms_view(j));
        if (residuals_view(j) > threshold)
        {
          active_view(active_count++) = j;
        }
      }
      result.iterations = iteration;

      // A dense fallback needs only this residual evaluation. Iterative exits can
      // also occur at the limit; in all cases the final fresh residual is authoritative.
      result.converged = active_count == 0;
      if (result.converged || iteration == max_iterations || result.used_dense_fallback)
      {
        break;
      }

      // 4. Build the orthonormal search space [X,W,P]. W contains preconditioned
      // active residuals; P retains only previous directions independent of [X,W].
      // Preconditioning can reintroduce components along X, so project after applying
      // it. Residuals or history vectors may become dependent as states converge;

      // dropping those directions keeps Q^H*Q=I and avoids a singular generalized
      // eigenproblem with a projected mass matrix.
      active.resize(active_count);
      const auto w = detail::orthogonal_complement(x, checked_apply(precondition, residual.extract_columns(active)));
      auto basis = concatenate_columns(x, w);
      const auto p = detail::orthogonal_complement(basis, directions);
      basis = concatenate_columns(basis, p);
      if (basis.cols() == b)
      {
        // No independent correction survived. This is stagnation, not evidence
        // of convergence; the final residual check may therefore return false.
        break;
      }

      // 5. Solve in the enlarged space, applying A only to new basis columns.
      // The cached AX supplies the first block of the projected operator.
      // HermitianEigen returns ascending eigenvalues, so the first b coefficient
      // columns select the lowest Ritz states from all available trial directions.
      const auto extra = basis.get_submatrix({0, n}, {b, basis.cols()});
      const auto abasis = concatenate_columns(ax, checked_apply(apply, extra));
      HermitianEigen<host_space, data_t> ritz;
      ritz(basis.conjugate_transpose() * abasis);
      const auto coefficients = ritz.eigenvectors.get_submatrix({0, basis.cols()}, {0, b});

      // Keep the W/P contribution as the next search directions, excluding the
      // old X contribution. The next iteration removes overlap with the new X.
      // If coefficients=[C_X;C_extra], then X_new=X*C_X+extra*C_extra and
      // P_new=extra*C_extra. Keeping this history is what distinguishes the
      // locally optimal three-block iteration from a residual-only subspace update.
      directions = extra * coefficients.get_submatrix({b, basis.cols()}, {0, b});
      x = basis * coefficients;
      ax = abasis * coefficients;
    }

    // 6. Certify with a fresh operator action. Updating AX by small matrix
    // rotations accumulates roundoff and must not alone certify convergence.
    // This check uses the final Ritz values and vectors even for a limit or
    // stagnation exit, so unsuccessful solves still return useful approximations.
    ax = checked_apply(apply, x);
    matrix_t scaled;
    apply_as_diagonal_right(result.eigenvalues, x, scaled);
    result.residual_norms = matrix_row_norms((ax - scaled).transpose());
    const auto image_norms = matrix_row_norms(ax.transpose());
    const auto values_view = result.eigenvalues.const_view();
    const auto residuals_view = result.residual_norms.const_view();
    const auto image_norms_view = image_norms.const_view();
    result.converged = true;
    for (size_t j = 0; j < b; ++j)
    {
      result.converged = result.converged && residuals_view(j) <= tolerance_absolute +
                                                                    tolerance_relative * std::max(std::abs(values_view(j)), image_norms_view(j));
    }
    result.eigenvectors = std::move(x);
    return result;
  }
};
} // namespace boba
#endif
