// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include <stdexcept>

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba::detail
{
/**
 * @brief Checks both scalar components so solver callbacks can report non-finite output.
 * @param input Matrix whose real and imaginary components are checked.
 * @return True if every component is finite.
 * This is a value check, not a norm check: forming a norm could overflow even
 * when individual entries are finite. An empty block is finite by convention.
 */
template <typename data_t>
bool eigensolver_all_finite(const Matrix<host_space, data_t>& input)
{
  const auto nonfinite = [](data_t value)
  {
    return static_cast<index_t>(!std::isfinite(boba::real(value)) || !std::isfinite(boba::imag(value)));
  };
  return boba::transform_reduce<host_space, detail::reduction_t::sum>(
    input.const_data(), input.size(), nonfinite) == 0;
}

/**
 * @brief Return an orthonormal basis for the numerically independent input columns.
 * An empty or zero input span yields zero columns. The dimension-scaled machine
 * precision cutoff detects numerical dependence, independently of solver accuracy.
 * For input=U*S*V^H, the retained U columns span the same numerical range but
 * discard the original column scaling and orientation. Callers use the result
 * as a basis, not as individually normalized copies of the original vectors.
 */
template <typename data_t>
Matrix<host_space, data_t> orthogonal_basis(const Matrix<host_space, data_t>& input)
{
  if (input.cols() == 0)
  {
    // LOBPCG has no history on its first iteration and may later discard all
    // correction directions. Preserve the row extent without calling SVD on n-by-0.
    return Matrix<host_space, data_t>({input.rows(), 0});
  }
  if (!eigensolver_all_finite(input))
  {
    throw std::invalid_argument("Non-finite eigensolver basis");
  }

  // Compute untruncated factors first, then choose the numerical rank explicitly.
  // This avoids the default SVD accuracy policy changing a solver's search space.
  // It also fixes economical SVD explicitly so an environment-selected randomized
  // algorithm does not change which small search directions are retained.
  auto work = input;
  SVD<host_space, data_t> svd;
  svd.svd_type = SVD<host_space, data_t>::svd_types::economical;
  svd.tolerance_relative = 0;
  svd.tolerance_absolute = 0;
  svd(work);
  using real_t = real_type_t<data_t>;
  const auto singular = svd.S.const_view();

  // Scale the cutoff by the largest singular value and problem size. The factor
  // 32 supplies roundoff margin after projection; it is not the user's residual
  // tolerance, since weak but independent directions can still be needed to converge.
  const real_t threshold = real_t(32) * std::numeric_limits<real_t>::epsilon() *
                           static_cast<real_t>(std::max(input.rows(), input.cols())) * singular(0);
  size_t rank = 0;
  while (rank < svd.S.size() && singular(rank) > threshold)
  {
    ++rank;
  }
  svd.U.resize({input.rows(), rank});
  return std::move(svd.U);
}

/**
 * @brief Return independent candidate directions orthogonal to an existing basis.
 * basis must have orthonormal columns. Two projection passes reduce roundoff
 * contamination when candidates nearly lie in that basis already.
 * The first pass subtracts basis*(basis^H*candidates). Repeating it removes
 * overlap left by cancellation before SVD normalizes the remaining directions.
 */
template <typename data_t>
Matrix<host_space, data_t> orthogonal_complement(
  const Matrix<host_space, data_t>& basis, Matrix<host_space, data_t> candidates)
{
  using real_t = real_type_t<data_t>;
  const real_t original_norm = norm_frobenius(candidates);
  for (size_t pass = 0; pass < 2; ++pass)
  {
    candidates -= basis * (basis.conjugate_transpose() * candidates);
  }

  // Compare against the pre-projection norm, not just the remaining block's norm.
  // Otherwise an SVD relative to a tiny roundoff remainder could promote that
  // remainder to unit vectors and destroy orthogonality with the existing basis.
  // This whole-block check complements the per-singular-value filtering above.
  if (norm_frobenius(candidates) <= real_t(64) * std::numeric_limits<real_t>::epsilon() * original_norm)
  {
    return Matrix<host_space, data_t>({basis.rows(), 0});
  }
  return orthogonal_basis(candidates);
}

/**
 * @brief Gaussian starting or enrichment columns using caller-owned randomness.
 * Complex entries have independent standard-normal real and imaginary parts.
 * Generation is serial because the distribution and generator both mutate state.
 * No normalization is needed here: QR/SVD or the local eigensolve subsequently
 * normalizes the span. Supplying the generator makes initialization and enrichment
 * reproducible for a fixed toolchain and call order, without hidden global RNG state.
 */
template <typename data_t, typename random_generator_t>
Matrix<host_space, data_t> random_normal_matrix(size_t rows, size_t cols, random_generator_t& generator)
{
  using real_t = real_type_t<data_t>;
  std::normal_distribution<real_t> normal(real_t(0), real_t(1));
  Matrix<host_space, data_t> output({rows, cols});
  auto output_view = output.view();
  for (size_t i = 0; i < output.size(); ++i)
  {
    if constexpr (std::is_same_v<data_t, real_t>)
    {
      output_view(i) = normal(generator);
    }
    else
    {
      output_view(i) = data_t(normal(generator), normal(generator));
    }
  }
  return output;
}
} // namespace boba::detail
#endif
