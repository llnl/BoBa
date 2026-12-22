// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception AND MIT
/*
 * Adapted from TT-Toolbox solve/dmrg_eig.m by Sergey Dolgov.
 * Copyright (C) 2009-2012 Ivan Oseledets, Sergey Dolgov, Vladimir Kazeev,
 * Thomas Mach, Olga Lebedeva, Dmitry Savostyanov, Pavel Zhlobich, Le Song
 *
 */
#pragma once

#include "BOBA/TensorTrain/TensorTrainEigenResult.hpp"
#include "BOBA/linear_algebra/LOBPCG.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/**
 * @brief Lowest eigenpairs of a Hermitian TT matrix, using one- or two-site DMRG.
 *
 * Port of https://github.com/oseledets/TT-Toolbox/blob/master/solve/dmrg_eig.m.
 * See Dolgov et al., Comput. Phys. Commun. (2014), doi:10.1016/j.cpc.2013.12.017.
 *
 * @par Scalar and block representation
 * `number_eigenpairs` is independent of `sites_per_step`: b eigenvectors share
 * ordinary three-index TT cores and one center with indices (left, mode, right,
 * state). The center is stored as a Matrix with b columns; its row index flattens
 * (left, mode, right) with left varying fastest. The state index is separate from
 * the TT ranks, and b=1 uses the same representation with a single column.
 * A two-site solve temporarily combines two adjacent physical modes in this center.
 *
 * @par Projected eigenproblem
 * For fixed surrounding cores, let F map center coefficients to the full tensor.
 * The block of full states is X=F*C, with one state per column of C. Keeping the
 * surrounding bases orthonormal gives F^H*F=I, so minimizing the sum of the b
 * Rayleigh quotients reduces to H*C=C*Lambda, C^H*C=I, where H=F^H*A*F.
 * The environments contract the fixed cores into H; F is never assembled.
 * Optimizing C improves the states inside the current frame, while moving the
 * center and adapting the ranks changes the frames available at later steps.
 *
 * @par Sweep algorithm
 * First right-orthogonalize the initial TT and contract the right environments.
 * At each step, optimize one or two sites while holding the surrounding bases
 * fixed. Split the optimized center by SVD, retaining an orthonormal core behind
 * the sweep and carrying the singular values and state index to the next site.
 * Two-site updates can grow ranks even for b=1; one-site scalar updates require
 * positive kickrank to grow ranks. A forward pass ends with a global residual
 * check; a backward pass prepares the next forward pass if more work is needed.
 *
 * @par Local solvers and convergence
 * Small local problems use HermitianEigen; larger ones use matrix-free LOBPCG.
 * LOBPCG accepts a block of initial vectors and Matrix-valued operator and optional
 * inverse-preconditioner callbacks; see LOBPCG.hpp for its residual criterion.
 * Local solves also stay dense when their dimension is less than 5*b, even with
 * max_direct_solve_size=0. All these eigensolvers currently require CPU/Eigen.
 * Dense, COO, and BCOO TT cores must represent a Hermitian operator; Hermiticity
 * is a caller precondition. TensorTrainEigenResult contains separate unit-norm TT
 * eigenvectors, ascending eigenvalues, residuals, and convergence diagnostics.
 * `result.converged` requires every final ||A*x-lambda*x|| / max(1, |lambda|) to
 * meet convergence_tolerance after truncation and a final block Rayleigh-Ritz
 * rotation. Rank or sweep limits can prevent convergence, so always check it.
 * This residual test certifies approximate eigenpairs. It does not prove that a
 * restricted or stagnant TT search space has found the globally lowest states.
 * The example therefore also compares the returned eigenvalues with a reference.
 * Sparse operator cores remain sparse in sweep contractions and residual checks.
 * Dense local solves construct a dense one- or two-site operator core per update;
 * larger cores use bounded column batches to assemble the projected matrix.
 *
 * @par Usage
 * With BoBa initialized and a Hermitian dense or sparse TT matrix named a:
 * @code{.cpp}
 * std::mt19937 generator(7891);
 * boba::TensorTrainDMRGEigensolver<double> solver;
 * solver.number_eigenpairs = 3;
 * solver.sites_per_step = 1;
 * auto result = solver.solve(a, generator);
 * // Inspect result.converged before using result.eigenvectors.
 * @endcode
 * The example checks a small finite-difference Hamiltonian against a dense
 * reference. --complex, --degenerate, and --residual_truncation exercise
 * additional cases; --iterative selects LOBPCG where the local dimension permits.
 * --operator_format coo or bcoo exercises the same solver with sparse cores.
 */
template <typename data_t>
struct TensorTrainDMRGEigensolver
{
  using real_t = real_type_t<data_t>;
  using matrix_t = Matrix<host_space, data_t>;
  using core_t = Tensor<3, host_space, data_t>;
  using operator_core_t = Tensor<4, host_space, data_t>;

  /// Number of lowest eigenstates sharing the TT bases.
  size_t number_eigenpairs = 1;
  /// One or two sites per local solve; a one-mode tensor always uses one site.
  size_t sites_per_step = 2;
  /// Maximum forward passes; a backward pass runs between successive passes.
  size_t max_sweeps = 20;
  /// Hard rank cap applied at every SVD split, even if it prevents convergence.
  size_t max_allowed_ranks = 1000;
  /// Maximum random complement columns appended to the retained basis per split.
  size_t kickrank = 0;
  /// Use a dense solve below this local dimension, or whenever dimension < 5*b.
  size_t max_direct_solve_size = 50;
  /// Maximum scalar entries in a temporary dense operator core; zero uses column batches.
  /// This excludes projected matrices and contraction workspace.
  size_t max_dense_operator_core_size = size_t(8) * 1024 * 1024;
  /// Iteration limit for each local LOBPCG solve.
  size_t local_max_iterations = 100;
  /// Required final scaled residual for every returned state.
  real_t convergence_tolerance = real_t(1.0e-8);
  /// Relative discarded SVD tail norm, divided by sqrt(tensor dimension) per split.
  real_t truncation_tolerance = real_t(1.0e-10);
  /// Tightens local solve tolerances and allows slack in residual-based truncation.
  real_t resid_damp = real_t(2);
  /// Use the local eigen-residual to choose rank instead of discarded SVD tail energy.
  bool residual_truncation = false;
  bool verbose = false;

  /**
   * @brief Solve from a random TT using caller-owned randomness.
   * The generator supplies both the initial cores and any later kickrank enrichment.
   * Boundary ranks are one; internal ranks start at min(max_allowed_ranks, max(b,2)).
   * Orthogonalization in the other overload reduces oversized starting bonds as needed.
   */
  template <size_t dimension, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  TensorTrainEigenResult<dimension, data_t> solve(
    const TensorTrainMatrix<dimension, host_space, data_t>& a,
    random_generator_t& generator) const
  {
    return solve_random<dimension>(a, generator);
  }

  /** @brief Solve from a random TT with native COO or BCOO operator cores. */
  template <size_t dimension, typename random_generator_t, typename sparse_core_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  TensorTrainEigenResult<dimension, data_t> solve(
    const SparseTensorTrainMatrix<dimension, host_space, data_t, sparse_core_t>& a,
    random_generator_t& generator) const
  {
    return solve_random<dimension>(a, generator);
  }

  /**
   * @brief Solve from a nonzero scalar TT; additional states get random center columns.
   * A sweep is a forward traversal, followed by a backward traversal if needed.
   * Convergence uses global residuals after truncation and final block Rayleigh-Ritz.
   * The initial TT's first local space must accommodate number_eigenpairs states.
   * @param a Dense, COO, or BCOO Hermitian operator with square modes and unit boundary ranks.
   * @param initial Scalar TT used to seed the first state and all shared TT bases.
   *        It is copied; additional states use random coefficients in its initial frame.
   * @param[in,out] generator Random source for additional states and rank enrichment.
   * @return Eigenpairs at the last forward pass, including when tolerances are unmet.
   */
  template <size_t dimension, typename random_generator_t, typename operator_t>
    requires(std::uniform_random_bit_generator<random_generator_t> &&
             (std::same_as<operator_t, TensorTrainMatrix<dimension, host_space, data_t>> ||
              is_sparse_tensor_train_matrix<operator_t, dimension, host_space, data_t>::value))
  TensorTrainEigenResult<dimension, data_t> solve(
    const operator_t& a,
    const TensorTrain<dimension, host_space, data_t>& initial,
    random_generator_t& generator) const
  {
    // 1. Validate the shared TT chain before constructing local projection spaces.
    BOBA_CALI_BEGIN("dmrg_eigen_solve");
    validate<dimension>(a);
    if (initial.sizes() != a.core_cols() || initial.ranks(0) != 1 || initial.ranks(dimension) != 1)
    {
      throw std::invalid_argument("DMRG eigen initial TT has incompatible dimensions or boundary ranks");
    }
    auto x = initial;
    for (size_t i = 0; i < dimension; ++i)
    {
      if (x.ranks(i) == 0 || x.ranks(i + 1) == 0 ||
          (i + 1 < dimension && x.cores[i].sizes(2) != x.cores[i + 1].sizes(0)))
      {
        throw std::invalid_argument("Invalid initial TT ranks");
      }
    }

    // 2. Put the center at site zero. Absorbing each R factor into the previous
    // core preserves the initial state while making the right basis orthonormal.
    // left[i] and right[i] contract sites [0,i) and [i,dimension), respectively.
    // Empty prefixes/suffixes contribute the scalar one. Initially only left[0]
    // is valid; forward updates will build the remaining left environments on demand.
    std::array<core_t, dimension + 1> left, right;
    left[0].resize({1, 1, 1});
    left[0].fill_with(data_t(1));
    right[dimension] = left[0];
    for (size_t end = dimension; end > 1; --end)
    {
      const size_t i = end - 1;

      // If G is the right unfolding, G^H=Q*R implies G=R^H*Q^H. Store Q^H
      // here and absorb R^H to the left; adjoints are essential for complex states.
      auto unfold = compute_unfold_right(x.cores[i]).conjugate_transpose();
      QR<host_space, data_t> qr;
      qr(unfold);
      x.cores[i] = reshape_from_matrix<3>(qr.Q.conjugate_transpose(),
                                          {qr.Q.cols(), x.sizes(i), x.cores[i].sizes(2)});
      auto previous = compute_unfold_left(x.cores[i - 1]) * qr.R.conjugate_transpose();
      x.cores[i - 1] = reshape_from_matrix<3>(previous,
                                              {x.cores[i - 1].sizes(0), x.sizes(i - 1), qr.Q.cols()});
      right[i] = environment(right[i + 1], x.cores[i], a.cores[i], false);
    }

    // 3. Lift the scalar state into a block center. Column zero retains the initial
    // state; random columns seed the remaining states in the same right TT basis.
    // A sufficiently large full tensor can still have too small a local frame for b
    // independent states. Reject that starting frame instead of reducing the block size.
    const size_t first_size = x.cores[0].size();
    if (first_size < number_eigenpairs)
    {
      throw std::invalid_argument("Initial TT local space is too small for the eigenvector block");
    }
    auto center = detail::random_normal_matrix<data_t>(first_size, number_eigenpairs, generator);
    auto first = reshape_to_matrix(x.cores[0], {first_size, 1});

    // All cores to the right are isometries, so this center norm is the full TT norm.
    const real_t first_norm = norm_frobenius(first);
    if (!detail::eigensolver_all_finite(first) || first_norm <= real_t(0))
    {
      throw std::invalid_argument("DMRG eigen initial TT must be finite and nonzero");
    }
    first *= data_t(real_t(1) / first_norm);
    center.replace_submatrix({0, first_size}, {0, 1}, first);

    // 4. Sweep the center through the train, optimizing and moving its state index.
    // x holds the shared ordinary cores, but the active core's values live only in
    // center. Do not treat x as a complete state until certify replaces that core.
    // A one-mode problem has no bonds to split and reduces to one local eigenproblem.
    TensorTrainEigenResult<dimension, data_t> result;
    const size_t width = dimension == 1 ? 1 : sites_per_step;
    for (size_t sweep = 0; sweep < max_sweeps; ++sweep)
    {
      for (size_t i = 0; i + width <= dimension; ++i)
      {
        // left[i] reflects the prefix just updated; right[i+width] excludes the
        // active sites and remains valid until the sweep reaches that suffix.
        update(a, x, left, right, center, i, width, true, result, generator);
      }

      // Local residuals are measured before SVD truncation, so certify the full
      // states at the right boundary before deciding whether another sweep is needed.
      certify(a, x, left[dimension - 1], center, result);
      result.sweeps = sweep + 1;
      if (verbose)
      {
        std::cout << "TensorTrainDMRGEigensolver: sweep " << result.sweeps
                  << ", residual " << result.residuals.max_reduce()
                  << ", ranks " << result.eigenvectors.front().ranks_string() << std::endl;
      }
      if (result.converged || sweep + 1 == max_sweeps)
      {
        break;
      }

      // Move back to site zero, rebuilding right environments for the next pass.
      // These steps solve local problems again, rather than merely moving a gauge.
      // The right-boundary certificate above is the returned result when we stop;

      // no unmeasured backward pass is performed after the final forward pass.
      for (size_t end = dimension - width + 1; end > 0; --end)
      {
        update(a, x, left, right, center, end - 1, width, false, result, generator);
      }
    }
    BOBA_CALI_END("dmrg_eigen_solve");
    return result;
  }

private:
  template <typename, bool>
  friend struct TensorTrainDMRGEigensolverBlock;

  template <size_t dimension, typename operator_t, typename random_generator_t>
  TensorTrainEigenResult<dimension, data_t> solve_random(
    const operator_t& a, random_generator_t& generator) const
  {
    validate<dimension>(a);
    TensorTrain<dimension, host_space, data_t> initial(a.core_rows());
    const size_t rank = std::min(max_allowed_ranks, std::max(number_eigenpairs, size_t(2)));
    for (size_t i = 0; i < dimension; ++i)
    {
      const size_t left = i == 0 ? 1 : rank;
      const size_t right = i + 1 == dimension ? 1 : rank;
      const auto values = detail::random_normal_matrix<data_t>(left * a.core_rows(i), right, generator);
      initial.cores[i] = reshape_from_matrix<3>(values, {left, a.core_rows(i), right});
    }
    return solve(a, initial, generator);
  }

  /**
   * @brief Check dimensions and TT connectivity without assembling the full operator.
   * Square physical modes and matching bond extents permit the local contractions;
   * they do not establish Hermiticity, which remains a caller precondition.
   */
  template <size_t dimension, typename operator_t>
  void validate(const operator_t& a) const
  {
    static_assert(dimension > 0);
    if (number_eigenpairs == 0 || (sites_per_step != 1 && sites_per_step != 2) ||
        max_sweeps == 0 || max_allowed_ranks == 0 ||
        !std::isfinite(convergence_tolerance) || convergence_tolerance <= real_t(0) ||
        !std::isfinite(truncation_tolerance) || truncation_tolerance < real_t(0) ||
        !std::isfinite(resid_damp) || resid_damp < real_t(1) ||
        a.core_rows() != a.core_cols())
    {
      throw std::invalid_argument("Invalid DMRG eigen options or nonsquare mode dimensions");
    }
    size_t capacity = 1;
    for (size_t i = 0; i < dimension; ++i)
    {
      if (a.core_rows(i) == 0 || a.cores[i].sizes(0) == 0 || a.cores[i].sizes(3) == 0 ||
          (i == 0 && a.cores[i].sizes(0) != 1) ||
          (i + 1 == dimension && a.cores[i].sizes(3) != 1) ||
          (i + 1 < dimension && a.cores[i].sizes(3) != a.cores[i + 1].sizes(0)))
      {
        throw std::invalid_argument("Invalid TT operator cores");
      }
      if (capacity < number_eigenpairs)
      {
        // Saturate once enough states fit, avoiding a product of all mode sizes.
        capacity = a.core_rows(i) >= (number_eigenpairs + capacity - 1) / capacity
                     ? number_eigenpairs
                     : capacity * a.core_rows(i);
      }
    }
    if (capacity < number_eigenpairs)
    {
      throw std::invalid_argument("More eigenvectors requested than the full dimension");
    }
  }

  /**
   * @brief Contract one physical mode and its adjacent operator bond.
   * BCOO applies each stored rank block to all remaining dense indices as a batch.
   * These are algebraic contractions: a left contraction transposes the block
   * without conjugating it; environment conjugation belongs to the bra TT core.
   */
  template <size_t tensor_dimension, typename operator_core_type>
  static Tensor<tensor_dimension, host_space, data_t> contract_operator_core(
    const Array<char, 4>& operator_labels, const operator_core_type& a,
    const Array<char, tensor_dimension>& input_labels,
    const Tensor<tensor_dimension, host_space, data_t>& input,
    const Array<char, tensor_dimension>& output_labels)
  {
    BOBA_CALI_BEGIN("dmrg_operator_core");
    if constexpr (!IsBCOOTensorType<operator_core_type>)
    {
      auto output = tensor_contraction<2>(operator_labels, a, input_labels, input, output_labels);
      BOBA_CALI_END("dmrg_operator_core");
      return output;
    }
    else
    {
      const auto common = get_common_labels<2>(operator_labels, input_labels);
      const bool from_right = common[0] == operator_labels[2] || common[0] == operator_labels[3];
      const size_t input_rank = from_right ? 3 : 0, input_mode = from_right ? 2 : 1;
      const size_t output_rank = from_right ? 0 : 3, output_mode = from_right ? 1 : 2;
      const Array<char, 2> contracted_labels{operator_labels[input_rank], operator_labels[input_mode]};
      const auto contracted = get_label_indices(input_labels, contracted_labels);
      boba_always_assert(input.sizes(contracted[0]) == a.sizes(input_rank) &&
                         input.sizes(contracted[1]) == a.sizes(input_mode),
                         "DMRG BCOO contraction extents do not match");
      std::vector<size_t> free(tensor_dimension - 2);
      Array<char, tensor_dimension> labels;
      Array<size_t, tensor_dimension> sizes;
      labels[0] = operator_labels[output_rank];
      labels[1] = operator_labels[output_mode];
      sizes[0] = a.sizes(output_rank);
      sizes[1] = a.sizes(output_mode);
      size_t next_free = 0;
      for (size_t d = 0; d < tensor_dimension; ++d)
      {
        if (d != contracted[0] && d != contracted[1])
        {
          free[next_free] = d;
          sizes[next_free + 2] = input.sizes(d);
          labels[next_free + 2] = input_labels[d];
          ++next_free;
        }
      }
      BOBA_CALI_SWITCH("dmrg_operator_core", "dmrg_bcoo_pack");
      const auto batch = unfold(input, {contracted[0], contracted[1]}, free);
      matrix_t output({sizes[0] * sizes[1], batch.cols()});
      output.fill_with_zeros();
      const auto indices = a.m_indices.const_view();
      BOBA_CALI_SWITCH("dmrg_bcoo_pack", "dmrg_bcoo_block_products");
      for (index_t block = 0; block < a.nonzero_blocks(); ++block)
      {
        const auto row = indices({block, 0}), col = indices({block, 1});
        const typename matrix_t::const_view_type values(
          a.m_values.const_data() + block * a.sizes(0) * a.sizes(3), {a.sizes(0), a.sizes(3)});
        const auto source_mode = from_right ? col : row;
        const auto target_mode = from_right ? row : col;
        const typename matrix_t::const_view_type source(
          batch.const_data() + a.sizes(input_rank) * source_mode,
          {a.sizes(input_rank), batch.cols()}, {1, batch.rows()});
        const typename matrix_t::view_type target(
          output.data() + sizes[0] * target_mode,
          {sizes[0], batch.cols()}, {1, output.rows()});
        ::boba::detail::eigen_gemm_accumulate(values, source, target, !from_right);
      }
      BOBA_CALI_SWITCH("dmrg_bcoo_block_products", "dmrg_bcoo_output");
      auto tensor = reshape_from_matrix<tensor_dimension>(output, sizes);
      permute(labels, tensor, output_labels);
      BOBA_CALI_END("dmrg_bcoo_output");
      return tensor;
    }
  }

  /**
   * @brief Extend the contraction of X^H*A*X across one ordinary shared core.
   * Left environments store (bra rank, ket rank, operator rank); right environments
   * store (ket rank, operator rank, bra rank), matching apply_local's contractions.
   * The center is excluded, so these environments are shared by all states.
   * In the labels below x/X are incoming/outgoing ket bonds, y/Y are bra bonds,
   * a/b are operator bonds, and m/n are input/output physical modes. Only the
   * bra core is conjugated; conjugating both cores would give the wrong complex form.
   */
  template <typename operator_core_type>
  static core_t environment(const core_t& previous, const core_t& x, const operator_core_type& a, bool forward)
  {
    return environment(previous, x, a, x, forward);
  }

  template <typename operator_core_type>
  static core_t environment(const core_t& previous, const core_t& bra, const operator_core_type& a, const core_t& ket, bool forward)
  {
    BOBA_CALI_MARK;
    const auto conjugate = get_conj(bra);
    if (forward)
    {
      // Close the old left bonds and this physical site, leaving (Y,X,b) as the
      // new open boundary. Thus each visited prefix is contracted only once per pass.
      auto first = tensor_contraction<1>({'y', 'n', 'Y'}, conjugate, {'y', 'x', 'a'}, previous, {'n', 'Y', 'x', 'a'});
      auto second = contract_operator_core({'a', 'n', 'm', 'b'}, a, {'n', 'Y', 'x', 'a'}, first, {'m', 'b', 'Y', 'x'});
      return tensor_contraction<2>({'m', 'b', 'Y', 'x'}, second, {'x', 'm', 'X'}, ket, {'Y', 'X', 'b'});
    }

    // From the right, close outgoing bonds instead and leave (x,a,y) open.
    auto first = tensor_contraction<1>({'x', 'm', 'X'}, ket, {'X', 'b', 'Y'}, previous, {'x', 'm', 'b', 'Y'});
    auto second = contract_operator_core({'a', 'n', 'm', 'b'}, a, {'x', 'm', 'b', 'Y'}, first, {'a', 'n', 'x', 'Y'});
    return tensor_contraction<2>({'a', 'n', 'x', 'Y'}, second, {'y', 'n', 'Y'}, conjugate, {'x', 'a', 'y'});
  }

  /**
   * @brief Apply the projected operator to every center column without assembling it.
   * Surrounding TT bases are orthonormal, so their projected mass matrix is identity.
   * The label s is the state index and remains free in every contraction;
   * next == nullptr selects one site, otherwise the two operator cores stay separate.
   * input has l*n*r rows for one site, or l*n*m*r for two. Its column count can
   * exceed number_eigenpairs when LOBPCG applies H to an enlarged search basis.
   * Both branches restore exactly that matrix layout for the callback's caller.
   */
  template <typename operator_core_type>
  static matrix_t apply_local(const core_t& left, const operator_core_type& a, const operator_core_type* next, const core_t& right, const matrix_t& input)
  {
    BOBA_CALI_MARK;
    const size_t l = left.sizes(1), r = right.sizes(0), b = input.cols();
    if (next == nullptr)
    {
      // One site: attach the right environment, apply the core, then close the left.
      auto tensor = reshape_from_matrix<4>(input, {l, a.sizes(2), r, b});
      auto first = tensor_contraction<1>({'x', 'm', 'X', 's'}, tensor, {'X', 'c', 'Y'}, right, {'x', 'm', 's', 'c', 'Y'});
      auto second = contract_operator_core({'a', 'n', 'm', 'c'}, a, {'x', 'm', 's', 'c', 'Y'}, first, {'a', 'n', 'x', 's', 'Y'});
      auto output = tensor_contraction<2>({'y', 'x', 'a'}, left, {'a', 'n', 'x', 's', 'Y'}, second, {'y', 'n', 'Y', 's'});
      return reshape_to_matrix(output, {output.size() / b, b});
    }

    // Two sites: pass through the right operator core before the left core,
    // avoiding a dense matrix on the product of their physical dimensions.
    auto tensor = reshape_from_matrix<5>(input, {l, a.sizes(2), next->sizes(2), r, b});
    auto first = tensor_contraction<1>({'x', 'm', 'k', 'X', 's'}, tensor, {'X', 'c', 'Y'}, right, {'x', 'm', 'k', 's', 'c', 'Y'});
    auto second = contract_operator_core({'b', 'j', 'k', 'c'}, *next, {'x', 'm', 'k', 's', 'c', 'Y'}, first, {'b', 'j', 'x', 'm', 's', 'Y'});
    auto third = contract_operator_core({'a', 'n', 'm', 'b'}, a, {'b', 'j', 'x', 'm', 's', 'Y'}, second, {'a', 'n', 'j', 'x', 's', 'Y'});
    auto output = tensor_contraction<2>({'y', 'x', 'a'}, left, {'a', 'n', 'j', 'x', 's', 'Y'}, third, {'y', 'n', 'j', 'Y', 's'});
    return reshape_to_matrix(output, {output.size() / b, b});
  }

  /**
   * @brief Merge sparse cores directly into dense storage, without entry filtering.
   * Output/input modes are paired with the first site's mode varying fastest.
   * COO entries join on the shared operator bond; BCOO multiplies stored rank blocks.
   */
  template <typename operator_core_type>
  static operator_core_t merge_sparse_operator_cores(const operator_core_type& a, const operator_core_type& next)
  {
    BOBA_CALI_MARK;
    const size_t rows = a.sizes(1) * next.sizes(1), cols = a.sizes(2) * next.sizes(2);
    operator_core_t merged({a.sizes(0), rows, cols, next.sizes(3)});
    merged.fill_with_zeros();
    if constexpr (IsBCOOTensorType<operator_core_type>)
    {
      const auto left_indices = a.m_indices.const_view();
      const auto right_indices = next.m_indices.const_view();
      for (index_t first = 0; first < a.nonzero_blocks(); ++first)
      {
        const typename matrix_t::const_view_type left_block(
          a.m_values.const_data() + first * a.sizes(0) * a.sizes(3), {a.sizes(0), a.sizes(3)});
        for (index_t second = 0; second < next.nonzero_blocks(); ++second)
        {
          const auto row = left_indices({first, 0}) + a.sizes(1) * right_indices({second, 0});
          const auto col = left_indices({first, 1}) + a.sizes(2) * right_indices({second, 1});
          const typename matrix_t::const_view_type right_block(
            next.m_values.const_data() + second * next.sizes(0) * next.sizes(3), {next.sizes(0), next.sizes(3)});
          const typename matrix_t::view_type output(
            merged.data() + a.sizes(0) * (row + rows * col), {a.sizes(0), next.sizes(3)},
            {1, a.sizes(0) * rows * cols});
          ::boba::detail::eigen_gemm_accumulate(left_block, right_block, output);
        }
      }
    }
    else
    {
      const auto first_view = a.const_view(), second_view = next.const_view();
      const auto first_values = a.values().const_view(), second_values = next.values().const_view();
      std::vector<index_t> offsets(a.sizes(3) + 1, 0);
      for (index_t entry = 0; entry < next.nnz(); ++entry)
      {
        const auto coordinates = second_view.entry_multiindex(entry);
        ++offsets[coordinates[0] + 1];
      }
      for (size_t bond = 0; bond < a.sizes(3); ++bond)
      {
        offsets[bond + 1] += offsets[bond];
      }
      auto cursor = offsets;
      std::vector<index_t> order(next.nnz());
      for (index_t entry = 0; entry < next.nnz(); ++entry)
      {
        const auto coordinates = second_view.entry_multiindex(entry);
        order[cursor[coordinates[0]]++] = entry;
      }
      auto output = merged.view();
      for (index_t entry = 0; entry < a.nnz(); ++entry)
      {
        const auto first = first_view.entry_multiindex(entry);
        for (index_t position = offsets[first[3]]; position < offsets[first[3] + 1]; ++position)
        {
          const auto other = order[position];
          const auto second = second_view.entry_multiindex(other);
          output({first[0], first[1] + a.sizes(1) * second[1], first[2] + a.sizes(2) * second[2], second[3]}) +=
            first_values(entry) * second_values(other);
        }
      }
    }
    return merged;
  }

  /**
   * @brief Assemble through a temporary dense operator core when its size permits.
   * Larger sparse cores use column batches without constructing the dense core.
   */
  template <typename operator_core_type>
  matrix_t local_matrix(const core_t& left, const operator_core_type& a, const operator_core_type* next, const core_t& right) const
  {
    BOBA_CALI_MARK;
    if constexpr (IsSparseCoreType<operator_core_type>)
    {
      size_t capacity = max_dense_operator_core_size;
      const std::array<size_t, 6> extents{a.sizes(0), a.sizes(1), a.sizes(2),
        next == nullptr ? 1 : next->sizes(1), next == nullptr ? 1 : next->sizes(2),
        next == nullptr ? a.sizes(3) : next->sizes(3)};
      bool fits = true;
      for (const size_t extent : extents)
      {
        if (extent > capacity)
        {
          fits = false;
          break;
        }
        capacity /= extent;
      }
      if (fits)
      {
        const auto core = next == nullptr ? to_dense(a) : merge_sparse_operator_cores(a, *next);
        return bfun3_matrix(left, core, right);
      }
      const size_t size = left.sizes(1) * a.sizes(2) * right.sizes(0) *
                          (next == nullptr ? 1 : next->sizes(2));
      matrix_t matrix({size, size});
      for (size_t first = 0; first < size; first += 16)
      {
        const size_t last = std::min(size, first + 16);
        matrix_t basis({size, last - first});
        basis.fill_with_zeros();
        auto view = basis.view();
        for (size_t column = first; column < last; ++column)
        {
          view({column, column - first}) = data_t(1);
        }
        matrix.replace_submatrix({0, size}, {first, last}, apply_local(left, a, next, right, basis));
      }
      return matrix;
    }
    else
    {
      if (next == nullptr)
      {
        return bfun3_matrix(left, a, right);
      }
      auto merged = tensor_contraction<1>({'a', 'i', 'j', 'b'}, a, {'b', 'k', 'l', 'c'}, *next, {'a', 'i', 'k', 'j', 'l', 'c'});
      auto core = reshape<4>(merged,
                             {a.sizes(0), a.sizes(1) * next->sizes(1), a.sizes(2) * next->sizes(2), next->sizes(3)});
      return bfun3_matrix(left, core, right);
    }
  }

  /**
   * @brief Optimize the local state block, then move it one site in the sweep direction.
   * On entry center belongs to site i (forward) or i+width-1 (backward).
   * Ordinary cores outside the center provide orthonormal projection bases.
   * On exit the completed core and its environment are updated; the new active
   * core in x carries only shape information, with its values stored in center.
   * At a terminal one-site step, only center is optimized and no factor is moved.
   * left[i] and right[i+width] exclude the active block and are the only cached
   * environments read by the local solve. Each exit rebuilds the environment on
   * the completed side; caches spanning the new center must not be consumed.
   */
  template <size_t dimension, typename operator_t, typename random_generator_t>
  void update(const operator_t& a,
              TensorTrain<dimension, host_space, data_t>& x,
              std::array<core_t, dimension + 1>& left,
              std::array<core_t, dimension + 1>& right,
              matrix_t& center,
              size_t i,
              size_t width,
              bool forward,
              TensorTrainEigenResult<dimension, data_t>& result,
              random_generator_t& generator) const
  {
    BOBA_CALI_BEGIN("dmrg_merge");
    const size_t last = i + width - 1;
    const size_t l = x.cores[i].sizes(0), r = x.cores[last].sizes(2);
    const size_t n = x.sizes(i), m = width == 2 ? x.sizes(last) : 1;

    // 1. Form the optimization block. For two sites, merge the center with its
    // neighbor but keep the state index as the final, uncontracted index.
    if (width == 2)
    {
      if (forward)
      {
        // The left site owns s. Contract only its TT bond q with the right neighbor.
        auto active = reshape_from_matrix<4>(center, {l, n, x.cores[last].sizes(0), number_eigenpairs});
        auto merged = tensor_contraction<1>({'l', 'n', 'q', 's'}, active, {'q', 'm', 'r'}, x.cores[last], {'l', 'n', 'm', 'r', 's'});
        center = reshape_to_matrix(merged, {l * n * m * r, number_eigenpairs});
      }
      else
      {
        // On the return pass the right site owns s. Restore the same (l,n,m,r,s)
        // ordering so dense and iterative local solvers see an identical interface.
        auto active = reshape_from_matrix<4>(center, {x.cores[i].sizes(2), m, r, number_eigenpairs});
        auto merged = tensor_contraction<1>({'l', 'n', 'q'}, x.cores[i], {'q', 'm', 'r', 's'}, active, {'l', 'n', 'm', 'r', 's'});
        center = reshape_to_matrix(merged, {l * n * m * r, number_eigenpairs});
      }
    }
    if (center.rows() < number_eigenpairs)
    {
      throw std::invalid_argument("Local DMRG space cannot hold the requested eigenvectors");
    }

    // 2. Solve the projected Hermitian problem for the b lowest states. Dense
    // fallback also handles blocks too large relative to the local search space.
    // LOBPCG's trial space can contain about 3*b vectors. The 5*b threshold is a
    // practical small-problem fallback, shared with LOBPCG, rather than a TT rank rule.
    const auto* next = width == 2 ? &a.cores[last] : nullptr;
    result.max_local_size = std::max(result.max_local_size, center.rows());
    auto apply = [&](const matrix_t& input)
    {
      ++result.local_operator_applications;
      return apply_local(left[i], a.cores[i], next, right[last + 1], input);
    };
    Vector<host_space, real_t> values;
    if (center.rows() < max_direct_solve_size || center.rows() / number_eigenpairs < 5)
    {
      BOBA_CALI_SWITCH("dmrg_merge", "dmrg_dense_assembly");
      const auto matrix = local_matrix(left[i], a.cores[i], next, right[last + 1]);
      BOBA_CALI_SWITCH("dmrg_dense_assembly", "dmrg_dense_eigendecomposition");
      HermitianEigen<host_space, data_t> eig;
      eig(matrix);
      center = eig.eigenvectors.get_submatrix({0, center.rows()}, {0, number_eigenpairs});
      values = eig.eigenvalues.get_subvector({0, number_eigenpairs});
      ++result.dense_local_solves;
      BOBA_CALI_SWITCH("dmrg_dense_eigendecomposition", "dmrg_local_solve");
    }
    else
    {
      BOBA_CALI_SWITCH("dmrg_merge", "dmrg_iterative_solve");
      LOBPCG<data_t> solver;
      solver.max_iterations = local_max_iterations;

      // Reserve accuracy for the other sites and for the following truncation.
      // The sqrt(d) factor apportions an error budget across sites; resid_damp
      // asks for a tighter solve before compression. Only certify tests the final
      // global tolerance, since these local budgets do not guarantee that result.
      solver.tolerance_relative = convergence_tolerance / (std::sqrt(real_t(dimension)) * resid_damp);
      solver.tolerance_absolute = solver.tolerance_relative;

      // Reuse the incoming center as the initial Ritz block. A local iteration
      // limit still supplies a usable update; subsequent sweeps may improve it.
      auto local = solver.solve(apply, center);
      result.local_iterations += local.iterations;
      center = std::move(local.eigenvectors);
      values = std::move(local.eigenvalues);
      ++result.iterative_local_solves;
      if (!local.converged)
      {
        ++result.unconverged_local_solves;
      }
      BOBA_CALI_SWITCH("dmrg_iterative_solve", "dmrg_local_solve");
    }
    if (width == 1 && ((forward && last + 1 == dimension) || (!forward && i == 0)))
    {
      // At the terminal site there is no neighboring core to receive a factor.
      BOBA_CALI_END("dmrg_local_solve");
      return;
    }

    // 3. Put the state index on the side that will keep moving. For b states,
    // the matrix shapes passed to SVD are:
    //                    forward                 backward
    //   one site         (l*n) x (r*b)           (b*l) x (n*r)
    //   two sites        (l*n) x (m*r*b)         (b*l*n) x (m*r)
    // Thus a one-site scalar split cannot grow the crossed bond: its rank is at
    // most r forward or l backward. A moving block or a second physical site
    // provides extra columns/rows and can grow the bond even without kickrank.
    // For the backward unfolding {2,0} makes s the fastest row index. If p,q index
    // the left/right groups, center(p+split_left*q,s) becomes unfolding(s+b*p,q).
    const size_t split_left = forward ? l * n : (width == 2 ? l * n : l);
    BOBA_CALI_SWITCH("dmrg_local_solve", "dmrg_split_svd");
    const size_t split_right = center.rows() / split_left;
    auto unfolding = forward
                       ? reshape(center, {split_left, split_right * number_eigenpairs})
                       : unfold(reshape_from_matrix<3>(center, {split_left, split_right, number_eigenpairs}), {2, 0}, {1});
    SVD<host_space, data_t> svd;

    // Keep the full economical factors here; the rank policy below owns truncation.
    // Explicit economical SVD also prevents an environment-selected randomized
    // SVD from adding a separate approximation before either rank criterion is tested.
    svd.svd_type = SVD<host_space, data_t>::svd_types::economical;
    svd.tolerance_relative = 0;
    svd.tolerance_absolute = 0;
    svd(unfolding);
    BOBA_CALI_SWITCH("dmrg_split_svd", "dmrg_truncation");

    // 4. Choose the retained rank from discarded squared singular values, or
    // reconstruct candidate blocks and test their local eigen-residual instead.
    // The SVD tail measures Frobenius error of the entire block, including all b
    // states. Compare squared norms to avoid square roots in the rank search and
    // keep at least one direction so the TT bond never becomes empty.
    const auto singular = svd.S.const_view();
    const real_t singular_norm = norm_frobenius(svd.S);
    size_t rank = svd.S.size();
    const real_t threshold = truncation_tolerance / std::sqrt(real_t(dimension));
    real_t tail = real_t(0);
    while (rank > 1)
    {
      const real_t candidate = tail + singular(rank - 1) * singular(rank - 1);
      if (candidate > threshold * threshold * singular_norm * singular_norm)
      {
        break;
      }
      tail = candidate;
      --rank;
    }
    if (residual_truncation)
    {
      // Allow truncation error proportional to the local solve's achieved residual,
      // with a tolerance floor so an almost exact local solve need not keep all ranks.
      // Each candidate is tested with the local Ritz values held fixed, without
      // renormalizing or solving another eigenproblem. This measures how compression
      // damages H*C-C*Lambda. The final certificate later restores orthonormal states.
      matrix_t scaled;
      apply_as_diagonal_right(values, center, scaled);
      const real_t target = resid_damp * std::max(
                                           norm_frobenius(apply(center) - scaled),
                                           convergence_tolerance / std::sqrt(real_t(dimension)) * std::max(real_t(1), norm_frobenius(values)));
      rank = svd.S.size();

      // Search from the smallest rank upward. If none passes, retain the full
      // available factors before applying the hard cap below.
      for (size_t candidate = 1; candidate <= svd.S.size(); ++candidate)
      {
        auto truncated = svd;
        truncated.truncate(candidate);
        const auto trial = restore_solution(truncated.reform_matrix(), split_left, split_right, forward);
        apply_as_diagonal_right(values, trial, scaled);
        if (norm_frobenius(apply(trial) - scaled) <= target)
        {
          rank = candidate;
          break;
        }
      }
    }

    // The hard cap takes precedence over either accuracy criterion. The basis is
    // U forward and V backward; the other factor carries S and the state index.
    // From unfolding=U*S*V^H, forward keeps U and transfers S*V^H; backward
    // keeps V^H as the right-orthonormal core and transfers U*S to the left.
    rank = std::min(rank, max_allowed_ranks);
    BOBA_CALI_SWITCH("dmrg_truncation", "dmrg_transfer");
    svd.truncate(rank);
    auto basis = forward ? svd.U : svd.V;
    auto factor = forward ? svd.V.conjugate_transpose() : svd.U;
    if (forward)
    {
      apply_as_diagonal_left_in_place(svd.S, factor);
    }
    else
    {
      apply_as_diagonal_right_in_place(svd.S, factor);
    }

    // 5. Enrich the next search space with random orthogonal directions. Zero
    // padding their coefficients preserves the current block while allowing growth.
    // For example, [U,E]*[S*V^H;0] equals U*S*V^H, yet the next local solve can
    // assign nonzero coefficients to E. Bound the addition by both the rank cap
    // and the dimension of the unused orthogonal complement.
    const size_t extra = std::min({kickrank, max_allowed_ranks - rank, basis.rows() - rank});
    if (extra > 0)
    {
      const auto random = detail::random_normal_matrix<data_t>(basis.rows(), extra, generator);
      const auto enrichment = detail::orthogonal_complement(basis, random);
      basis = concatenate_columns(basis, enrichment);
      matrix_t padding(forward ? Array<size_t, 2>{enrichment.cols(), factor.cols()}
                               : Array<size_t, 2>{factor.rows(), enrichment.cols()});
      padding.fill_with_zeros();
      factor = forward ? concatenate_rows(factor, padding) : concatenate_columns(factor, padding);
      rank = basis.cols();
    }

    // 6. Commit the completed core and move the remaining block. A two-site split
    // already contains the next site's mode; a one-site split must absorb its neighbor.
    if (forward)
    {
      x.cores[i] = reshape_from_matrix<3>(basis, {l, n, rank});
      if (width == 2)
      {
        center = reshape(factor, {rank * m * r, number_eigenpairs});
      }
      else
      {
        // Here factor has indices (new bond, old right bond, state). Contract
        // the old right bond with the untouched neighbor to make the next center.
        auto tensor = reshape_from_matrix<3>(factor, {rank, r, number_eigenpairs});
        auto shifted = tensor_contraction<1>({'p', 'r', 's'}, tensor, {'r', 'm', 'q'}, x.cores[i + 1], {'p', 'm', 'q', 's'});
        center = reshape_to_matrix(shifted, {rank * x.sizes(i + 1) * x.cores[i + 1].sizes(2), number_eigenpairs});
      }

      // Resize only the active core's placeholder; its old entries are no longer
      // the state. Cache the completed prefix using the ordinary core just stored.
      x.cores[i + 1].resize({rank, x.sizes(i + 1), x.cores[i + 1].sizes(2)});
      left[i + 1] = environment(left[i], x.cores[i], a.cores[i], true);
    }
    else
    {
      // V has orthonormal columns, so V^H has the orthonormal rows required of
      // a right TT basis. An ordinary transpose would fail for complex states.
      x.cores[last] = reshape_from_matrix<3>(basis.conjugate_transpose(), {rank, width == 2 ? m : n, r});
      if (width == 2)
      {
        center = restore_solution(factor, l * n, rank, false);
      }
      else
      {
        // Backward rows are (state, old left bond). Absorb the untouched left
        // neighbor, then move state back to the final index of the new center.
        auto tensor = reshape_from_matrix<3>(factor, {number_eigenpairs, l, rank});
        auto shifted = tensor_contraction<1>({'p', 'm', 'l'}, x.cores[i - 1], {'s', 'l', 'r'}, tensor, {'p', 'm', 'r', 's'});
        center = reshape_to_matrix(shifted, {x.cores[i - 1].sizes(0) * x.sizes(i - 1) * rank, number_eigenpairs});
      }
      x.cores[last - 1].resize({x.cores[last - 1].sizes(0), x.sizes(last - 1), rank});
      right[last] = environment(right[last + 1], x.cores[last], a.cores[last], false);
    }
    BOBA_CALI_END("dmrg_transfer");
  }

  /**
   * @brief Undo the direction-dependent unfolding, returning one column per state.
   * Forward data is already ordered (left, right, state); backward rows interleave
   * (state, left), so fold reverses that permutation before flattening physical rows.
   * In symbols the backward conversion is
   * output(p+l*q,s) = unfolding(s+number_eigenpairs*p,q).
   * This same conversion is needed for residual-truncation trials and for the
   * remaining factor after a backward two-site split.
   */
  matrix_t restore_solution(const matrix_t& unfolding, size_t l, size_t r, bool forward) const
  {
    if (forward)
    {
      return reshape(unfolding, {l * r, number_eigenpairs});
    }
    const auto tensor = fold<3>(unfolding, {l, r, number_eigenpairs}, {2, 0}, {1});
    return reshape_to_matrix(tensor, {l * r, number_eigenpairs});
  }

  /**
   * @brief Final Rayleigh-Ritz rotation and full TT residual check at the right boundary.
   * The left basis is orthonormal, so orthonormalizing center orthonormalizes the
   * full states. This also detects loss of block independence caused by truncation.
   */
  template <size_t dimension, typename operator_t>
  void certify(const operator_t& a,
               const TensorTrain<dimension, host_space, data_t>& x,
               const core_t& left,
               matrix_t& center,
               TensorTrainEigenResult<dimension, data_t>& result) const
  {
    // Restore an orthonormal block and diagonalize A within its current span.
    BOBA_CALI_BEGIN("dmrg_certify_ritz");
    // Separate SVD truncations can spoil mutual orthogonality. Losing a whole
    // state is an error: silently returning a smaller block would violate b.
    auto basis = detail::orthogonal_basis(center);
    if (basis.cols() != number_eigenpairs)
    {
      throw std::runtime_error("DMRG truncation lost independent states; increase max_allowed_ranks or tighten truncation");
    }
    core_t right({1, 1, 1});
    right.fill_with(data_t(1));
    using operator_core_type = std::remove_cvref_t<decltype(a.cores[dimension - 1])>;
    const auto image = apply_local(left, a.cores[dimension - 1], static_cast<const operator_core_type*>(nullptr), right, basis);
    HermitianEigen<host_space, data_t> eig;
    eig(basis.conjugate_transpose() * image);

    // This small Ritz rotation reorders/mixes states within their retained span;

    // it cannot recover directions discarded by rank truncation.
    center = basis * eig.eigenvectors;
    result.eigenvalues = std::move(eig.eigenvalues);
    const auto values_view = result.eigenvalues.const_view();

    // Materialize separate ordinary TTs and evaluate A*x-lambda*x in the full
    // TT space. A small projected residual alone would miss error outside the span.
    // The left cores are shared bases, so replacing the last core with a center
    // column recovers each complete state. TT matvec/subtraction and the TT norm
    // evaluate the residual without decompressing the global tensor.
    result.residuals.resize({number_eigenpairs});
    auto residual_view = result.residuals.view();
    result.eigenvectors.clear();
    result.converged = true;
    BOBA_CALI_SWITCH("dmrg_certify_ritz", "dmrg_certify_residuals");
    for (size_t state = 0; state < number_eigenpairs; ++state)
    {
      auto vector = x;
      vector.cores[dimension - 1] = reshape_from_matrix<3>(
        center.extract_columns(state),
        {x.cores[dimension - 1].sizes(0), x.sizes(dimension - 1), 1});
      const real_t value = values_view(state);
      const auto residual = a * vector - vector * data_t(value);

      // The unit floor gives an absolute test near zero eigenvalues and a relative
      // test for large ones. All states must pass; a block average can hide one failure.
      const real_t error = norm_frobenius(residual) / std::max(real_t(1), std::abs(value));
      residual_view(state) = error;
      result.converged = result.converged && std::isfinite(error) && error <= convergence_tolerance;
      result.eigenvectors.push_back(std::move(vector));
    }
    BOBA_CALI_END("dmrg_certify_residuals");
  }
};
} // namespace boba
#endif
