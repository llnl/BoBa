// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include "BOBA/TensorTrain/TensorTrainDMRGEigensolver.hpp"
#include "BOBA/TensorTrain/TensorTrainEigenResultBlock.hpp"
#include "BOBA/TensorTrain/TensorTrainGeneralEigenResultBlock.hpp"
#include "BOBA/linear_algebra/KrylovSchur.hpp"
#include "BOBA/blocks/BlockOperator.hpp"

#if defined(BOBA_ENABLE_EIGEN) && !defined(BOBA_CUDA) && !defined(BOBA_HIP)
namespace boba
{
/**
 * @brief Shared block TT sweep engine; Hermitian by default, complex Schur based when hermitian=false.
 *
 * Components have independent mode sizes, TT ranks, and orthonormal surrounding
 * bases F_i. Every site solves the coupled problem H_ij=F_i^H*A_ij*F_j with
 * stacked center coefficients. The state index is shared across components;
 * normalization and Ritz rotations apply to the whole block vector.
 *
 * Options are inherited from TensorTrainDMRGEigensolver. Both sweep widths and
 * dense/COO/BCOO blocks are supported. Projected dense matrices are assembled in
 * column batches without creating dense operator cores, so
 * max_dense_operator_core_size is unnecessary for this solver.
 * In the default specialization, Hermiticity including A_ji=A_ij^H is a caller precondition. Empty blocks mean
 * zero. Rank and sweep limits can prevent convergence; inspect result.converged.
 * Residual convergence does not guarantee the globally lowest eigenvalues.
 * The general specialization is used by TensorTrainDMRGGeneralEigensolverBlock;
 * its shared states form an orthonormal Schur basis rather than orthogonal eigenvectors.
 */
template <typename data_t, bool hermitian = true>
struct TensorTrainDMRGEigensolverBlock : TensorTrainDMRGEigensolver<data_t>
{
  using base_t = TensorTrainDMRGEigensolver<data_t>;
  using real_t = typename base_t::real_t;
  using matrix_t = typename base_t::matrix_t;
  using core_t = typename base_t::core_t;
  template <size_t dimension>
  using result_t = std::conditional_t<hermitian, TensorTrainEigenResultBlock<dimension, data_t>,
                                     TensorTrainGeneralEigenResultBlock<dimension, data_t>>;
  static_assert(hermitian || std::same_as<data_t, std::complex<real_t>>);
  /// General specialization's eigenvalue order; unused by Hermitian solves.
  EigenvalueTarget eigenvalue_target = EigenvalueTarget::smallest_real_part;
  /// Maximum general local Arnoldi basis size; enlarged to number_eigenpairs+1 when needed.
  size_t local_max_subspace_size = 32;

  /** @brief Solve from random component TTs; each component's sizes must be inferable from a nonempty block. */
  template <size_t dimension, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  result_t<dimension> solve(
    const BlockOperator<TensorTrainMatrix<dimension, host_space, data_t>>& a,
    random_generator_t& generator) const
  {
    BOBA_CALI_MARK
    return solve_random<dimension>(a, generator);
  }

  /** @brief Solve with native sparse operator cores and random component TTs. */
  template <size_t dimension, typename sparse_core_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t>)
  result_t<dimension> solve(
    const BlockOperator<SparseTensorTrainMatrix<dimension, host_space, data_t, sparse_core_t>>& a,
    random_generator_t& generator) const
  {
    BOBA_CALI_MARK
    return solve_random<dimension>(a, generator);
  }

  /**
   * @brief Seed the first state with a nonzero block TT and randomize additional center columns.
   * The initial vector is copied. Individual zero components and entirely zero
   * operator rows are allowed when the initial vector supplies their dimensions.
   */
  template <size_t dimension, typename operator_t, typename random_generator_t>
    requires(std::uniform_random_bit_generator<random_generator_t> &&
             (std::same_as<operator_t, TensorTrainMatrix<dimension, host_space, data_t>> ||
              is_sparse_tensor_train_matrix<operator_t, dimension, host_space, data_t>::value))
  result_t<dimension> solve(
    const BlockOperator<operator_t>& a,
    const BlockVector<TensorTrain<dimension, host_space, data_t>>& initial,
    random_generator_t& generator) const
  {
    BOBA_CALI_BEGIN("block_eigen_setup");
    static_assert(dimension > 0);
    if (initial.block_size != a.block_rows || initial.vector_blocks.size() != initial.block_size)
    {
      throw std::invalid_argument("Block DMRG initial component count does not match the operator");
    }
    std::vector<Array<size_t, dimension>> sizes(initial.block_size);
    for (size_t k = 0; k < initial.block_size; ++k)
    {
      sizes[k] = initial(k).sizes();
    }
    validate(a, sizes);
    auto x = initial;
    std::vector<matrix_t> centers(x.block_size);
    size_t first_size = 0;
    real_t norm_squared = 0;
    for (size_t k = 0; k < x.block_size; ++k)
    {
      for (size_t i = 0; i < dimension; ++i)
      {
        const auto& core = x(k).cores[i];
        if (core.sizes(1) != sizes[k][i] || core.sizes(0) == 0 || core.sizes(2) == 0 ||
            (i == 0 && core.sizes(0) != 1) || (i + 1 == dimension && core.sizes(2) != 1) ||
            (i + 1 < dimension && core.sizes(2) != x(k).cores[i + 1].sizes(0)) ||
            !detail::eigensolver_all_finite(reshape_to_matrix(core, {core.size(), 1})))
        {
          throw std::invalid_argument("Invalid block DMRG initial TT cores");
        }
      }
      for (size_t end = dimension; end > 1; --end)
      {
        const size_t i = end - 1;
        QR<host_space, data_t> qr;
        auto unfolding = compute_unfold_right(x(k).cores[i]).conjugate_transpose();
        qr(unfolding);
        x(k).cores[i] = reshape_from_matrix<3>(qr.Q.conjugate_transpose(),
                                               {qr.Q.cols(), sizes[k][i], x(k).cores[i].sizes(2)});
        const auto previous = compute_unfold_left(x(k).cores[i - 1]) * qr.R.conjugate_transpose();
        x(k).cores[i - 1] = reshape_from_matrix<3>(previous,
                                                   {x(k).cores[i - 1].sizes(0), sizes[k][i - 1], qr.Q.cols()});
      }
      centers[k] = reshape_to_matrix(x(k).cores[0], {x(k).cores[0].size(), 1});
      const real_t norm = norm_frobenius(centers[k]);
      norm_squared += norm * norm;
      first_size += centers[k].rows();
    }
    if (!std::isfinite(norm_squared) || norm_squared <= real_t(0) || first_size < this->number_eigenpairs)
    {
      throw std::invalid_argument("Block DMRG initial vector must be nonzero with sufficient local capacity");
    }
    for (auto& center : centers)
    {
      auto random = detail::random_normal_matrix<data_t>(center.rows(), this->number_eigenpairs, generator);
      center *= data_t(real_t(1) / std::sqrt(norm_squared));
      random.replace_submatrix({0, center.rows()}, {0, 1}, center);
      center = std::move(random);
    }

    std::vector<std::array<core_t, dimension + 1>> left(a.operator_blocks.size()), right(left.size());
    for (size_t row = 0; row < x.block_size; ++row)
    {
      for (size_t col = 0; col < x.block_size; ++col)
      {
        if (a({row, col}).get_number_elements() == 0)
        {
          continue;
        }
        const size_t pair = row + x.block_size * col;
        left[pair][0].resize({1, 1, 1});
        left[pair][0].fill_with(data_t(1));
        right[pair][dimension] = left[pair][0];
        for (size_t end = dimension; end > 1; --end)
        {
          const size_t i = end - 1;
          right[pair][i] = base_t::environment(right[pair][i + 1], x(row).cores[i], a({row, col}).cores[i], x(col).cores[i], false);
        }
      }
    }
    BOBA_CALI_SWITCH("block_eigen_setup", "block_eigen_sweeps");
    result_t<dimension> result;
    const size_t width = dimension == 1 ? 1 : this->sites_per_step;
    for (size_t sweep = 0; sweep < this->max_sweeps; ++sweep)
    {
      for (size_t i = 0; i + width <= dimension; ++i)
      {
        update(a, x, left, right, centers, i, width, true, result, generator);
      }
      certify(a, x, left, right, centers, result);
      result.sweeps = sweep + 1;
      if (this->verbose)
      {
        std::cout << "TensorTrainDMRGEigensolverBlock: sweep " << result.sweeps
                  << ", residual " << result.residuals.max_reduce() << std::endl;
      }
      if (result.converged || sweep + 1 == this->max_sweeps)
      {
        break;
      }
      for (size_t end = dimension - width + 1; end > 0; --end)
      {
        update(a, x, left, right, centers, end - 1, width, false, result, generator);
      }
    }
    BOBA_CALI_END("block_eigen_sweeps");
    return result;
  }

private:
  /** @brief Validate options, square block layout, component dimensions, and operator bond ranks. */
  template <size_t dimension, typename operator_t>
  void validate(const BlockOperator<operator_t>& a, const std::vector<Array<size_t, dimension>>& sizes) const
  {
    if (a.block_rows == 0 || a.block_rows != a.block_cols || sizes.size() != a.block_rows ||
        a.operator_blocks.size() != a.block_rows * a.block_cols || this->number_eigenpairs == 0 ||
        (this->sites_per_step != 1 && this->sites_per_step != 2) || this->max_sweeps == 0 ||
        this->max_allowed_ranks == 0 || !std::isfinite(this->convergence_tolerance) ||
        this->convergence_tolerance <= real_t(0) || !std::isfinite(this->truncation_tolerance) ||
        this->truncation_tolerance < real_t(0) || !std::isfinite(this->resid_damp) || this->resid_damp < real_t(1))
    {
      throw std::invalid_argument("Invalid block DMRG options or operator layout");
    }
    if constexpr (!hermitian)
    {
      if (local_max_subspace_size == 0 ||
          (eigenvalue_target != EigenvalueTarget::smallest_real_part &&
           eigenvalue_target != EigenvalueTarget::largest_magnitude))
      {
        throw std::invalid_argument("Invalid general block DMRG target or subspace size");
      }
    }
    size_t capacity = 0;
    for (const auto& modes : sizes)
    {
      size_t component_capacity = 1;
      for (size_t d = 0; d < dimension; ++d)
      {
        if (modes[d] == 0)
        {
          throw std::invalid_argument("Block DMRG component dimensions must be positive");
        }
        if (component_capacity < this->number_eigenpairs)
        {
          const size_t required = this->number_eigenpairs / component_capacity +
                                  size_t(this->number_eigenpairs % component_capacity != 0);
          component_capacity = modes[d] >= required ? this->number_eigenpairs : component_capacity * modes[d];
        }
      }
      capacity += std::min(component_capacity, this->number_eigenpairs - capacity);
    }
    if (capacity < this->number_eigenpairs)
    {
      throw std::invalid_argument("Too many block DMRG eigenpairs requested");
    }
    for (size_t row = 0; row < a.block_rows; ++row)
    {
      for (size_t col = 0; col < a.block_cols; ++col)
      {
        const auto& block = a({row, col});
        if (block.get_number_elements() == 0)
        {
          continue;
        }
        if (block.core_rows() != sizes[row] || block.core_cols() != sizes[col])
        {
          throw std::invalid_argument("Incompatible block DMRG operator dimensions");
        }
        for (size_t d = 0; d < dimension; ++d)
        {
          const auto& core = block.cores[d];
          if (core.sizes(0) == 0 || core.sizes(3) == 0 || (d == 0 && core.sizes(0) != 1) ||
              (d + 1 == dimension && core.sizes(3) != 1) ||
              (d + 1 < dimension && core.sizes(3) != block.cores[d + 1].sizes(0)))
          {
            throw std::invalid_argument("Invalid block DMRG operator ranks");
          }
        }
      }
    }
  }

  /** @brief Infer nonempty component dimensions and construct random starting TTs using caller randomness. */
  template <size_t dimension, typename operator_t, typename random_generator_t>
  result_t<dimension> solve_random(
    const BlockOperator<operator_t>& a, random_generator_t& generator) const
  {
    static_assert(dimension > 0);
    if (a.block_rows == 0 || a.block_rows != a.block_cols || a.operator_blocks.size() != a.block_rows * a.block_cols)
    {
      throw std::invalid_argument("Block DMRG requires a nonempty square block layout");
    }
    std::vector<Array<size_t, dimension>> sizes(a.block_rows, filled_array<dimension>(size_t(0)));
    for (size_t row = 0; row < a.block_rows; ++row)
    {
      for (size_t col = 0; col < a.block_cols; ++col)
      {
        const auto& block = a({row, col});
        if (block.get_number_elements() > 0)
        {
          sizes[row] = block.core_rows();
          sizes[col] = block.core_cols();
        }
      }
    }
    validate(a, sizes);
    BlockVector<TensorTrain<dimension, host_space, data_t>> initial(a.block_rows);
    const size_t rank = std::min(this->max_allowed_ranks, std::max(this->number_eigenpairs, size_t(2)));
    for (size_t k = 0; k < initial.block_size; ++k)
    {
      initial(k).resize(sizes[k]);
      for (size_t d = 0; d < dimension; ++d)
      {
        const size_t l = d == 0 ? 1 : rank, r = d + 1 == dimension ? 1 : rank;
        initial(k).cores[d] = reshape_from_matrix<3>(
          detail::random_normal_matrix<data_t>(l * sizes[k][d], r, generator), {l, sizes[k][d], r});
      }
    }
    return solve(a, initial, generator);
  }

  /** @brief Return row offsets for concatenating component center matrices with equal state counts. */
  static std::vector<size_t> offsets(const std::vector<matrix_t>& centers)
  {
    std::vector<size_t> result(centers.size() + 1, 0);
    for (size_t k = 0; k < centers.size(); ++k)
    {
      result[k + 1] = result[k] + centers[k].rows();
    }
    return result;
  }

  /** @brief Copy component centers into one vertically stacked coupled local coefficient matrix. */
  static matrix_t stack(const std::vector<matrix_t>& centers, const std::vector<size_t>& starts)
  {
    matrix_t result({starts.back(), centers.front().cols()});
    for (size_t k = 0; k < centers.size(); ++k)
    {
      result.replace_submatrix({starts[k], starts[k + 1]}, {0, result.cols()}, centers[k]);
    }
    return result;
  }

  /** @brief Replace component centers with their row slices of the coupled coefficient matrix. */
  static void unstack(const matrix_t& center, const std::vector<size_t>& starts, std::vector<matrix_t>& centers)
  {
    for (size_t k = 0; k < centers.size(); ++k)
    {
      centers[k] = center.get_submatrix({starts[k], starts[k + 1]}, {0, center.cols()});
    }
  }

  /** @brief Apply all nonempty projected blocks to variable-width center batches without densifying TT cores. */
  template <size_t dimension, typename operator_t>
  static matrix_t apply_local(const BlockOperator<operator_t>& a,
                              const std::vector<std::array<core_t, dimension + 1>>& left,
                              const std::vector<std::array<core_t, dimension + 1>>& right,
                              const std::vector<size_t>& starts,
                              size_t i,
                              size_t width,
                              const matrix_t& input)
  {
    BOBA_CALI_BEGIN("block_eigen_apply_local");
    matrix_t output({input.rows(), input.cols()});
    output.fill_with_zeros();
    for (size_t row = 0; row < a.block_rows; ++row)
    {
      matrix_t component({starts[row + 1] - starts[row], input.cols()});
      component.fill_with_zeros();
      for (size_t col = 0; col < a.block_cols; ++col)
      {
        const auto& block = a({row, col});
        if (block.get_number_elements() == 0)
        {
          continue;
        }
        const size_t pair = row + a.block_rows * col;
        const auto source = input.get_submatrix({starts[col], starts[col + 1]}, {0, input.cols()});
        const auto* next = width == 2 ? &block.cores[i + 1] : nullptr;
        component += base_t::apply_local(left[pair][i], block.cores[i], next, right[pair][i + width], source);
      }
      output.replace_submatrix({starts[row], starts[row + 1]}, {0, input.cols()}, component);
    }
    BOBA_CALI_END("block_eigen_apply_local");
    return output;
  }

  /** @brief Solve one coupled site window, split all component centers, and refresh directional environments. */
  template <size_t dimension, typename operator_t, typename random_generator_t>
  void update(const BlockOperator<operator_t>& a, BlockVector<TensorTrain<dimension, host_space, data_t>>& x, std::vector<std::array<core_t, dimension + 1>>& left, std::vector<std::array<core_t, dimension + 1>>& right, std::vector<matrix_t>& centers, size_t i, size_t width, bool forward, result_t<dimension>& result, random_generator_t& generator) const
  {
    BOBA_CALI_BEGIN("block_eigen_merge");
    const size_t last = i + width - 1, b = this->number_eigenpairs;
    for (size_t k = 0; k < x.block_size; ++k)
    {
      if (width == 2)
      {
        const size_t l = x(k).cores[i].sizes(0), r = x(k).cores[last].sizes(2);
        const size_t n = x(k).sizes(i), m = x(k).sizes(last);
        if (forward)
        {
          auto active = reshape_from_matrix<4>(centers[k], {l, n, x(k).cores[last].sizes(0), b});
          auto merged = tensor_contraction<1>({'l', 'n', 'q', 's'}, active, {'q', 'm', 'r'}, x(k).cores[last], {'l', 'n', 'm', 'r', 's'});
          centers[k] = reshape_to_matrix(merged, {l * n * m * r, b});
        }
        else
        {
          auto active = reshape_from_matrix<4>(centers[k], {x(k).cores[i].sizes(2), m, r, b});
          auto merged = tensor_contraction<1>({'l', 'n', 'q'}, x(k).cores[i], {'q', 'm', 'r', 's'}, active, {'l', 'n', 'm', 'r', 's'});
          centers[k] = reshape_to_matrix(merged, {l * n * m * r, b});
        }
      }
    }
    const auto starts = offsets(centers);
    auto center = stack(centers, starts);
    if (center.rows() < b)
    {
      throw std::invalid_argument("Block DMRG local space cannot hold the requested states");
    }
    result.max_local_size = std::max(result.max_local_size, center.rows());
    /** @brief Apply the projected operator to all input columns and count local applications. */
    auto apply = [&](const matrix_t& input)
    {
      ++result.local_operator_applications;
      return apply_local<dimension>(a, left, right, starts, i, width, input);
    };
    BOBA_CALI_SWITCH("block_eigen_merge", "block_eigen_local_solve");
    Vector<host_space, std::conditional_t<hermitian, real_t, data_t>> values;
    matrix_t form;
    if (center.rows() < this->max_direct_solve_size || center.rows() / b < 5)
    {
      BOBA_CALI_SWITCH("block_eigen_local_solve", "block_eigen_dense_assembly");
      matrix_t projected({center.rows(), center.rows()});
      for (size_t first = 0; first < center.rows(); first += 32)
      {
        const size_t count = std::min(size_t(32), center.rows() - first);
        matrix_t columns({center.rows(), count});
        columns.fill_with_zeros();
        auto columns_view = columns.view();
        loop<host_space, 1>(count, [=](index_t col)
        {
          columns_view({first + col, col}) = data_t(1);
        });
        projected.replace_submatrix({0, center.rows()}, {first, first + count}, apply(columns));
      }
      BOBA_CALI_SWITCH("block_eigen_dense_assembly", "block_eigen_dense_eigen");
      if constexpr (hermitian)
      {
        HermitianEigen<host_space, data_t> eig;
        eig(projected);
        center = eig.eigenvectors.get_submatrix({0, center.rows()}, {0, b});
        values = eig.eigenvalues.get_subvector({0, b});
      }
      else
      {
        GeneralSchur<data_t> eig;
        eig(projected, eigenvalue_target);
        center = eig.schur_vectors.get_submatrix({0, center.rows()}, {0, b});
        form = eig.schur_form.get_submatrix({0, b}, {0, b});
        values = eig.eigenvalues.get_subvector({0, b});
      }
      ++result.dense_local_solves;
      BOBA_CALI_SWITCH("block_eigen_dense_eigen", "block_eigen_local_solve");
    }
    else
    {
      BOBA_CALI_SWITCH("block_eigen_local_solve", "block_eigen_iterative");
      std::conditional_t<hermitian, LOBPCG<data_t>, KrylovSchur<data_t>> solver;
      solver.max_iterations = this->local_max_iterations;
      solver.tolerance_relative = this->convergence_tolerance / (std::sqrt(real_t(dimension)) * this->resid_damp);
      solver.tolerance_absolute = solver.tolerance_relative;
      if constexpr (!hermitian)
      {
        solver.target = eigenvalue_target;
        solver.max_subspace_size = local_max_subspace_size;
      }
      auto local = solver.solve(apply, center);
      result.local_iterations += local.iterations;
      result.unconverged_local_solves += size_t(!local.converged);
      if constexpr (hermitian)
      {
        center = std::move(local.eigenvectors);
      }
      else
      {
        center = std::move(local.schur_vectors);
        form = std::move(local.schur_form);
      }
      values = std::move(local.eigenvalues);
      ++result.iterative_local_solves;
      BOBA_CALI_SWITCH("block_eigen_iterative", "block_eigen_local_solve");
    }
    unstack(center, starts, centers);
    if (width == 1 && ((forward && last + 1 == dimension) || (!forward && i == 0)))
    {
      BOBA_CALI_END("block_eigen_local_solve");
      return;
    }
    BOBA_CALI_SWITCH("block_eigen_local_solve", "block_eigen_split");
    const real_t budget = this->truncation_tolerance * norm_frobenius(center) /
                          std::sqrt(real_t(dimension) * real_t(x.block_size));
    real_t residual_target = 0;
    /** @brief Multiply state columns by eigenvalues or the triangular Schur form for residual truncation. */
    auto scaled_center = [&](const matrix_t& input)
    {
      if constexpr (hermitian)
      {
        matrix_t scaled;
        apply_as_diagonal_right(values, input, scaled);
        return scaled;
      }
      else
      {
        return input * form;
      }
    };
    if (this->residual_truncation)
    {
      const real_t spectral_scale = hermitian ? norm_frobenius(values) : norm_frobenius(form);
      residual_target = this->resid_damp * std::max(norm_frobenius(apply(center) - scaled_center(center)),
                                                    this->convergence_tolerance / std::sqrt(real_t(dimension) * real_t(x.block_size)) *
                                                      std::max(real_t(1), spectral_scale));
    }
    // Every split sees the same solved center; pair environments are refreshed
    // only after all component cores have been committed.
    for (size_t k = 0; k < x.block_size; ++k)
    {
      const size_t l = x(k).cores[i].sizes(0), r = x(k).cores[last].sizes(2);
      const size_t n = x(k).sizes(i), m = width == 2 ? x(k).sizes(last) : 1;
      const size_t split_left = forward ? l * n : (width == 2 ? l * n : l);
      const size_t split_right = centers[k].rows() / split_left;
      auto unfolding = forward ? reshape(centers[k], {split_left, split_right * b}) : unfold(reshape_from_matrix<3>(centers[k], {split_left, split_right, b}), {2, 0}, {1});
      SVD<host_space, data_t> svd;
      svd.svd_type = SVD<host_space, data_t>::svd_types::economical;
      svd.tolerance_relative = 0;
      svd.tolerance_absolute = 0;
      svd(unfolding);
      size_t rank = svd.S.size();
      const auto singular = svd.S.const_view();
      real_t tail = 0;
      while (rank > 1 && tail + singular(rank - 1) * singular(rank - 1) <= budget * budget)
      {
        tail += singular(rank - 1) * singular(rank - 1);
        --rank;
      }
      if (this->residual_truncation)
      {
        rank = svd.S.size();
        for (size_t candidate = 1; candidate <= svd.S.size(); ++candidate)
        {
          auto truncated = svd;
          truncated.truncate(candidate);
          auto trial = center;
          trial.replace_submatrix({starts[k], starts[k + 1]}, {0, b}, this->restore_solution(truncated.reform_matrix(), split_left, split_right, forward));
          if (norm_frobenius(apply(trial) - scaled_center(trial)) <= residual_target)
          {
            rank = candidate;
            break;
          }
        }
      }
      rank = std::min(rank, this->max_allowed_ranks);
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
      const size_t extra = std::min({this->kickrank, this->max_allowed_ranks - rank, basis.rows() - rank});
      if (extra > 0)
      {
        auto enrichment = detail::orthogonal_complement(basis,
                                                        detail::random_normal_matrix<data_t>(basis.rows(), extra, generator));
        basis = concatenate_columns(basis, enrichment);
        matrix_t padding(forward ? Array<size_t, 2>{enrichment.cols(), factor.cols()} : Array<size_t, 2>{factor.rows(), enrichment.cols()});
        padding.fill_with_zeros();
        factor = forward ? concatenate_rows(factor, padding) : concatenate_columns(factor, padding);
        rank = basis.cols();
      }
      if (forward)
      {
        x(k).cores[i] = reshape_from_matrix<3>(basis, {l, n, rank});
        if (width == 2)
        {
          centers[k] = reshape(factor, {rank * m * r, b});
        }
        else
        {
          auto tensor = reshape_from_matrix<3>(factor, {rank, r, b});
          auto shifted = tensor_contraction<1>({'p', 'r', 's'}, tensor, {'r', 'm', 'q'}, x(k).cores[i + 1], {'p', 'm', 'q', 's'});
          centers[k] = reshape_to_matrix(shifted, {rank * x(k).sizes(i + 1) * x(k).cores[i + 1].sizes(2), b});
        }
        x(k).cores[i + 1].resize({rank, x(k).sizes(i + 1), x(k).cores[i + 1].sizes(2)});
      }
      else
      {
        x(k).cores[last] = reshape_from_matrix<3>(basis.conjugate_transpose(), {rank, width == 2 ? m : n, r});
        if (width == 2)
        {
          centers[k] = this->restore_solution(factor, l * n, rank, false);
        }
        else
        {
          auto tensor = reshape_from_matrix<3>(factor, {b, l, rank});
          auto shifted = tensor_contraction<1>({'p', 'm', 'l'}, x(k).cores[i - 1], {'s', 'l', 'r'}, tensor, {'p', 'm', 'r', 's'});
          centers[k] = reshape_to_matrix(shifted, {x(k).cores[i - 1].sizes(0) * x(k).sizes(i - 1) * rank, b});
        }
        x(k).cores[last - 1].resize({x(k).cores[last - 1].sizes(0), x(k).sizes(last - 1), rank});
      }
    }
    BOBA_CALI_SWITCH("block_eigen_split", "block_eigen_environments");
    for (size_t row = 0; row < x.block_size; ++row)
    {
      for (size_t col = 0; col < x.block_size; ++col)
      {
        if (a({row, col}).get_number_elements() > 0)
        {
          const size_t pair = row + x.block_size * col;
          if (forward)
          {
            left[pair][i + 1] = base_t::environment(left[pair][i], x(row).cores[i], a({row, col}).cores[i], x(col).cores[i], true);
          }
          else
          {
            right[pair][last] = base_t::environment(right[pair][last + 1], x(row).cores[last], a({row, col}).cores[last], x(col).cores[last], false);
          }
        }
      }
    }
    BOBA_CALI_END("block_eigen_environments");
  }

  /** @brief Construct ordinary TT states from the last-site coefficient columns, copying the shared frame. */
  template <size_t dimension>
  static std::vector<BlockVector<TensorTrain<dimension, host_space, data_t>>> make_vectors(
    const BlockVector<TensorTrain<dimension, host_space, data_t>>& frame,
    const std::vector<matrix_t>& centers)
  {
    std::vector<BlockVector<TensorTrain<dimension, host_space, data_t>>> vectors;
    for (size_t state = 0; state < centers.front().cols(); ++state)
    {
      auto vector = frame;
      for (size_t k = 0; k < frame.block_size; ++k)
      {
        vector(k).cores[dimension - 1] = reshape_from_matrix<3>(centers[k].extract_columns(state),
          {frame(k).cores[dimension - 1].sizes(0), frame(k).sizes(dimension - 1), 1});
      }
      vectors.push_back(std::move(vector));
    }
    return vectors;
  }

  /** @brief Rotate the final center into eigenvectors or Schur vectors, then certify full TT residuals. */
  template <size_t dimension, typename operator_t>
  void certify(const BlockOperator<operator_t>& a, const BlockVector<TensorTrain<dimension, host_space, data_t>>& x, const std::vector<std::array<core_t, dimension + 1>>& left, const std::vector<std::array<core_t, dimension + 1>>& right, std::vector<matrix_t>& centers, result_t<dimension>& result) const
  {
    BOBA_CALI_BEGIN("block_eigen_certify_ritz");
    const auto starts = offsets(centers);
    auto basis = detail::orthogonal_basis(stack(centers, starts));
    if (basis.cols() != this->number_eigenpairs)
    {
      throw std::runtime_error("Block DMRG truncation lost independent states; increase the rank cap or tighten truncation");
    }
    const auto image = apply_local<dimension>(a, left, right, starts, dimension - 1, 1, basis);
    if constexpr (hermitian)
    {
      HermitianEigen<host_space, data_t> eig;
      eig(basis.conjugate_transpose() * image);
      unstack(basis * eig.eigenvectors, starts, centers);
      result.eigenvalues = std::move(eig.eigenvalues);
      result.eigenvectors = make_vectors(x, centers);
    }
    else
    {
      GeneralSchur<data_t> eig;
      eig(basis.conjugate_transpose() * image, eigenvalue_target);
      unstack(basis * eig.schur_vectors, starts, centers);
      result.schur_form = eig.schur_form;
      result.eigenvalues = eig.eigenvalues;
      result.schur_vectors = make_vectors(x, centers);
      auto eigen_centers = centers;
      unstack(basis * eig.eigenvectors(), starts, eigen_centers);
      result.eigenvectors = make_vectors(x, eigen_centers);
    }
    result.residuals.resize({this->number_eigenpairs});
    auto residuals = result.residuals.view();
    const auto values = result.eigenvalues.const_view();
    result.converged = true;
    BOBA_CALI_SWITCH("block_eigen_certify_ritz", "block_eigen_certify_residuals");
    for (size_t state = 0; state < this->number_eigenpairs; ++state)
    {
      const auto& vector = result.eigenvectors[state];
      real_t residual_squared = 0;
      for (size_t row = 0; row < x.block_size; ++row)
      {
        auto residual = vector(row) * data_t(-values(state));
        for (size_t col = 0; col < x.block_size; ++col)
        {
          if (a({row, col}).get_number_elements() > 0)
          {
            residual += a({row, col}) * vector(col);
          }
        }
        const real_t norm = norm_frobenius(residual);
        residual_squared += norm * norm;
      }
      const real_t error = std::sqrt(residual_squared) / std::max(real_t(1), std::abs(values(state)));
      residuals(state) = error;
      result.converged = result.converged && std::isfinite(error) && error <= this->convergence_tolerance;
    }
    if constexpr (!hermitian)
    {
      certify_subspace(a, result);
      result.converged = result.converged && result.subspace_converged;
    }
    BOBA_CALI_END("block_eigen_certify_residuals");
  }

  /** @brief Certify A*X-X*T with native full TT matvecs and robust TT norms over all components and states. */
  template <size_t dimension, typename operator_t>
  void certify_subspace(const BlockOperator<operator_t>& a,
                        TensorTrainGeneralEigenResultBlock<dimension, data_t>& result) const
  {
    const auto form = result.schur_form.const_view();
    real_t error_squared = 0;
    for (size_t state = 0; state < this->number_eigenpairs; ++state)
    {
      for (size_t row = 0; row < a.block_rows; ++row)
      {
        auto residual = result.schur_vectors[state](row) * data_t(-form({state, state}));
        for (size_t source = 0; source < this->number_eigenpairs; ++source)
        {
          if (source != state)
          {
            residual -= result.schur_vectors[source](row) * form({source, state});
          }
        }
        for (size_t col = 0; col < a.block_cols; ++col)
        {
          if (a({row, col}).get_number_elements() > 0)
          {
            residual += a({row, col}) * result.schur_vectors[state](col);
          }
        }
        const real_t norm = norm_frobenius(residual);
        error_squared += norm * norm;
      }
    }
    result.subspace_residual = std::sqrt(error_squared) / std::max(real_t(1), norm_frobenius(result.schur_form));
    result.subspace_converged = std::isfinite(result.subspace_residual) &&
                               result.subspace_residual <= this->convergence_tolerance;
  }
};
} // namespace boba
#endif
