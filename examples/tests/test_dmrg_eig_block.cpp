// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "common.hpp"

/** @brief Hermitian coupled blocks with different tensor grids and rank-two couplings. */
template <size_t dimension, typename data_t>
auto make_block_operator(bool diagonal_only = false, bool repeated = false)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  using operator_t = boba::TensorTrainMatrix<dimension, boba::host_space, data_t>;
  boba::BlockOperator<operator_t> a(2, 2);
  std::array<boba::Array<size_t, dimension>, 2> sizes;
  for (size_t k = 0; k < 2; ++k)
  {
    for (size_t d = 0; d < dimension; ++d)
    {
      sizes[k][d] = 2 + (repeated ? 0 : k) + d % 2;
    }
    a({k, k}).resize(sizes[k], sizes[k]);
    a({k, k}).fill_with_zeros();
    for (size_t term = 0; term <= dimension; ++term)
    {
      boba::Array<matrix_t, dimension> factors;
      for (size_t d = 0; d < dimension; ++d)
      {
        const size_t n = sizes[k][d];
        factors[d].resize({n, n});
        factors[d].set_to_identity_matrix();
        if (d == term)
        {
          factors[d] *= data_t(2.0 + 0.3 * static_cast<double>(d));
          auto view = factors[d].view();
          data_t phase = data_t(1);
          if constexpr (!std::is_same_v<data_t, double>)
          {
            phase = std::polar(1.0, 0.23 * static_cast<double>(d + 1));
          }
          boba::loop<boba::host_space, 1>(n - 1, [=](boba::index_t j)
          {
            view({j + 1, j}) = -phase;
            view({j, j + 1}) = -boba::conj(phase);
          });
        }
        if (term == dimension && d == 0)
        {
          factors[d] *= data_t(-8.0 + (repeated ? 0.0 : 0.4 * static_cast<double>(k)));
        }
      }
      a({k, k}) += boba::make_ttm_from_matrices(factors);
    }
  }
  if (!diagonal_only)
  {
    a({0, 1}).resize(sizes[0], sizes[1]);
    a({0, 1}).fill_with_zeros();
    for (size_t term = 0; term < 2; ++term)
    {
      boba::Array<matrix_t, dimension> factors;
      for (size_t d = 0; d < dimension; ++d)
      {
        const size_t rows = sizes[0][d], cols = sizes[1][d];
        factors[d].resize({rows, cols});
        auto view = factors[d].view();
        data_t phase = data_t(1);
        if constexpr (!std::is_same_v<data_t, double>)
        {
          phase = std::polar(1.0, 0.31 * static_cast<double>(d + 1));
        }
        boba::loop<boba::host_space, 1>(view.size(), [=](boba::index_t index)
        {
          const auto [row, col] = view.multiindex(index);
          const double value = std::cos(0.4 * static_cast<double>((row + 1) * (term + 1))) *
                               std::sin(0.3 * static_cast<double>((col + 1) * (term + d + 1))) /
                               std::sqrt(static_cast<double>(rows * cols));
          view(index) = phase * data_t(value * (d == 0 ? 1.1 / static_cast<double>(term + 1) : 1.0));
        });
      }
      a({0, 1}) += boba::make_ttm_from_matrices(factors);
    }
    a({1, 0}) = a({0, 1}).transpose();
    for (auto& core : a({1, 0}).cores)
    {
      core = boba::get_conj(core);
    }
  }
  return a;
}

template <size_t dimension, typename data_t, typename operation_t>
auto with_format(const boba::BlockOperator<boba::TensorTrainMatrix<dimension, boba::host_space, data_t>>& a,
                 const std::string& format,
                 operation_t operation)
{
  if (format == "dense")
  {
    return operation(a);
  }
  if (format == "coo")
  {
    using sparse_t = decltype(boba::from_dense(a({0, 0})));
    boba::BlockOperator<sparse_t> sparse(a.block_rows, a.block_cols);
    for (size_t k = 0; k < a.operator_blocks.size(); ++k)
    {
      if (a.operator_blocks[k].get_number_elements() > 0)
      {
        sparse.operator_blocks[k] = boba::from_dense(a.operator_blocks[k]);
      }
    }
    return operation(sparse);
  }
  if (format == "bcoo")
  {
    using sparse_t = decltype(boba::from_dense_bcoo(a({0, 0})));
    boba::BlockOperator<sparse_t> sparse(a.block_rows, a.block_cols);
    for (size_t k = 0; k < a.operator_blocks.size(); ++k)
    {
      if (a.operator_blocks[k].get_number_elements() > 0)
      {
        sparse.operator_blocks[k] = boba::from_dense_bcoo(a.operator_blocks[k]);
      }
    }
    return operation(sparse);
  }
  throw std::invalid_argument("Use dense, coo, or bcoo operator format");
}

/** @brief Check full block residuals and global orthogonality independently of TT contractions. */
template <size_t dimension, typename data_t>
auto check_block_result(bool& check, const boba::TensorTrainEigenResultBlock<dimension, data_t>& result, const boba::Matrix<boba::host_space, data_t>& dense, const std::vector<size_t>& starts, double tolerance, size_t rank_cap)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  const size_t states = result.eigenvalues.size();
  pass_or_fail_bool(check, result.eigenvectors.size() == states && result.residuals.size() == states);
  matrix_t vectors({dense.rows(), states});
  const auto values = result.eigenvalues.const_view();
  const auto reported = result.residuals.const_view();
  bool independently_converged = true;
  for (size_t state = 0; state < states; ++state)
  {
    pass_or_fail_bool(check, result.eigenvectors[state].block_size + 1 == starts.size());
    for (size_t k = 0; k + 1 < starts.size(); ++k)
    {
      const auto& vector = result.eigenvectors[state](k);
      const auto tensor = vector.decompress();
      pass_or_fail_bool(check, tensor.size() == starts[k + 1] - starts[k]);
      const auto column = boba::reshape_to_matrix(tensor, {tensor.size(), 1});
      vectors.replace_submatrix({starts[k], starts[k + 1]}, {state, state + 1}, column);
      pass_or_fail_bool(check, vector.ranks(0) == 1 && vector.ranks(dimension) == 1);
      for (size_t d = 0; d <= dimension; ++d)
      {
        pass_or_fail_bool(check, vector.ranks(d) <= rank_cap);
      }
    }
    const auto column = vectors.extract_columns(state);
    const double residual = boba::norm_frobenius(dense * column - data_t(values(state)) * column) /
                            std::max(1.0, std::abs(values(state)));
    pass_or_fail(check, residual - reported(state), 1.0e-10);
    independently_converged = independently_converged && std::isfinite(residual) && residual <= tolerance;
    if (state > 0)
    {
      pass_or_fail_bool(check, values(state) >= values(state - 1));
    }
  }
  matrix_t identity({states, states});
  identity.set_to_identity_matrix();
  pass_or_fail(check, boba::norm_frobenius(vectors.conjugate_transpose() * vectors - identity), 1.0e-10);
  pass_or_fail_bool(check, result.converged == independently_converged);
  return vectors;
}

/** @brief Compare native block states against the ordinary direct-sum dense matrix. */
template <size_t dimension, typename data_t>
void run(bool& check, size_t sites, bool iterative, const std::string& format, bool diagonal_only = false, bool repeated = false, bool capped = false, size_t requested_states = 3, bool residual_truncation = false, bool require_backward = false, const std::string& limit = "")
{
  const auto a = make_block_operator<dimension, data_t>(diagonal_only, repeated);
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  const auto diagonal0 = a({0, 0}).decompress();
  const auto diagonal1 = a({1, 1}).decompress();
  const size_t first = diagonal0.rows(), total = first + diagonal1.rows(), states = repeated ? 4 : requested_states;
  matrix_t dense({total, total});
  dense.fill_with_zeros();
  dense.replace_submatrix({0, first}, {0, first}, diagonal0);
  dense.replace_submatrix({first, total}, {first, total}, diagonal1);
  if (!diagonal_only)
  {
    dense.replace_submatrix({0, first}, {first, total}, a({0, 1}).decompress());
    dense.replace_submatrix({first, total}, {0, first}, a({1, 0}).decompress());
  }
  boba::HermitianEigen<boba::host_space, data_t> reference;
  reference(dense);
  boba::TensorTrainDMRGEigensolverBlock<data_t> solver;
  solver.number_eigenpairs = states;
  solver.sites_per_step = sites;
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.max_sweeps = capped || limit == "sweep" ? 1 : (limit == "local" ? 2 : 30);
  solver.max_allowed_ranks = capped ? 1 : 32;
  solver.kickrank = sites == 1 ? 2 : 0;
  solver.local_max_iterations = limit == "local" ? 0 : 300;
  solver.truncation_tolerance = 1.0e-12;
  solver.residual_truncation = residual_truncation;
  std::mt19937 generator(7913);
  const auto result = with_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });
  std::cout << "sweeps " << result.sweeps << ", dense local solves " << result.dense_local_solves
            << ", iterative local solves " << result.iterative_local_solves << '\n';
  pass_or_fail_bool(check, result.eigenvectors.size() == states);
  const auto vectors = check_block_result(check, result, dense, {0, first, total}, solver.convergence_tolerance, solver.max_allowed_ranks);
  const auto values = result.eigenvalues.const_view();
  for (const auto& vector : result.eigenvectors)
  {
    for (size_t k = 0; k < 2; ++k)
    {
      pass_or_fail_bool(check, vector(k).sizes() == a({k, k}).core_rows());
    }
  }
  if (require_backward)
  {
    pass_or_fail_bool(check, result.sweeps > 1);
  }
  if (capped || !limit.empty())
  {
    pass_or_fail_bool(check, !result.converged && result.residuals.max_reduce() > solver.convergence_tolerance);
    pass_or_fail_bool(check, result.sweeps == solver.max_sweeps);
    if (limit == "local")
    {
      pass_or_fail_bool(check, result.iterative_local_solves > 0 && result.unconverged_local_solves > 0 && result.local_iterations == 0);
    }
  }
  else
  {
    pass_or_fail_bool(check, result.converged);
    pass_or_fail(check, boba::norm_frobenius(result.eigenvalues - reference.eigenvalues.get_subvector({0, states})), 1.0e-7);
    pass_or_fail(check, result.residuals.max_reduce(), 1.0e-8);
    const auto exact = reference.eigenvectors.get_submatrix({0, total}, {0, states});
    pass_or_fail(check, boba::norm_frobenius(vectors * vectors.conjugate_transpose() - exact * exact.conjugate_transpose()), 1.0e-6);
    if (iterative && dimension > 1)
    {
      pass_or_fail_bool(check, result.iterative_local_solves > 0 && result.local_iterations > 0);
    }
    solver.number_eigenpairs = 1;
    const auto restarted = with_format(a, format, [&](const auto& op)
    {
      return solver.solve(op, result.eigenvectors[0], generator);
    });
    pass_or_fail_bool(check, restarted.converged && restarted.sweeps == 1);
    pass_or_fail(check, restarted.eigenvalues.const_view()(0) - values(0), 1.0e-9);
  }
}

/**
 * @brief Three coupled components with an exact entangled ground state of ranks (1,n,n^2,n,1).
 * H=2I-P_(0,2)-P_(1,3) on each component, plus a three-by-three component matrix B.
 * The ground state is c_k*delta(i0,i2)*delta(i1,i3)/n, where B*c=mu*c.
 * Missing (0,2)/(2,0) blocks test sparse block layouts, independently of sparse TT cores.
 */
void known_rank_case(bool& check, size_t n, size_t sites, bool iterative, const std::string& format, bool capped, bool residual_truncation, size_t seed)
{
  if (n < 2 || n > 4)
  {
    throw std::invalid_argument("Known-rank fixture requires 2 <= points <= 4");
  }
  using matrix_t = boba::Matrix<boba::host_space, double>;
  using operator_t = boba::TensorTrainMatrix<4, boba::host_space, double>;
  const auto sizes = boba::filled_array<4>(n);
  matrix_t identity({n, n});
  identity.set_to_identity_matrix();
  boba::Array<matrix_t, 4> factors;
  for (size_t d = 0; d < 4; ++d)
  {
    factors[d] = identity;
  }
  const auto tt_identity = boba::make_ttm_from_matrices(factors);
  auto h = 2.0 * tt_identity;
  for (size_t pair = 0; pair < 2; ++pair)
  {
    operator_t projector(sizes, sizes);
    for (size_t d = 0; d < 4; ++d)
    {
      const size_t l = d > pair && d <= pair + 2 ? n * n : 1;
      const size_t r = d >= pair && d < pair + 2 ? n * n : 1;
      projector.cores[d].resize({l, n, n, r});
      auto view = projector.cores[d].view();
      boba::loop<boba::host_space, 1>(view.size(), [=](boba::index_t index)
      {
        const auto [left, row, col, right] = view.multiindex(index);
        double value = 0;
        if (d == pair || d == pair + 2)
        {
          const size_t bond = d == pair ? right : left;
          if (row == bond % n && col == bond / n)
          {
            value = d == pair ? 1.0 / static_cast<double>(n) : 1.0;
          }
        }
        else if (row == col && left == right)
        {
          value = 1.0;
        }
        view(index) = value;
      });
    }
    h -= projector;
  }
  matrix_t b({3, 3});
  b.fill_with_zeros();
  auto b_view = b.view();
  b_view({1, 1}) = 0.4;
  b_view({2, 2}) = 0.8;
  b_view({0, 1}) = b_view({1, 0}) = -0.25;
  b_view({1, 2}) = b_view({2, 1}) = -0.3;
  boba::HermitianEigen<boba::host_space, double> component_reference;
  component_reference(b);
  const auto component_vectors = component_reference.eigenvectors.const_view();
  const double exact_value = component_reference.eigenvalues.const_view()(0);
  boba::BlockOperator<operator_t> a(3, 3);
  for (size_t row = 0; row < 3; ++row)
  {
    for (size_t col = 0; col < 3; ++col)
    {
      if (row == col)
      {
        a({row, col}) = h + b_view({row, col}) * tt_identity;
      }
      else if (std::abs(b_view({row, col})) > 0.0)
      {
        a({row, col}) = b_view({row, col}) * tt_identity;
      }
    }
  }
  boba::TensorTrainDMRGEigensolverBlock<double> solver;
  solver.sites_per_step = sites;
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.max_allowed_ranks = capped ? n * n - 1 : n * n;
  solver.max_sweeps = capped ? 3 : 40;
  solver.kickrank = 2;
  solver.local_max_iterations = 300;
  solver.convergence_tolerance = 1.0e-9;
  // The loose energy budget would discard exact ground-state directions; the
  // residual policy must retain them to satisfy the eigenproblem instead.
  solver.truncation_tolerance = residual_truncation ? 1.0 : 1.0e-12;
  solver.residual_truncation = residual_truncation;
  std::mt19937 generator(seed);
  const auto result = with_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });
  std::cout << "known rank " << n * n << ", sweeps " << result.sweeps << '\n';
  pass_or_fail_bool(check, result.eigenvectors.size() == 1 && result.eigenvectors[0].block_size == 3);
  const double value = result.eigenvalues.const_view()(0);
  std::array<boba::Tensor<4, boba::host_space, double>, 3> tensors;
  for (size_t k = 0; k < 3; ++k)
  {
    tensors[k] = result.eigenvectors[0](k).decompress();
    for (size_t cut = 0; cut <= 4; ++cut)
    {
      pass_or_fail_bool(check, result.eigenvectors[0](k).ranks(cut) <= solver.max_allowed_ranks);
    }
  }
  double norm_squared = 0, residual_squared = 0, overlap = 0;
  for (size_t k = 0; k < 3; ++k)
  {
    const auto input = tensors[k].const_view();
    const auto x0 = tensors[0].const_view(), x1 = tensors[1].const_view(), x2 = tensors[2].const_view();
    auto image = tensors[k];
    auto output = image.view();
    boba::loop<boba::host_space, 1>(output.size(), [=](boba::index_t index)
    {
      const auto [i0, i1, i2, i3] = output.multiindex(index);
      double applied = 2.0 * input(index) + b_view({k, 0}) * x0(index) +
                       b_view({k, 1}) * x1(index) + b_view({k, 2}) * x2(index);
      for (size_t j = 0; j < n; ++j)
      {
        if (i0 == i2)
        {
          applied -= input({j, i1, j, i3}) / static_cast<double>(n);
        }
        if (i1 == i3)
        {
          applied -= input({i0, j, i2, j}) / static_cast<double>(n);
        }
      }
      output(index) = applied;
    });
    const double residual = boba::norm_frobenius(image - value * tensors[k]);
    residual_squared += residual * residual;
    const double norm = boba::norm_frobenius(tensors[k]);
    norm_squared += norm * norm;
    for (size_t i = 0; i < n; ++i)
    {
      for (size_t j = 0; j < n; ++j)
      {
        overlap += component_vectors({k, 0}) * input({i, j, i, j}) / static_cast<double>(n);
      }
    }
    if (!capped)
    {
      pass_or_fail(check, norm * norm - component_vectors({k, 0}) * component_vectors({k, 0}), 1.0e-9);
      boba::SVD<boba::host_space, double> svd;
      svd.svd_type = boba::SVD<boba::host_space, double>::svd_types::economical;
      svd.tolerance_relative = 0;
      svd.tolerance_absolute = 0;
      auto unfolding = boba::reshape_to_matrix(tensors[k], {n * n, n * n});
      svd(unfolding);
      auto expected = svd.S;
      expected.fill_with(std::abs(component_vectors({k, 0})) / static_cast<double>(n));
      pass_or_fail(check, boba::norm_frobenius(svd.S - expected), 1.0e-9);
      pass_or_fail_bool(check, result.eigenvectors[0](k).ranks(2) == n * n);
    }
  }
  pass_or_fail(check, norm_squared - 1.0, 1.0e-10);
  const double residual = std::sqrt(residual_squared) / std::max(1.0, std::abs(value));
  pass_or_fail(check, residual - result.residuals.const_view()(0), 1.0e-10);
  pass_or_fail_bool(check, result.converged == (residual <= solver.convergence_tolerance));
  if (capped)
  {
    // Every component loses at least 1/n^2 ground-state fidelity at the middle cut.
    pass_or_fail_bool(check, value >= exact_value + 1.0 / static_cast<double>(n * n) - 1.0e-8);
    pass_or_fail_bool(check, !result.converged && result.sweeps == solver.max_sweeps);
  }
  else
  {
    pass_or_fail_bool(check, result.converged);
    pass_or_fail(check, value - exact_value, 1.0e-9);
    pass_or_fail(check, std::abs(overlap) - 1.0, 1.0e-9);
    if (n >= 3)
    {
      // The first forward pass can carry at most 2*n+kickrank < n^2 at this cut.
      pass_or_fail_bool(check, result.sweeps > 1);
    }
    if (iterative)
    {
      pass_or_fail_bool(check, result.iterative_local_solves > 0 && result.local_iterations > 0);
    }
  }
}

/** @brief Exact economical SVD construction for real or complex rectangular TT matrix blocks. */
template <typename data_t>
auto exact_matrix_block(const boba::Matrix<boba::host_space, data_t>& matrix,
                        const boba::Array<size_t, 3>& rows,
                        const boba::Array<size_t, 3>& cols)
{
  auto tensor = boba::reshape_from_matrix<6>(matrix, {rows[0], rows[1], rows[2], cols[0], cols[1], cols[2]});
  boba::permute(tensor, {0, 3, 1, 4, 2, 5});
  const boba::Array<size_t, 3> modes{rows[0] * cols[0], rows[1] * cols[1], rows[2] * cols[2]};
  boba::TensorTrain<3, boba::host_space, data_t> train(modes);
  auto remainder = boba::reshape_to_matrix(tensor, {modes[0], modes[1] * modes[2]});
  size_t rank = 1;
  for (size_t d = 0; d < 2; ++d)
  {
    remainder.reshape({rank * modes[d], remainder.size() / (rank * modes[d])});
    boba::SVD<boba::host_space, data_t> svd;
    svd.svd_type = boba::SVD<boba::host_space, data_t>::svd_types::economical;
    svd.tolerance_relative = 0;
    svd.tolerance_absolute = 0;
    svd(remainder);
    train.cores[d] = boba::reshape_from_matrix<3>(svd.U, {rank, modes[d], svd.S.size()});
    remainder = svd.V.conjugate_transpose();
    boba::apply_as_diagonal_left_in_place(svd.S, remainder);
    rank = svd.S.size();
  }
  train.cores[2] = boba::reshape_from_matrix<3>(remainder, {rank, modes[2], 1});
  boba::TensorTrainMatrix<3, boba::host_space, data_t> result(rows, cols);
  result.reshape_from_tt(train);
  return result;
}

/** @brief Three unequal components with random eigenvectors and a prescribed low-energy cluster. */
template <typename data_t>
void spectrum_case(bool& check, size_t sites, bool iterative, const std::string& format, bool repeated, bool residual_truncation, size_t seed)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  using operator_t = boba::TensorTrainMatrix<3, boba::host_space, data_t>;
  const std::array<boba::Array<size_t, 3>, 3> sizes{{{2, 2, 2}, {2, 3, 2}, {3, 2, 3}}};
  const std::vector<size_t> starts{0, 8, 20, 38};
  std::mt19937 generator(seed);
  auto random = boba::detail::random_normal_matrix<data_t>(38, 38, generator);
  boba::QR<boba::host_space, data_t> qr;
  qr(random);
  boba::Vector<boba::host_space, double> spectrum({38});
  auto values = spectrum.view();
  boba::loop<boba::host_space, 1>(38, [=](boba::index_t j)
  {
    values(j) = j < 3 ? (repeated ? -0.25 : (static_cast<double>(j) - 1.0) * 1.0e-5) : 0.5 + static_cast<double>(j - 3);
  });
  matrix_t scaled;
  boba::apply_as_diagonal_right(spectrum, qr.Q, scaled);
  const auto dense = scaled * qr.Q.conjugate_transpose();
  boba::BlockOperator<operator_t> a(3, 3);
  for (size_t row = 0; row < 3; ++row)
  {
    for (size_t col = 0; col < 3; ++col)
    {
      a({row, col}).resize(sizes[row], sizes[col]);
      a({row, col}).svd_tolerance_relative = 1.0e-14;
      a({row, col}).svd_tolerance_absolute = 1.0e-14;
      const auto block = dense.get_submatrix({starts[row], starts[row + 1]}, {starts[col], starts[col + 1]});
      a({row, col}) = exact_matrix_block(block, sizes[row], sizes[col]);
      pass_or_fail(check, boba::norm_frobenius(a({row, col}).decompress() - block), 1.0e-10);
    }
  }
  boba::TensorTrainDMRGEigensolverBlock<data_t> solver;
  solver.number_eigenpairs = 3;
  solver.sites_per_step = sites;
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.local_max_iterations = 300;
  solver.convergence_tolerance = 1.0e-9;
  solver.truncation_tolerance = 1.0e-13;
  solver.residual_truncation = residual_truncation;
  const auto result = with_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });
  const auto vectors = check_block_result(check, result, dense, starts, solver.convergence_tolerance, solver.max_allowed_ranks);
  pass_or_fail_bool(check, result.converged);
  pass_or_fail(check, boba::norm_frobenius(result.eigenvalues - spectrum.get_subvector({0, 3})), 1.0e-9);
  const auto exact = qr.Q.get_submatrix({0, 38}, {0, 3});
  pass_or_fail(check, boba::norm_frobenius(vectors * vectors.conjugate_transpose() - exact * exact.conjugate_transpose()), 1.0e-8);
  if (iterative)
  {
    pass_or_fail_bool(check, result.iterative_local_solves > 0 && result.local_iterations > 0);
  }
}

/** @brief Reject malformed starts and detect state loss caused by the hard rank cap. */
void initial_cases(bool& check, const std::string& format)
{
  const auto a = make_block_operator<3, double>();
  using tt_t = boba::TensorTrain<3, boba::host_space, double>;
  boba::BlockVector<tt_t> initial(2);
  for (size_t k = 0; k < 2; ++k)
  {
    initial(k).resize(a({k, k}).core_rows());
    initial(k).fill_with(k == 0 ? 1.0 : 0.0);
  }
  using matrix_t = boba::Matrix<boba::host_space, double>;
  const auto diagonal0 = a({0, 0}).decompress(), diagonal1 = a({1, 1}).decompress();
  const size_t first = diagonal0.rows(), total = first + diagonal1.rows();
  const std::vector<size_t> starts{0, first, total};
  matrix_t dense({total, total});
  dense.replace_submatrix({0, first}, {0, first}, diagonal0);
  dense.replace_submatrix({first, total}, {first, total}, diagonal1);
  dense.replace_submatrix({0, first}, {first, total}, a({0, 1}).decompress());
  dense.replace_submatrix({first, total}, {0, first}, a({1, 0}).decompress());
  boba::HermitianEigen<boba::host_space, double> reference;
  reference(dense);
  boba::TensorTrainDMRGEigensolverBlock<double> solver;
  solver.max_direct_solve_size = 10000;
  std::mt19937 generator(6187);
  with_format(a, format, [&](const auto& op)
  {
    const auto rejects = [&](const auto& start)
    {
      try
      {
        solver.solve(op, start, generator);
      }
      catch (const std::invalid_argument&)
      {
        return true;
      }
      return false;
    };
    const auto before0 = initial(0).decompress(), before1 = initial(1).decompress();
    const auto result = solver.solve(op, initial, generator);
    pass_or_fail_bool(check, result.converged);
    check_block_result(check, result, dense, starts, solver.convergence_tolerance, solver.max_allowed_ranks);
    pass_or_fail(check, result.eigenvalues.const_view()(0) - reference.eigenvalues.const_view()(0), 1.0e-8);
    pass_or_fail(check, boba::norm_frobenius(initial(0).decompress() - before0), 1.0e-14);
    pass_or_fail(check, boba::norm_frobenius(initial(1).decompress() - before1), 1.0e-14);
    auto zero_operator = op;
    zero_operator.operator_blocks.assign(op.operator_blocks.size(), {});
    const auto zero = solver.solve(zero_operator, initial, generator);
    pass_or_fail_bool(check, zero.converged);
    pass_or_fail(check, zero.eigenvalues.const_view()(0), 1.0e-12);
    auto zero_matrix = dense;
    zero_matrix.fill_with_zeros();
    check_block_result(check, zero, zero_matrix, starts, solver.convergence_tolerance, solver.max_allowed_ranks);
    auto malformed = op;
    const auto rejects_operator = [&](const auto& candidate)
    {
      try
      {
        solver.solve(candidate, generator);
      }
      catch (const std::invalid_argument&)
      {
        return true;
      }
      return false;
    };
    malformed.block_cols = 1;
    pass_or_fail_bool(check, rejects_operator(malformed));
    malformed = op;
    malformed.operator_blocks.pop_back();
    pass_or_fail_bool(check, rejects_operator(malformed));
    malformed = op;
    malformed({0, 1}) = op({0, 0});
    pass_or_fail_bool(check, rejects_operator(malformed));
    auto bad = initial;
    bad.block_size = 1;
    pass_or_fail_bool(check, rejects(bad));
    bad = initial;
    bad(1).resize({2, 2, 2});
    pass_or_fail_bool(check, rejects(bad));
    bad = initial;
    bad(0).cores[1].resize({2, bad(0).sizes(1), 1});
    pass_or_fail_bool(check, rejects(bad));
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 0.0})
    {
      bad = initial;
      bad(0).fill_with(value);
      pass_or_fail_bool(check, rejects(bad));
    }
    solver.number_eigenpairs = 6;
    pass_or_fail_bool(check, rejects(initial));
    // The starting frame holds six states, but rank-one final components hold at most 2+3=5.
    for (size_t k = 0; k < 2; ++k)
    {
      for (size_t d = 0; d < 3; ++d)
      {
        const size_t l = d == 0 ? 1 : 2, r = d == 2 ? 1 : 2;
        initial(k).cores[d].resize({l, initial(k).sizes(d), r});
        initial(k).cores[d].fill_with_random(generator);
      }
    }
    solver.max_allowed_ranks = 1;
    bool lost_states = false;
    try
    {
      solver.solve(op, initial, generator);
    }
    catch (const std::runtime_error& error)
    {
      lost_states = std::string(error.what()).find("lost independent states") != std::string::npos;
    }
    pass_or_fail_bool(check, lost_states);
    return 0;
  });
}

void edge_cases(bool& check)
{
  auto a = make_block_operator<1, double>();
  boba::TensorTrainDMRGEigensolverBlock<double> solver;
  std::mt19937 generator(123);
  auto rejects = [&](const auto& op)
  {
    try
    {
      solver.solve(op, generator);
    }
    catch (const std::invalid_argument&)
    {
      return true;
    }
    return false;
  };
  solver.number_eigenpairs = 0;
  pass_or_fail_bool(check, rejects(a));
  solver.number_eigenpairs = 6;
  pass_or_fail_bool(check, rejects(a));
  solver.number_eigenpairs = 1;
  solver.sites_per_step = 3;
  pass_or_fail_bool(check, rejects(a));
  solver.sites_per_step = 2;
  auto incompatible = a;
  incompatible({0, 1}) = a({0, 0});
  pass_or_fail_bool(check, rejects(incompatible));
  boba::BlockOperator<boba::TensorTrainMatrix<1, boba::host_space, double>> empty(2, 2);
  pass_or_fail_bool(check, rejects(empty));
  auto initial = solver.solve(a, generator).eigenvectors[0];
  for (auto& component : initial.vector_blocks)
  {
    component.fill_with_zeros();
  }
  bool rejected_zero = false;
  try
  {
    solver.solve(a, initial, generator);
  }
  catch (const std::invalid_argument&)
  {
    rejected_zero = true;
  }
  pass_or_fail_bool(check, rejected_zero);
  initial(0).fill_with(1.0);
  const auto zero = solver.solve(empty, initial, generator);
  pass_or_fail_bool(check, zero.converged);
  pass_or_fail(check, zero.eigenvalues.const_view()(0), 1.0e-12);
  // A one-mode off-diagonal operator needs no diagonal blocks for size inference.
  a({0, 0}) = {};
  a({1, 1}) = {};
  const auto offdiagonal = solver.solve(a, generator);
  pass_or_fail_bool(check, offdiagonal.converged);
  pass_or_fail_bool(check, offdiagonal.eigenvalues.const_view()(0) < 0);
  // An isolated zero component contributes zero norm, rather than being normalized separately.
  a = make_block_operator<1, double>(true);
  a({1, 1}) *= 0.0;
  const auto localized = solver.solve(a, generator);
  pass_or_fail_bool(check, localized.converged);
  pass_or_fail(check, boba::norm_frobenius(localized.eigenvectors[0](1)), 1.0e-12);
  boba::BlockOperator<boba::TensorTrainMatrix<1, boba::host_space, double>> single(1, 1);
  single({0, 0}) = a({0, 0});
  const auto block_result = solver.solve(single, generator);
  boba::TensorTrainDMRGEigensolver<double> scalar;
  const auto scalar_result = scalar.solve(single({0, 0}), generator);
  pass_or_fail(check, boba::norm_frobenius(block_result.eigenvalues - scalar_result.eigenvalues), 1.0e-12);
}

int main(int argc, char** argv)
{
  size_t sites = 2, states = 3, points = 3;
  size_t seed = 7913;
  std::string format = "dense";
  bool iterative = false, complex_data = false, edges = false, single_mode = false, residual_truncation = false, four_modes = false;
  bool known_rank = false, prescribed_spectrum = false, degenerate = false, capped = false, limits = false, require_backward = false;
  boba::argparser args(argc, argv);
  args.add_optional_argument(sites, "", "--sites", "One or two updated sites");
  args.add_optional_argument(states, "", "--states", "Number of lowest eigenpairs");
  args.add_optional_argument(format, "", "--operator_format", "dense, coo, or bcoo");
  args.add_optional_argument(iterative, "", "--iterative", "Use local LOBPCG");
  args.add_optional_argument(complex_data, "", "--complex", "Complex Hermitian blocks");
  args.add_optional_argument(edges, "", "--edge_cases", "Empty blocks, repeated spectra, and invalid inputs");
  args.add_optional_argument(single_mode, "", "--single_mode", "One-mode boundary case");
  args.add_optional_argument(four_modes, "", "--four_modes", "Four-mode real operator");
  args.add_optional_argument(residual_truncation, "", "--residual_truncation", "Residual-based rank selection");
  args.add_optional_argument(known_rank, "", "--known_rank", "Three components with a known entangled ground state");
  args.add_optional_argument(points, "", "--points", "Mode size for the known-rank fixture (2 to 4)");
  args.add_optional_argument(seed, "", "--seed", "Random seed for prescribed spectra and known ranks");
  args.add_optional_argument(prescribed_spectrum, "", "--prescribed_spectrum", "Random states with near-zero clustered eigenvalues");
  args.add_optional_argument(degenerate, "", "--degenerate", "A complete repeated low eigenspace");
  args.add_optional_argument(capped, "", "--capped", "Insufficient known-rank cap");
  args.add_optional_argument(limits, "", "--limits", "Separate sweep and local-iteration limits");
  args.add_optional_argument(require_backward, "", "--require_backward", "Require at least one backward traversal");
  args.parse_check();
  boba::init();
  bool check = true;
  try
  {
    if (known_rank)
    {
      known_rank_case(check, points, sites, iterative, format, capped, residual_truncation, seed);
    }
    else if (prescribed_spectrum)
    {
      if (complex_data)
      {
        spectrum_case<std::complex<double>>(check, sites, iterative, format, degenerate, residual_truncation, seed);
      }
      else
      {
        spectrum_case<double>(check, sites, iterative, format, degenerate, residual_truncation, seed);
      }
    }
    else if (limits)
    {
      run<4, double>(check, 1, false, format, false, false, false, 1, false, false, "sweep");
      run<4, double>(check, 2, true, format, false, false, false, 1, false, false, "local");
    }
    else if (single_mode)
    {
      run<1, double>(check, sites, iterative, format, false, false, false, states, residual_truncation, require_backward);
    }
    else if (four_modes)
    {
      run<4, double>(check, sites, iterative, format, false, false, false, states, residual_truncation, require_backward);
    }
    else if (complex_data)
    {
      run<3, std::complex<double>>(check, sites, iterative, format, false, false, false, states, residual_truncation, require_backward);
    }
    else
    {
      run<3, double>(check, sites, iterative, format, false, false, false, states, residual_truncation, require_backward);
    }
    if (edges)
    {
      edge_cases(check);
      initial_cases(check, format);
      run<3, double>(check, 2, false, format, true, true);
      run<3, double>(check, 2, false, format, false, false, true);
    }
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    check = false;
  }
  boba::finalize();
  return final_check(check);
}
