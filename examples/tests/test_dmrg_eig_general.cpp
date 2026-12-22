// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "common.hpp"

using complex_t = std::complex<double>;
using matrix_t = boba::Matrix<boba::host_space, complex_t>;

/**
 * @brief Exact TT-SVD of a rectangular dense block; reconstruction is checked separately.
 * Retain all economical singular vectors so this fixture has no solver-dependent rank policy.
 */
template <size_t dimension, typename data_t>
auto exact_block(const boba::Matrix<boba::host_space, data_t>& matrix,
                 const boba::Array<size_t, dimension>& rows, const boba::Array<size_t, dimension>& cols)
{
  boba::Array<size_t, 2 * dimension> extents, permutation;
  boba::Array<size_t, dimension> modes;
  for (size_t d = 0; d < dimension; ++d)
  {
    extents[d] = rows[d];
    extents[d + dimension] = cols[d];
    permutation[2 * d] = d;
    permutation[2 * d + 1] = d + dimension;
    modes[d] = rows[d] * cols[d];
  }
  auto tensor = boba::reshape_from_matrix<2 * dimension>(matrix, extents);
  boba::permute(tensor, permutation);
  auto remainder = boba::reshape_to_matrix(tensor, {modes[0], matrix.size() / modes[0]});
  boba::TensorTrain<dimension, boba::host_space, data_t> train(modes);
  size_t rank = 1;
  for (size_t d = 0; d + 1 < dimension; ++d)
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
  train.cores[dimension - 1] = boba::reshape_from_matrix<3>(remainder, {rank, modes[dimension - 1], 1});
  boba::TensorTrainMatrix<dimension, boba::host_space, data_t> result(rows, cols);
  result.reshape_from_tt(train);
  return result;
}

/** @brief Run an operator action on dense, COO, or BCOO blocks, retaining absent blocks as absent. */
template <size_t dimension, typename data_t, typename action_t>
auto with_format(const boba::BlockOperator<boba::TensorTrainMatrix<dimension, boba::host_space, data_t>>& a,
                 const std::string& format, const action_t& action)
{
  if (format == "dense")
  {
    return action(a);
  }
  if (format == "coo")
  {
    using sparse_t = decltype(boba::from_dense(a({0, 0})));
    boba::BlockOperator<sparse_t> sparse(a.block_rows, a.block_cols);
    for (size_t block = 0; block < a.operator_blocks.size(); ++block)
    {
      if (a.operator_blocks[block].get_number_elements() > 0)
      {
        sparse.operator_blocks[block] = boba::from_dense(a.operator_blocks[block]);
      }
    }
    return action(sparse);
  }
  if (format == "bcoo")
  {
    using sparse_t = decltype(boba::from_dense_bcoo(a({0, 0})));
    boba::BlockOperator<sparse_t> sparse(a.block_rows, a.block_cols);
    for (size_t block = 0; block < a.operator_blocks.size(); ++block)
    {
      if (a.operator_blocks[block].get_number_elements() > 0)
      {
        sparse.operator_blocks[block] = boba::from_dense_bcoo(a.operator_blocks[block]);
      }
    }
    return action(sparse);
  }
  throw std::invalid_argument("Expected dense, coo, or bcoo operator format");
}

/** @brief Independently flatten block TT states into columns for explicit residual and subspace checks. */
template <size_t dimension>
matrix_t flatten(const std::vector<boba::BlockVector<boba::TensorTrain<dimension, boba::host_space, complex_t>>>& vectors,
                 const std::vector<size_t>& starts)
{
  matrix_t output({starts.back(), vectors.size()});
  for (size_t state = 0; state < vectors.size(); ++state)
  {
    for (size_t component = 0; component + 1 < starts.size(); ++component)
    {
      const auto tensor = vectors[state](component).decompress();
      output.replace_submatrix({starts[component], starts[component + 1]}, {state, state + 1},
        boba::reshape_to_matrix(tensor, {tensor.size(), 1}));
    }
  }
  return output;
}

/**
 * @brief Verify full eigenpair residuals, unit norms, Schur orthogonality, and the invariant-subspace residual.
 * The 2e-8 external tolerance allows TT-SVD/QR roundoff while the solver requests 1e-9 residuals.
 */
template <size_t dimension>
void check_result(bool& check, const boba::TensorTrainGeneralEigenResultBlock<dimension, complex_t>& result,
                  const matrix_t& a, const std::vector<size_t>& starts, bool expect_convergence)
{
  const auto vectors = flatten(result.eigenvectors, starts);
  const auto schur = flatten(result.schur_vectors, starts);
  matrix_t identity({schur.cols(), schur.cols()});
  identity.set_to_identity_matrix();
  pass_or_fail(check, boba::norm_frobenius(schur.conjugate_transpose() * schur - identity), 2.0e-8);
  const auto values = result.eigenvalues.const_view();
  const auto errors = result.residuals.const_view();
  for (size_t state = 0; state < vectors.cols(); ++state)
  {
    const auto vector = vectors.extract_columns(state);
    pass_or_fail(check, boba::norm_frobenius(vector) - 1.0, 2.0e-8);
    const double error = boba::norm_frobenius(a * vector - vector * values(state)) / std::max(1.0, std::abs(values(state)));
    pass_or_fail(check, error - errors(state), 2.0e-8);
    if (expect_convergence)
    {
      pass_or_fail(check, error, 2.0e-8);
    }
  }
  const double subspace_error = boba::norm_frobenius(a * schur - schur * result.schur_form) /
                               std::max(1.0, boba::norm_frobenius(result.schur_form));
  pass_or_fail(check, subspace_error - result.subspace_residual, 2.0e-8);
  pass_or_fail_bool(check, result.converged == expect_convergence);
  if (expect_convergence)
  {
    pass_or_fail_bool(check, result.subspace_converged);
    pass_or_fail(check, subspace_error, 2.0e-8);
  }
}

/**
 * @brief General TT sweeps on three unequal grids or one scalar grid, with prescribed nonnormal invariant spaces.
 * A=Q*B*Q^H with orthogonal/unitary Q and block-triangular B. Real B has a -2 +/- i conjugate pair;
 * complex B has prescribed complex diagonals. Leading/trailing three-dimensional subspaces are known Q slices.
 * Off-diagonal entries inside those blocks make their individual eigenvectors nonorthogonal.
 */
template <size_t dimension, typename data_t>
void spectrum_case(bool& check, const std::string& format, size_t sites, bool iterative, bool scalar,
                   bool largest, bool residual_truncation, const std::string& limit, size_t seed)
{
  using input_matrix_t = boba::Matrix<boba::host_space, data_t>;
  using operator_t = boba::TensorTrainMatrix<dimension, boba::host_space, data_t>;
  std::vector<boba::Array<size_t, dimension>> sizes(scalar ? 1 : 3);
  std::vector<size_t> starts(1, 0);
  for (size_t component = 0; component < sizes.size(); ++component)
  {
    for (size_t d = 0; d < dimension; ++d)
    {
      sizes[component][d] = scalar ? 3 : 2 + size_t(component == 2 || (component == 1 && d % 2 == 1));
    }
    if constexpr (dimension == 1)
    {
      sizes[component][0] = scalar ? 9 : 3 + component;
    }
    starts.push_back(starts.back() + boba::product(sizes[component]));
  }
  const size_t n = starts.back();
  std::mt19937 generator(seed);
  auto random = boba::detail::random_normal_matrix<data_t>(n, n, generator);
  boba::QR<boba::host_space, data_t> qr;
  qr(random);
  input_matrix_t triangular({n, n});
  triangular.fill_with_zeros();
  auto t = triangular.view();
  std::vector<complex_t> spectrum(n);
  for (size_t j = 0; j < n; ++j)
  {
    spectrum[j] = j < 3 ? complex_t(-2.0 + 0.5 * static_cast<double>(j), 0.0) : complex_t(1.0 + static_cast<double>(j), 0.0);
    if constexpr (!std::same_as<data_t, double>)
    {
      spectrum[j] += complex_t(0.0, 0.1 * static_cast<double>(j + 1));
      t({j, j}) = spectrum[j];
    }
    else
    {
      t({j, j}) = spectrum[j].real();
    }
  }
  if constexpr (std::same_as<data_t, double>)
  {
    t({0, 0}) = -2.0;
    t({1, 1}) = -2.0;
    t({0, 1}) = -1.0;
    t({1, 0}) = 1.0;
    spectrum[0] = complex_t(-2.0, -1.0);
    spectrum[1] = complex_t(-2.0, 1.0);
  }
  t({0, 2}) = data_t(0.8);
  t({1, 2}) = data_t(0.3);
  t({n - 3, n - 2}) = data_t(0.7);
  t({n - 2, n - 1}) = data_t(0.4);
  const auto dense_input = qr.Q * triangular * qr.Q.conjugate_transpose();
  const auto dense = boba::detail::general_eigen_complex_tensor(static_cast<const boba::Tensor<2, boba::host_space, data_t>&>(dense_input));
  const auto dense_matrix = boba::reshape_to_matrix(dense, {n, n});
  boba::BlockOperator<operator_t> a(sizes.size(), sizes.size());
  for (size_t row = 0; row < sizes.size(); ++row)
  {
    for (size_t col = 0; col < sizes.size(); ++col)
    {
      const auto block = dense_input.get_submatrix({starts[row], starts[row + 1]}, {starts[col], starts[col + 1]});
      a({row, col}) = exact_block(block, sizes[row], sizes[col]);
      pass_or_fail(check, boba::norm_frobenius(a({row, col}).decompress() - block), 1.0e-10);
    }
  }
  /** @brief Independently order the analytic spectrum; the selected invariant spaces are known Q slices. */
  std::sort(spectrum.begin(), spectrum.end(), [=](complex_t x, complex_t y)
  {
    if (largest && std::abs(x) > std::abs(y))
    {
      return true;
    }
    if (largest && std::abs(x) < std::abs(y))
    {
      return false;
    }
    if (x.real() < y.real())
    {
      return true;
    }
    if (x.real() > y.real())
    {
      return false;
    }
    return x.imag() < y.imag();
  });
  boba::TensorTrainDMRGGeneralEigensolverBlock<data_t> solver;
  solver.number_eigenpairs = 3;
  solver.sites_per_step = sites;
  solver.kickrank = 3;
  solver.max_allowed_ranks = limit == "rank" ? 1 : 64;
  solver.max_sweeps = limit == "sweep" ? 1 : (limit == "local" ? 2 : 40);
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.local_max_iterations = limit == "local" ? 0 : 300;
  solver.local_max_subspace_size = 48;
  solver.convergence_tolerance = 1.0e-9;
  solver.truncation_tolerance = residual_truncation ? 0.5 : 1.0e-13;
  solver.residual_truncation = residual_truncation;
  solver.eigenvalue_target = largest ? boba::EigenvalueTarget::largest_magnitude : boba::EigenvalueTarget::smallest_real_part;
  const auto result = with_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });
  std::cout << "sweeps " << result.sweeps << ", dense " << result.dense_local_solves
            << ", iterative " << result.iterative_local_solves << ", residual " << result.subspace_residual << '\n';
  const bool converges = limit.empty();
  check_result(check, result, dense_matrix, starts, converges);
  if (converges)
  {
    const auto values = result.eigenvalues.const_view();
    std::vector<bool> matched(3, false);
    for (size_t state = 0; state < 3; ++state)
    {
      double distance = std::numeric_limits<double>::infinity();
      size_t match = 0;
      for (size_t reference = 0; reference < 3; ++reference)
      {
        if (!matched[reference] && std::abs(values(state) - spectrum[reference]) < distance)
        {
          distance = std::abs(values(state) - spectrum[reference]);
          match = reference;
        }
      }
      matched[match] = true;
      pass_or_fail(check, distance, 2.0e-8);
    }
    auto q_complex = boba::detail::general_eigen_complex_tensor(static_cast<const boba::Tensor<2, boba::host_space, data_t>&>(qr.Q));
    const auto q = boba::reshape_to_matrix(q_complex, {n, n});
    const auto exact = q.get_submatrix({0, n}, largest ? boba::Array<size_t, 2>{n - 3, n} : boba::Array<size_t, 2>{0, 3});
    const auto schur = flatten(result.schur_vectors, starts);
    pass_or_fail(check, boba::norm_frobenius(schur * schur.conjugate_transpose() - exact * exact.conjugate_transpose()), 2.0e-7);
    if (iterative && dimension > 1)
    {
      pass_or_fail_bool(check, result.iterative_local_solves > 0 && result.local_iterations > 0);
    }
    if (scalar)
    {
      boba::TensorTrainDMRGGeneralEigensolver<data_t> single;
      single.number_eigenpairs = solver.number_eigenpairs;
      single.sites_per_step = solver.sites_per_step;
      single.kickrank = solver.kickrank;
      single.max_direct_solve_size = solver.max_direct_solve_size;
      single.local_max_iterations = solver.local_max_iterations;
      single.eigenvalue_target = solver.eigenvalue_target;
      const auto scalar_result = with_format(a, format, [&](const auto& op)
      {
        return single.solve(op({0, 0}), generator);
      });
      pass_or_fail_bool(check, scalar_result.converged);
      const auto scalar_values = scalar_result.eigenvalues.const_view();
      for (size_t state = 0; state < 3; ++state)
      {
        double distance = std::numeric_limits<double>::infinity();
        for (size_t reference = 0; reference < 3; ++reference)
        {
          distance = std::min(distance, std::abs(scalar_values(state) - spectrum[reference]));
        }
        pass_or_fail(check, distance, 2.0e-7);
      }
      const auto restarted = with_format(a, format, [&](const auto& op)
      {
        return single.solve(op({0, 0}), scalar_result.eigenvectors.front(), generator);
      });
      pass_or_fail_bool(check, restarted.converged);
    }
  }
  else
  {
    pass_or_fail_bool(check, result.subspace_residual > solver.convergence_tolerance);
    if (limit == "local")
    {
      pass_or_fail_bool(check, result.local_iterations == 0 && result.unconverged_local_solves > 0);
    }
  }
}

/**
 * @brief Dense Schur ordering and restarted matrix-free Arnoldi on a known nonnormal spectrum.
 * The unitary similarity and triangular diagonal supply independent eigenvalue references.
 * A defective Jordan block checks Schur invariance without incorrectly requiring independent eigenvectors.
 */
void local_cases(bool& check)
{
  std::mt19937 generator(7342);
  constexpr size_t n = 36, b = 3;
  auto random = boba::detail::random_normal_matrix<complex_t>(n, n, generator);
  boba::QR<boba::host_space, complex_t> qr;
  qr(random);
  matrix_t t({n, n});
  t.fill_with_zeros();
  auto view = t.view();
  for (size_t j = 0; j < n; ++j)
  {
    view({j, j}) = complex_t(j < 3 ? -4.0 + static_cast<double>(j) : (j + 3 < n ? 0.1 * static_cast<double>(j) : 6.0 + static_cast<double>(j - (n - 3))), 0.02 * static_cast<double>(j));
  }
  view({0, 1}) = 0.3;
  view({1, 2}) = 0.2;
  view({n - 3, n - 2}) = 0.4;
  const auto a = qr.Q * t * qr.Q.conjugate_transpose();
  for (const auto target : {boba::EigenvalueTarget::smallest_real_part, boba::EigenvalueTarget::largest_magnitude})
  {
    boba::GeneralSchur<complex_t> dense;
    dense(a, target);
    pass_or_fail(check, boba::norm_frobenius(a * dense.schur_vectors - dense.schur_vectors * dense.schur_form), 1.0e-10);
    const auto eigenvectors = dense.eigenvectors();
    matrix_t scaled;
    boba::apply_as_diagonal_right(dense.eigenvalues, eigenvectors, scaled);
    pass_or_fail(check, boba::norm_frobenius(a * eigenvectors - scaled), 1.0e-9);
    boba::KrylovSchur<complex_t> solver;
    solver.target = target;
    solver.max_iterations = 400;
    solver.max_subspace_size = 10;
    solver.tolerance_relative = 1.0e-10;
    const auto initial = boba::detail::random_normal_matrix<complex_t>(n, b, generator);
    /** @brief Apply the explicit reference matrix to arbitrary-width Arnoldi batches. */
    const auto apply = [&](const matrix_t& input) { return a * input; };
    const auto result = solver.solve(apply, initial);
    pass_or_fail_bool(check, result.converged && result.iterations > 0 && result.restarts > 0);
    pass_or_fail(check, boba::norm_frobenius(result.eigenvalues - dense.eigenvalues.get_subvector({0, b})), 2.0e-8);
    pass_or_fail(check, boba::norm_frobenius(a * result.schur_vectors - result.schur_vectors * result.schur_form), 2.0e-8);
    solver.max_iterations = 0;
    const auto stopped = solver.solve(apply, initial);
    pass_or_fail_bool(check, !stopped.converged && stopped.iterations == 0);
  }
  matrix_t jordan({4, 4});
  jordan.set_to_identity_matrix();
  auto j = jordan.view();
  for (size_t row = 0; row < 3; ++row)
  {
    j({row, row + 1}) = 1.0;
  }
  boba::GeneralSchur<complex_t> eig;
  eig(jordan);
  pass_or_fail(check, boba::norm_frobenius(jordan * eig.schur_vectors - eig.schur_vectors * eig.schur_form), 1.0e-12);
  matrix_t identity({4, 4});
  identity.set_to_identity_matrix();
  pass_or_fail(check, boba::norm_frobenius(eig.schur_vectors.conjugate_transpose() * eig.schur_vectors - identity), 1.0e-12);
}

/** @brief Return true only when a malformed solver request raises the documented invalid_argument. */
template <typename action_t>
bool rejects(const action_t& action)
{
  try
  {
    action();
  }
  catch (const std::invalid_argument&)
  {
    return true;
  }
  return false;
}

/**
 * @brief Missing asymmetric blocks, isolated zero components, zero operators, and malformed starts.
 * The six-by-six reference is upper triangular with diagonal (-2,-1,0,1,2,0), independently known.
 * An initial vector supplies the entirely absent third row's dimensions. Also check a defective
 * one-block Jordan system through the public TT API, using its Schur invariant rather than eigenvector independence.
 */
void edge_cases(bool& check, const std::string& format)
{
  using operator_t = boba::TensorTrainMatrix<1, boba::host_space, double>;
  using real_matrix_t = boba::Matrix<boba::host_space, double>;
  using tt_t = boba::TensorTrain<1, boba::host_space, double>;
  boba::BlockOperator<operator_t> a(3, 3);
  real_matrix_t first({2, 2}), second({3, 3}), coupling({2, 3});
  first.fill_with_zeros();
  second.fill_with_zeros();
  coupling.fill_with(0.2);
  auto f = first.view();
  auto v = second.view();
  f({0, 0}) = -2.0;
  f({1, 1}) = -1.0;
  f({0, 1}) = 0.4;
  v({1, 1}) = 1.0;
  v({2, 2}) = 2.0;
  a({0, 0}) = exact_block<1>(first, {2}, {2});
  a({1, 1}) = exact_block<1>(second, {3}, {3});
  a({0, 1}) = exact_block<1>(coupling, {2}, {3});
  matrix_t dense({6, 6});
  dense.fill_with_zeros();
  auto d = dense.view();
  for (size_t row = 0; row < 2; ++row)
  {
    for (size_t col = 0; col < 2; ++col)
    {
      d({row, col}) = f({row, col});
    }
    for (size_t col = 2; col < 5; ++col)
    {
      d({row, col}) = 0.2;
    }
  }
  d({3, 3}) = 1.0;
  d({4, 4}) = 2.0;
  boba::BlockVector<tt_t> initial(3);
  initial(0).resize({2});
  initial(1).resize({3});
  initial(2).resize({1});
  for (size_t component = 0; component < 3; ++component)
  {
    initial(component).fill_with(component == 0 ? 1.0 : 0.0);
  }
  boba::TensorTrainDMRGGeneralEigensolverBlock<double> solver;
  solver.number_eigenpairs = 2;
  std::mt19937 generator(2481);
  with_format(a, format, [&](const auto& op)
  {
    const auto before = initial(0).decompress();
    const auto result = solver.solve(op, initial, generator);
    check_result(check, result, dense, {0, 2, 5, 6}, true);
    pass_or_fail(check, boba::norm_frobenius(initial(0).decompress() - before), 1.0e-14);
    const auto values = result.eigenvalues.const_view();
    pass_or_fail(check, std::abs(values(0) + 2.0), 1.0e-10);
    pass_or_fail(check, std::abs(values(1) + 1.0), 1.0e-10);
    pass_or_fail(check, boba::norm_frobenius(result.eigenvectors[0](2)), 1.0e-12);
    pass_or_fail_bool(check, rejects([&]() { solver.solve(op, generator); }));
    auto zero_operator = op;
    zero_operator.operator_blocks.assign(op.operator_blocks.size(), {});
    const auto zero = solver.solve(zero_operator, initial, generator);
    auto zero_matrix = dense;
    zero_matrix.fill_with_zeros();
    check_result(check, zero, zero_matrix, {0, 2, 5, 6}, true);
    auto bad = initial;
    bad.block_size = 2;
    pass_or_fail_bool(check, rejects([&]() { solver.solve(op, bad, generator); }));
    bad = initial;
    bad(0).cores[0].resize({2, 2, 1});
    pass_or_fail_bool(check, rejects([&]() { solver.solve(op, bad, generator); }));
    bad = initial;
    for (auto& component : bad.vector_blocks)
    {
      component.fill_with(0.0);
    }
    pass_or_fail_bool(check, rejects([&]() { solver.solve(op, bad, generator); }));
    auto malformed = op;
    malformed.operator_blocks.pop_back();
    pass_or_fail_bool(check, rejects([&]() { solver.solve(malformed, initial, generator); }));
    solver.local_max_subspace_size = 0;
    pass_or_fail_bool(check, rejects([&]() { solver.solve(op, initial, generator); }));
    solver.local_max_subspace_size = 32;
    solver.eigenvalue_target = static_cast<boba::EigenvalueTarget>(99);
    pass_or_fail_bool(check, rejects([&]() { solver.solve(op, initial, generator); }));
    solver.eigenvalue_target = boba::EigenvalueTarget::smallest_real_part;
    return 0;
  });
  real_matrix_t jordan({6, 6});
  jordan.set_to_identity_matrix();
  auto j = jordan.view();
  for (size_t row = 0; row + 1 < 6; ++row)
  {
    j({row, row + 1}) = 1.0;
  }
  boba::BlockOperator<operator_t> block(1, 1);
  block({0, 0}) = exact_block<1>(jordan, {6}, {6});
  solver.number_eigenpairs = 3;
  const auto result = with_format(block, format, [&](const auto& op) { return solver.solve(op, generator); });
  const auto jordan_complex = boba::detail::general_eigen_complex_tensor(static_cast<const boba::Tensor<2, boba::host_space, double>&>(jordan));
  check_result(check, result, boba::reshape_to_matrix(jordan_complex, {6, 6}), {0, 6}, true);
}

/**
 * @brief Entangled four-mode ground state with exact middle rank n^2 and a nonnormal component coupling.
 * H=2I-P_(0,2)-P_(1,3) has psi=delta(i0,i2)*delta(i1,i3)/n as its unique zero mode.
 * B=Q*upper(-.3,-.1,.1)*Q^T, with Q=I-v*v^T/7 and v=(1,2,3), gives the full
 * block ground state Q(:,0)*psi and eigenvalue -.3. The reference H is assembled directly
 * from projector entries, independently of the TT Kronecker construction. For n=3, initial
 * rank two and two enrichment columns cannot fit the rank-nine ground state in one forward pass.
 */
void known_rank_case(bool& check, const std::string& format, size_t sites, const std::string& limit, size_t seed)
{
  constexpr size_t n = 3, full = n * n * n * n;
  using real_matrix_t = boba::Matrix<boba::host_space, double>;
  using operator_t = boba::TensorTrainMatrix<4, boba::host_space, double>;
  real_matrix_t identity({n, n});
  identity.set_to_identity_matrix();
  boba::Array<real_matrix_t, 4> factors;
  for (size_t d = 0; d < 4; ++d)
  {
    factors[d] = identity;
  }
  const auto tt_identity = boba::make_ttm_from_matrices(factors);
  auto h = 2.0 * tt_identity;
  for (size_t pair = 0; pair < 2; ++pair)
  {
    for (size_t row = 0; row < n; ++row)
    {
      for (size_t col = 0; col < n; ++col)
      {
        auto projector = factors;
        projector[pair].fill_with_zeros();
        projector[pair + 2].fill_with_zeros();
        auto first = projector[pair].view();
        auto second = projector[pair + 2].view();
        first({row, col}) = 1.0 / static_cast<double>(n);
        second({row, col}) = 1.0;
        h -= boba::make_ttm_from_matrices(projector);
      }
    }
  }
  real_matrix_t q({3, 3}), triangular({3, 3});
  auto qv = q.view();
  for (size_t row = 0; row < 3; ++row)
  {
    for (size_t col = 0; col < 3; ++col)
    {
      qv({row, col}) = double(row == col) - static_cast<double>((row + 1) * (col + 1)) / 7.0;
    }
  }
  triangular.fill_with_zeros();
  auto t = triangular.view();
  t({0, 0}) = -0.3;
  t({1, 1}) = -0.1;
  t({2, 2}) = 0.1;
  t({0, 1}) = 0.2;
  t({1, 2}) = 0.3;
  const auto component_matrix = q * triangular * q.transpose();
  const auto b = component_matrix.const_view();
  boba::BlockOperator<operator_t> a(3, 3);
  for (size_t row = 0; row < 3; ++row)
  {
    for (size_t col = 0; col < 3; ++col)
    {
      a({row, col}) = b({row, col}) * tt_identity;
      if (row == col)
      {
        a({row, col}) += h;
      }
    }
  }
  matrix_t dense({3 * full, 3 * full}), expected({3 * full, 1});
  dense.fill_with_zeros();
  expected.fill_with_zeros();
  auto dense_view = dense.view();
  auto exact = expected.view();
  const boba::Multiindexer<4> modes(boba::filled_array<4>(n));
  for (size_t row = 0; row < full; ++row)
  {
    const auto r = modes.multiindex(row);
    for (size_t col = 0; col < full; ++col)
    {
      const auto c = modes.multiindex(col);
      const double h_value = 2.0 * double(row == col) -
        double(r[1] == c[1] && r[3] == c[3] && r[0] == r[2] && c[0] == c[2]) / static_cast<double>(n) -
        double(r[0] == c[0] && r[2] == c[2] && r[1] == r[3] && c[1] == c[3]) / static_cast<double>(n);
      for (size_t component_row = 0; component_row < 3; ++component_row)
      {
        for (size_t component_col = 0; component_col < 3; ++component_col)
        {
          dense_view({component_row * full + row, component_col * full + col}) =
            double(component_row == component_col) * h_value + double(row == col) * b({component_row, component_col});
        }
      }
    }
    for (size_t component = 0; component < 3; ++component)
    {
      exact({component * full + row, 0}) = qv({component, 0}) *
        double(r[0] == r[2] && r[1] == r[3]) / static_cast<double>(n);
    }
  }
  boba::TensorTrainDMRGGeneralEigensolverBlock<double> solver;
  solver.number_eigenpairs = 1;
  solver.sites_per_step = sites;
  solver.kickrank = 2;
  solver.max_allowed_ranks = limit == "rank" ? n * n - 1 : n * n;
  solver.max_sweeps = limit == "sweep" ? 1 : 20;
  solver.local_max_iterations = limit == "local" ? 0 : 300;
  solver.max_direct_solve_size = 0;
  solver.convergence_tolerance = 1.0e-9;
  solver.truncation_tolerance = 1.0e-13;
  std::mt19937 generator(seed);
  const auto result = with_format(a, format, [&](const auto& op) { return solver.solve(op, generator); });
  std::cout << "known rank 9, sweeps " << result.sweeps << ", residual " << result.subspace_residual << '\n';
  check_result(check, result, dense, {0, full, 2 * full, 3 * full}, limit.empty());
  if (limit.empty())
  {
    pass_or_fail(check, std::abs(result.eigenvalues.const_view()(0) + 0.3), 2.0e-8);
    const auto schur = flatten(result.schur_vectors, {0, full, 2 * full, 3 * full});
    pass_or_fail(check, boba::norm_frobenius(schur * schur.conjugate_transpose() - expected * expected.conjugate_transpose()), 2.0e-7);
    pass_or_fail_bool(check, result.sweeps > 1 && result.iterative_local_solves > 0 && result.local_iterations > 0);
  }
  else
  {
    pass_or_fail_bool(check, result.subspace_residual > solver.convergence_tolerance);
  }
}

/** @brief Parse CI cases and execute real/complex, scalar/block, and local-solver checks with BoBa initialized. */
int main(int argc, char** argv)
{
  std::string format = "dense", limit;
  size_t sites = 2, seed = 6917;
  bool iterative = false, complex_data = false, scalar = false, largest = false, residual = false, one_mode = false, local = false, edges = false, known_rank = false;
  boba::argparser args(argc, argv);
  args.add_optional_argument(format, "", "--operator_format", "dense, coo, or bcoo");
  args.add_optional_argument(sites, "", "--sites", "One or two sites per update");
  args.add_optional_argument(iterative, "", "--iterative", "Force matrix-free local solves where their dimension permits");
  args.add_optional_argument(complex_data, "", "--complex", "Complex nonnormal operator");
  args.add_optional_argument(scalar, "", "--scalar", "Check the scalar TT adapter as well as a one-block solve");
  args.add_optional_argument(largest, "", "--largest", "Target largest magnitude rather than smallest real part");
  args.add_optional_argument(residual, "", "--residual_truncation", "Truncate against the coupled Schur residual");
  args.add_optional_argument(one_mode, "", "--one_mode", "One-mode boundary");
  args.add_optional_argument(edges, "", "--edge_cases", "Empty blocks, zero starts, invalid layouts, and defective TT operator");
  args.add_optional_argument(known_rank, "", "--known_rank", "Entangled ground state requiring middle rank nine and backward sweeps");
  args.add_optional_argument(local, "", "--local", "Dense Schur and restarted Arnoldi unit checks");
  args.add_optional_argument(limit, "", "--limit", "rank, sweep, or local limit must prevent convergence");
  args.add_optional_argument(seed, "", "--seed", "Deterministic initial and reference generator");
  args.parse_check();
  boba::init();
  bool check = true;
  try
  {
    if (known_rank)
    {
      known_rank_case(check, format, sites, limit, seed);
    }
    else if (edges)
    {
      edge_cases(check, format);
    }
    else if (local)
    {
      local_cases(check);
    }
    else if (one_mode)
    {
      spectrum_case<1, double>(check, format, sites, iterative, scalar, largest, residual, limit, seed);
    }
    else if (complex_data)
    {
      spectrum_case<3, complex_t>(check, format, sites, iterative, scalar, largest, residual, limit, seed);
    }
    else
    {
      spectrum_case<3, double>(check, format, sites, iterative, scalar, largest, residual, limit, seed);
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
