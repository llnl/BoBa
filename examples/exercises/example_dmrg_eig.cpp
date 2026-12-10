// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "../tests/common.hpp"

/** @brief Select operator storage while keeping reference checks independent. */
template <size_t dimension, typename data_t, typename operation_t>
auto with_operator_format(const boba::TensorTrainMatrix<dimension, boba::host_space, data_t>& a,
                          const std::string& format, operation_t operation)
{
  if (format == "dense")
  {
    return operation(a);
  }
  if (format == "coo")
  {
    return operation(boba::from_dense(a));
  }
  if (format == "bcoo")
  {
    return operation(boba::from_dense_bcoo(a));
  }
  throw std::invalid_argument("Operator format must be dense, coo, or bcoo");
}

double mode_weight(size_t mode, bool degenerate, bool clustered)
{
  return degenerate ? 1.0 : 1.0 + (clustered ? 1.0e-3 : 0.3) * static_cast<double>(mode);
}

/**
 * @brief Build a small Hermitian Hamiltonian from local operators and pair interactions.
 * With L=tridiag(-1,2,-1), D=diag(j-(n-1)/2), and identities on other modes,
 * H = sum_d w_d*L_d - 10*I + coupling*sum_d D_d*D_(d+1).
 * The last sum is present only for coupled=true. Weights are 1+0.3*d, all one
 * for degenerate=true, or 1+0.001*d for clustered=true. No mesh-spacing factor.
 * For complex scalars the off-diagonals acquire conjugate phases; the spectrum
 * is preserved while the eigenvectors require complex arithmetic.
 */
template <size_t dimension, typename data_t>
boba::TensorTrainMatrix<dimension, boba::host_space, data_t> make_hamiltonian(
  size_t n, bool coupled, bool degenerate, double coupling = 0.35, bool clustered = false)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  const auto sizes = boba::filled_array<dimension>(n);

  // Build the one-dimensional stencil. Conjugate phases preserve Hermiticity
  // and are a unitary change of basis, leaving the Dirichlet spectrum unchanged.
  // In particular L_complex=U*L_real*U^H with U_jj=phase^j. D commutes with U,
  // so the optional diagonal coupling also preserves this spectral equivalence.
  matrix_t identity({n, n});
  identity.set_to_identity_matrix();
  auto laplacian = data_t(2) * identity;
  auto laplacian_view = laplacian.view();
  data_t phase = data_t(1);
  if constexpr (!std::is_same_v<data_t, boba::real_type_t<data_t>>)
  {
    phase = std::polar(1.0, 0.37);
  }
  boba::loop<boba::host_space, 1>(n - 1, [=](boba::index_t i)
  {
    laplacian_view({i + 1, i}) = -phase;
    laplacian_view({i, i + 1}) = -boba::conj(phase);
  });

  // Equal weights give repeated levels in the uncoupled Kronecker sum. Coupling
  // makes the eigenvectors nonseparable, requiring the TT solver to adapt its bases.
  boba::Array<matrix_t, dimension> local_operators;
  for (size_t d = 0; d < dimension; ++d)
  {
    local_operators[d] = data_t(mode_weight(d, degenerate, clustered)) * laplacian;
  }
  auto a = boba::make_ttm_kronecker_sum(local_operators);

  // Add the -10*I shift and optional adjacent-mode interactions.
  for (size_t term = dimension; term < dimension + 1 + (coupled ? dimension - 1 : 0); ++term)
  {
    boba::TensorTrainMatrix<dimension, boba::host_space, data_t> product(sizes, sizes);
    for (size_t d = 0; d < dimension; ++d)
    {
      auto factor = identity;
      if (term > dimension)
      {
        const size_t neighbor = term - dimension - 1;
        if (d == neighbor || d == neighbor + 1)
        {
          // D is diagonal locally but does not commute with L. Its product on two
          // adjacent modes couples their eigenvectors while remaining a rank-one
          // TT operator term; adding the terms produces the full interaction.
          factor.fill_with_zeros();
          auto factor_view = factor.view();
          boba::loop<boba::host_space, 1>(n, [=](boba::index_t j)
          {
            factor_view({j, j}) = data_t(static_cast<double>(j) - 0.5 * static_cast<double>(n - 1));
          });
        }
        if (d == 0)
        {
          // Put the scalar coefficient on exactly one core of the product. Applying
          // it to both interacting cores would incorrectly square the coupling strength.
          factor *= data_t(coupling);
        }
      }
      if (term == dimension && d == 0)
      {
        // Likewise place the global shift's coefficient on one identity factor only.
        factor *= data_t(-10);
      }
      product.cores[d] = boba::reshape_from_matrix<4>(factor, {1, n, n, 1});
    }
    a += product;
  }
  return a;
}

/**
 * @brief Solve the TT problem, then verify eigenvalues, residuals, and invariant subspace.
 * The default four points per mode keep dense references affordable; tt_reference
 * uses analytic eigenvalues and TT checks for larger uncoupled problems. The solver
 * receives the TT operator throughout. capped=true is a deliberate failure-to-converge
 * case, so that path checks the returned status and structural invariants instead.
 */
template <size_t dimension, typename data_t>
bool run_example(size_t states, size_t sites, bool iterative, bool coupled, bool degenerate, bool residual_truncation, size_t kickrank, bool capped, bool verbose,
                 size_t points, double coupling, bool clustered, bool tt_reference, size_t local_iterations, size_t direct_size, const std::string& format, size_t dense_core_size)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  bool check = true;

  // 1. Configure the solve. states controls the number of simultaneous eigenvectors;

  // sites controls the local optimization width. They are independent choices.
  if (points < 2 || !std::isfinite(coupling) || (tt_reference && coupled))
  {
    throw std::invalid_argument("Require points >= 2, finite coupling, and an uncoupled operator for the TT reference");
  }
  const auto a = make_hamiltonian<dimension, data_t>(points, coupled, degenerate, coupling, clustered);
  std::mt19937 generator(7891);
  boba::TensorTrainDMRGEigensolver<data_t> solver;
  solver.number_eigenpairs = states;
  solver.sites_per_step = sites;
  solver.max_dense_operator_core_size = dense_core_size;

  // A zero dense-size threshold requests LOBPCG, but local dimensions below 5*states
  // still use the solver's mandatory dense fallback. The default large threshold
  // makes all local solves dense for these small demonstration problems.
  solver.max_direct_solve_size = iterative ? 0 : direct_size;
  solver.max_sweeps = capped ? 1 : 30;
  solver.max_allowed_ranks = capped ? 1 : 32;
  solver.kickrank = kickrank;
  solver.local_max_iterations = local_iterations;
  solver.convergence_tolerance = 1.0e-8;

  // Keep compression tighter than the requested residual so ordinary success cases
  // test the eigensolver without an intentionally restrictive truncation budget.
  solver.truncation_tolerance = 1.0e-11;
  solver.residual_truncation = residual_truncation;
  solver.verbose = verbose;
  const auto result = with_operator_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });

  // Analytic eigenvalues and fresh TT residuals avoid a dense global reference.
  if (tt_reference)
  {
    std::vector<double> analytic;
    const boba::Multiindexer<dimension> modes(boba::filled_array<dimension>(points));
    for (size_t mode = 0; mode < modes.size(); ++mode)
    {
      const auto indices = modes.multiindex(mode);
      double value = -10.0;
      for (size_t d = 0; d < dimension; ++d)
      {
        value += mode_weight(d, degenerate, clustered) *
                 (2.0 - 2.0 * std::cos(boba::pi * static_cast<double>(indices[d] + 1) / static_cast<double>(points + 1)));
      }
      analytic.push_back(value);
    }
    std::sort(analytic.begin(), analytic.end());
    pass_or_fail_bool(check, result.converged);
    const auto values = result.eigenvalues.const_view();
    const auto reported = result.residuals.const_view();
    for (size_t state = 0; state < states; ++state)
    {
      const auto& vector = result.eigenvectors[state];
      const double residual = boba::norm_frobenius(a * vector - vector * data_t(values(state))) /
                              std::max(1.0, std::abs(values(state)));
      pass_or_fail(check, values(state) - analytic[state], 1.0e-7);
      pass_or_fail(check, residual, 1.0e-8);
      pass_or_fail(check, residual - reported(state), 1.0e-10);
      pass_or_fail(check, boba::norm_frobenius(vector) - 1.0, 1.0e-10);
      for (size_t other = 0; other < state; ++other)
      {
        auto conjugate = vector;
        for (auto& core : conjugate.cores)
        {
          core = boba::get_conj(core);
        }
        const auto overlap = boba::inner_product(conjugate, result.eigenvectors[other]);
        pass_or_fail(check, std::abs(overlap), 1.0e-10);
      }
    }
    if (iterative)
    {
      pass_or_fail_bool(check, result.iterative_local_solves > 0 && result.local_iterations > 0);
    }
    return check;
  }

  // 2. Recover the full small operator and all returned states for independent
  // checks. Dense matrix columns use the same physical-mode flattening as the
  // decompressed TTs, allowing direct matrix residual and Gram-matrix comparisons.
  const auto matrix = a.decompress();
  boba::HermitianEigen<boba::host_space, data_t> reference;
  reference(matrix);
  matrix_t vectors({matrix.rows(), states});
  const auto values = result.eigenvalues.const_view();
  const auto residuals = result.residuals.const_view();
  for (size_t state = 0; state < states; ++state)
  {
    const auto tensor = result.eigenvectors[state].decompress();
    const auto vector = boba::reshape_to_matrix(tensor, {tensor.size(), 1});
    vectors.replace_submatrix({0, vectors.rows()}, {state, state + 1}, vector);
    std::cout << "state " << state << ", eigenvalue "
              << values(state)
              << ", residual " << residuals(state)
              << ", ranks " << result.eigenvectors[state].ranks_string() << '\n';
    for (size_t d = 0; d < dimension + 1; ++d)
    {
      // Rank limits apply even if convergence was not reached. Include boundary
      // ranks here as well as internal bonds when checking the returned ordinary TTs.
      pass_or_fail_bool(check, result.eigenvectors[state].ranks(d) <= solver.max_allowed_ranks);
    }
  }

  // 3. Mutual orthogonality is required even when a deliberately capped solve fails.
  // It also prevents a block solve from passing by returning the same low state twice.
  matrix_t identity({states, states});
  identity.set_to_identity_matrix();
  pass_or_fail(check, boba::norm_frobenius(vectors.conjugate_transpose() * vectors - identity), 1.0e-10);
  if (capped)
  {
    // The coupled fixture needs more than rank one. One forward pass with that cap
    // should return approximations and converged=false, rather than a false success.
    pass_or_fail_bool(check, !result.converged && result.sweeps == 1);
  }
  else
  {
    // Convergence is checked three ways: the reported flag, the desired lowest
    // eigenvalues, and a fresh dense residual. Residual accuracy alone would also
    // accept exact higher eigenstates, hence the separate eigenvalue comparison.
    pass_or_fail_bool(check, result.converged);
    pass_or_fail(check, boba::norm_frobenius(result.eigenvalues - reference.eigenvalues.get_subvector({0, states})), 1.0e-7);
    matrix_t scaled;
    boba::apply_as_diagonal_right(result.eigenvalues, vectors, scaled);
    pass_or_fail(check, boba::norm_frobenius(matrix * vectors - scaled), 5.0e-7);
    if (!coupled)
    {
      // 4. For the uncoupled operator, also use an analytic oracle independent of
      // the dense eigensolver: lambda_k(L)=2-2*cos(pi*k/(n+1)), k=1,...,n.
      // Enumerate sums of these 1D values, with mode weights and the -10 shift,
      // then sort; tensor-product enumeration is not generally spectral order.
      std::vector<double> analytic;
      const boba::Multiindexer<dimension> modes(boba::filled_array<dimension>(points));
      for (size_t mode = 0; mode < modes.size(); ++mode)
      {
        const auto indices = modes.multiindex(mode);
        double value = -10.0;
        for (size_t d = 0; d < dimension; ++d)
        {
          const double weight = mode_weight(d, degenerate, clustered);
          value += weight * (2.0 - 2.0 * std::cos(boba::pi * static_cast<double>(indices[d] + 1) / static_cast<double>(points + 1)));
        }
        analytic.push_back(value);
      }
      std::sort(analytic.begin(), analytic.end());
      for (size_t state = 0; state < states; ++state)
      {
        pass_or_fail(check, values(state) - analytic[state], 1.0e-7);
      }
    }

    // 5. Compare invariant subspaces for the cases with a well-defined spectral cut.
    if (states == 1 || !degenerate || states == dimension + 1)
    {
      // Compare subspace projectors, since signs, phases, and bases in repeated
      // eigenspaces are arbitrary. In the uncoupled equal-weight fixture the ground
      // state is simple and the first excited level has multiplicity dimension.
      // Thus states=dimension+1 includes that entire cluster; intermediate block
      // sizes have no unique reference projector. This condition encodes that known
      // fixture structure rather than detecting arbitrary spectral clusters.
      const auto exact = reference.eigenvectors.get_submatrix({0, matrix.rows()}, {0, states});
      const auto reference_values = reference.eigenvalues.const_view();
      const double gap = states < matrix.rows() ? reference_values(states) - reference_values(states - 1) : 1.0;
      const double residual = boba::norm_frobenius(matrix * vectors - scaled);
      // Subspace sensitivity grows as the gap at the selected spectral cut shrinks.
      const double projector_tolerance = std::max(2.0e-6, 4.0 * residual / std::max(gap, 1.0e-14));
      pass_or_fail(check, boba::norm_frobenius(vectors * vectors.conjugate_transpose() - exact * exact.conjugate_transpose()), projector_tolerance);
    }
    if (iterative && dimension > 1)
    {
      // Some boundary problems still fall back to dense solves. Require at least
      // one actual iterative solve so an --iterative CI case cannot miss that path.
      pass_or_fail_bool(check, result.iterative_local_solves > 0);
    }
  }
  std::cout << "dense local solves " << result.dense_local_solves
            << ", iterative local solves " << result.iterative_local_solves
            << ", unconverged local solves " << result.unconverged_local_solves << '\n';
  return check;
}

/**
 * @brief Exercise sweep transitions and solver contracts not covered by a random start.
 * These fixtures check rank-one stagnation/enrichment, restarting from a converged TT,
 * backward block transfers after incomplete local solves, and invalid-input rejection.
 */
template <typename operator_t>
bool run_edge_cases(const operator_t& a, const std::string& format, size_t dense_core_size)
{
  bool check = true;
  std::mt19937 generator(732);
  boba::TensorTrain<3, boba::host_space, double> initial(a.core_cols());
  initial.fill_with(1.0);
  boba::TensorTrainDMRGEigensolver<double> solver;
  solver.sites_per_step = 1;
  solver.max_dense_operator_core_size = dense_core_size;
  solver.max_direct_solve_size = 10000;
  solver.max_sweeps = 5;

  // One-site scalar sweeps cannot grow a rank-one start; enrichment unlocks the
  // missing directions, and the converged TT should then support an immediate restart.
  // The all-ones initial TT is separable, while the coupled operator's low state
  // is not. This makes failure without enrichment a representational limitation,
  // not merely an unlucky initial residual or a short local eigensolve.
  const auto stagnant = solver.solve(a, initial, generator);
  pass_or_fail_bool(check, !stagnant.converged);
  pass_or_fail_bool(check, stagnant.eigenvectors[0].ranks(1) == 1 && stagnant.eigenvectors[0].ranks(2) == 1);
  solver.kickrank = 2;
  const auto enriched = solver.solve(a, initial, generator);
  pass_or_fail_bool(check, enriched.converged);
  solver.kickrank = 0;

  // The enriched solution supplies sufficient shared bases. Turning enrichment
  // back off checks that a useful caller-provided TT is preserved as a starting frame.
  const auto restarted = solver.solve(a, enriched.eigenvectors[0], generator);
  pass_or_fail_bool(check, restarted.converged && restarted.sweeps == 1);

  // Accurate dense solves can converge on the first forward pass of this small
  // problem, never exercising backward index permutations. Limit each local LOBPCG
  // solve to five updates and enable residual-based truncation, then require both
  // an incomplete local solve and multiple sweeps. This forces the state index to
  // travel in both directions and exercises reconstruction of truncated trial blocks.
  const auto coupled = make_hamiltonian<4, double>(4, true, false);
  auto block_solver = solver;
  block_solver.sites_per_step = 2;
  block_solver.number_eigenpairs = 3;
  block_solver.max_direct_solve_size = 0;
  block_solver.local_max_iterations = 5;
  block_solver.max_sweeps = 30;
  block_solver.residual_truncation = true;
  const auto block = with_operator_format(coupled, format, [&](const auto& op)
  {
    return block_solver.solve(op, generator);
  });
  pass_or_fail_bool(check, block.converged && block.sweeps > 1);
  pass_or_fail_bool(check, block.unconverged_local_solves > 0);
  boba::HermitianEigen<boba::host_space, double> reference;
  reference(coupled.decompress());
  pass_or_fail(check, boba::norm_frobenius(block.eigenvalues - reference.eigenvalues.get_subvector({0, 3})), 1.0e-7);

  // Invalid-input cases each start from a valid solver copy so one rejected option
  // cannot mask another. The 4^3 problem has only 64 independent states, and a zero
  // initial TT supplies no direction to normalize. Rectangular physical modes do
  // not define the Hermitian local problems expected by this solver.
  auto rejects = [&](auto operation)
  {
    bool rejected = false;
    try
    {
      operation();
    }
    catch (const std::invalid_argument&)
    {
      rejected = true;
    }
    pass_or_fail_bool(check, rejected);
  };
  auto invalid = solver;
  invalid.number_eigenpairs = 0;
  rejects([&]()
  {
    invalid.solve(a, generator);
  });
  invalid = solver;
  invalid.sites_per_step = 3;
  rejects([&]()
  {
    invalid.solve(a, generator);
  });
  invalid = solver;
  invalid.number_eigenpairs = 65;
  rejects([&]()
  {
    invalid.solve(a, generator);
  });
  invalid = solver;
  invalid.convergence_tolerance = std::numeric_limits<double>::quiet_NaN();
  rejects([&]()
  {
    invalid.solve(a, generator);
  });
  initial.fill_with_zeros();
  rejects([&]()
  {
    solver.solve(a, initial, generator);
  });
  auto rectangular = a;
  using operator_core_t = std::remove_cvref_t<decltype(a.cores[0])>;
  rectangular.cores[0] = operator_core_t({1, 4, 3, a.cores[0].sizes(3)});
  rejects([&]()
  {
    solver.solve(rectangular, generator);
  });
  if constexpr (boba::IsSparseCoreType<operator_core_t>)
  {
    // An empty interior sparse core makes the whole operator zero. Keep its
    // nonunit bond extents to exercise empty contractions and TT certification.
    auto zero = a;
    zero.cores[1] = operator_core_t(a.cores[1].sizes());
    auto zero_solver = solver;
    zero_solver.number_eigenpairs = 3;
    for (const size_t width : {size_t(1), size_t(2)})
    {
      zero_solver.sites_per_step = width;
      for (const size_t direct_size : {size_t(0), size_t(10000)})
      {
        zero_solver.max_direct_solve_size = direct_size;
        const auto zero_result = zero_solver.solve(zero, generator);
        pass_or_fail_bool(check, zero_result.converged);
        pass_or_fail(check, boba::norm_frobenius(zero_result.eigenvalues), 1.0e-12);
        pass_or_fail(check, boba::norm_frobenius(zero_result.residuals), 1.0e-12);
      }
    }

    auto disconnected = a;
    disconnected.cores[1] = operator_core_t({1, 4, 4, a.cores[1].sizes(3)});
    rejects([&]()
    {
      solver.solve(disconnected, generator);
    });
    boba::HermitianEigen<boba::host_space, double> dense_reference;
    dense_reference(make_hamiltonian<3, double>(4, true, false).decompress());
    const auto enriched_values = enriched.eigenvalues.const_view();
    const auto reference_values = dense_reference.eigenvalues.const_view();
    pass_or_fail(check, enriched_values(0) - reference_values(0), 1.0e-8);

    // Reusing the solver with a scaled operator must scale its ground eigenvalue.
    const auto changed = with_operator_format(2.0 * make_hamiltonian<3, double>(4, true, false), format, [&](const auto& op)
    {
      return solver.solve(op, enriched.eigenvectors[0], generator);
    });
    pass_or_fail_bool(check, changed.converged);
    const auto changed_values = changed.eigenvalues.const_view();
    pass_or_fail(check, changed_values(0) - 2.0 * enriched_values(0), 1.0e-8);
  }
  return check;
}

/** @brief Nonseparable eigenvectors and a near-zero cluster from a prescribed spectrum. */
template <typename data_t>
bool run_prescribed_spectrum(size_t sites, bool iterative, bool residual_truncation, const std::string& format, size_t dense_core_size)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  bool check = true;
  constexpr size_t n = 60, states = 3;
  std::mt19937 generator(9182);
  auto random = boba::detail::random_normal_matrix<data_t>(n, n, generator);
  boba::QR<boba::host_space, data_t> qr;
  qr(random);
  boba::Vector<boba::host_space, double> spectrum({n});
  auto spectrum_view = spectrum.view();
  boba::loop<boba::host_space, 1>(n, [=](boba::index_t j)
  {
    spectrum_view(j) = j < states ? (static_cast<double>(j) - 1.0) * 1.0e-5 : static_cast<double>(j) - 2.0;
  });
  matrix_t scaled;
  boba::apply_as_diagonal_right(spectrum, qr.Q, scaled);
  const auto matrix = scaled * qr.Q.conjugate_transpose();
  boba::TensorTrainMatrix<3, boba::host_space, data_t> a({3, 4, 5}, {3, 4, 5});
  a.svd_tolerance_relative = 1.0e-14;
  a.svd_tolerance_absolute = 1.0e-14;
  auto tensor = boba::reshape_from_matrix<6>(matrix, {3, 4, 5, 3, 4, 5});
  boba::permute(tensor, {0, 3, 1, 4, 2, 5});
  boba::TensorTrain<3, boba::host_space, data_t> operator_train({9, 16, 25});
  auto remainder = boba::reshape_to_matrix(tensor, {9, 400});
  size_t rank = 1;
  for (size_t d = 0; d < 2; ++d)
  {
    const size_t rows = rank * operator_train.sizes(d);
    remainder.reshape({rows, remainder.size() / rows});
    boba::SVD<boba::host_space, data_t> svd;
    svd.svd_type = boba::SVD<boba::host_space, data_t>::svd_types::economical;
    svd.tolerance_relative = 0;
    svd.tolerance_absolute = 0;
    svd(remainder);
    const size_t next_rank = svd.S.size();
    operator_train.cores[d] = boba::reshape_from_matrix<3>(svd.U, {rank, operator_train.sizes(d), next_rank});
    remainder = svd.V.conjugate_transpose();
    boba::apply_as_diagonal_left_in_place(svd.S, remainder);
    rank = next_rank;
  }
  operator_train.cores[2] = boba::reshape_from_matrix<3>(remainder, {rank, 25, 1});
  a.reshape_from_tt(operator_train);
  pass_or_fail(check, boba::norm_frobenius(a.decompress() - matrix), 1.0e-10);
  boba::TensorTrainDMRGEigensolver<data_t> solver;
  solver.number_eigenpairs = states;
  solver.sites_per_step = sites;
  solver.max_dense_operator_core_size = dense_core_size;
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.local_max_iterations = 300;
  solver.max_sweeps = 40;
  solver.max_allowed_ranks = 32;
  solver.convergence_tolerance = 1.0e-9;
  solver.truncation_tolerance = 1.0e-13;
  solver.residual_truncation = residual_truncation;
  const auto result = with_operator_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });
  matrix_t vectors({n, states});
  for (size_t state = 0; state < states; ++state)
  {
    const auto state_tensor = result.eigenvectors[state].decompress();
    vectors.replace_submatrix({0, n}, {state, state + 1}, boba::reshape_to_matrix(state_tensor, {n, 1}));
  }
  pass_or_fail_bool(check, result.converged);
  pass_or_fail(check, boba::norm_frobenius(result.eigenvalues - spectrum.get_subvector({0, states})), 1.0e-9);
  boba::apply_as_diagonal_right(result.eigenvalues, vectors, scaled);
  pass_or_fail(check, boba::norm_frobenius(matrix * vectors - scaled), 2.0e-9);
  matrix_t identity({states, states});
  identity.set_to_identity_matrix();
  pass_or_fail(check, boba::norm_frobenius(vectors.conjugate_transpose() * vectors - identity), 1.0e-10);
  const auto exact = qr.Q.get_submatrix({0, n}, {0, states});
  pass_or_fail(check, boba::norm_frobenius(vectors * vectors.conjugate_transpose() - exact * exact.conjugate_transpose()), 1.0e-8);
  if (iterative)
  {
    pass_or_fail_bool(check, result.iterative_local_solves > 0);
  }
  return check;
}

/**
 * @brief Two interleaved entangled pairs with exact ground-state TT ranks (1,n,n^2,n,1).
 * H=2I-P_(0,2)-P_(1,3), where P projects onto sum_j |j,j>/sqrt(n).
 * The unique zero eigenvector is delta(i0,i2)*delta(i1,i3)/n; the next level is 1.
 * Every cut has equal nonzero Schmidt values: n at outer cuts, n^2 at the middle.
 */
bool run_known_rank(size_t n, size_t states, size_t sites, bool iterative,
                    bool residual_truncation, size_t kickrank, bool capped, size_t local_iterations, const std::string& format, size_t dense_core_size)
{
  using matrix_t = boba::Matrix<boba::host_space, double>;
  using operator_t = boba::TensorTrainMatrix<4, boba::host_space, double>;
  if (n < 2 || n > 8 || states == 0 || states > 2 * n * n - 1)
  {
    throw std::invalid_argument("Known-rank fixture requires 2 <= points <= 8 and states <= 2*points^2-1");
  }
  bool check = true;
  const auto sizes = boba::filled_array<4>(n);
  operator_t a(sizes, sizes);
  matrix_t identity({n, n});
  identity.set_to_identity_matrix();
  for (auto& core : a.cores)
  {
    core = boba::reshape_from_matrix<4>(identity, {1, n, n, 1});
  }
  a.cores[0] *= 2.0;
  for (size_t pair = 0; pair < 2; ++pair)
  {
    operator_t projector(sizes, sizes);
    for (size_t d = 0; d < 4; ++d)
    {
      const size_t left = d > pair && d <= pair + 2 ? n * n : 1;
      const size_t right = d >= pair && d < pair + 2 ? n * n : 1;
      projector.cores[d].resize({left, n, n, right});
      auto view = projector.cores[d].view();
      boba::loop<boba::host_space, 1>(view.size(), [=](boba::index_t idx)
      {
        const auto [l, row, col, r] = view.multiindex(idx);
        double value = 0.0;
        if (d == pair || d == pair + 2)
        {
          const size_t bond = d == pair ? r : l;
          if (row == bond % n && col == bond / n)
          {
            value = d == pair ? 1.0 / static_cast<double>(n) : 1.0;
          }
        }
        else if (row == col && l == r)
        {
          value = 1.0;
        }
        view(idx) = value;
      });
    }
    a -= projector;
  }
  boba::TensorTrainDMRGEigensolver<double> solver;
  solver.number_eigenpairs = states;
  solver.sites_per_step = sites;
  solver.max_dense_operator_core_size = dense_core_size;
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.max_allowed_ranks = capped ? n * n - 1 : n * n;
  solver.max_sweeps = capped ? 2 : 40;
  solver.kickrank = kickrank;
  solver.local_max_iterations = local_iterations;
  solver.convergence_tolerance = 1.0e-9;
  solver.truncation_tolerance = 1.0e-12;
  solver.residual_truncation = residual_truncation;
  std::mt19937 generator(6132);
  const auto result = with_operator_format(a, format, [&](const auto& op)
  {
    return solver.solve(op, generator);
  });
  const auto values = result.eigenvalues.const_view();
  matrix_t vectors({n * n * n * n, states});
  for (size_t state = 0; state < states; ++state)
  {
    const auto tensor = result.eigenvectors[state].decompress();
    const auto input = tensor.const_view();
    auto image = tensor;
    auto output = image.view();
    // Independent pair-projector action, without using the MPO contractions.
    boba::loop<boba::host_space, 1>(output.size(), [=](boba::index_t idx)
    {
      const auto [i0, i1, i2, i3] = output.multiindex(idx);
      double value = 2.0 * input(idx);
      for (size_t j = 0; j < n; ++j)
      {
        if (i0 == i2)
        {
          value -= input({j, i1, j, i3}) / static_cast<double>(n);
        }
        if (i1 == i3)
        {
          value -= input({i0, j, i2, j}) / static_cast<double>(n);
        }
      }
      output(idx) = value;
    });
    vectors.replace_submatrix({0, vectors.rows()}, {state, state + 1}, boba::reshape_to_matrix(tensor, {tensor.size(), 1}));
    if (!capped)
    {
      pass_or_fail(check, values(state) - (state == 0 ? 0.0 : 1.0), 1.0e-8);
      pass_or_fail(check, boba::norm_frobenius(image - values(state) * tensor), 1.0e-8);
    }
    if (state == 0 && !capped)
    {
      double overlap = 0.0;
      for (size_t i = 0; i < n; ++i)
      {
        for (size_t j = 0; j < n; ++j)
        {
          overlap += input({i, j, i, j}) / static_cast<double>(n);
        }
      }
      pass_or_fail(check, std::abs(overlap) - 1.0, 1.0e-10);
      size_t rows = 1;
      for (size_t cut = 1; cut < 4; ++cut)
      {
        rows *= n;
        const size_t expected_rank = cut == 2 ? n * n : n;
        auto unfolding = boba::reshape_to_matrix(tensor, {rows, tensor.size() / rows});
        boba::SVD<boba::host_space, double> svd;
        svd.svd_type = boba::SVD<boba::host_space, double>::svd_types::economical;
        svd.tolerance_relative = 0;
        svd.tolerance_absolute = 0;
        svd(unfolding);
        auto expected = svd.S;
        expected.fill_with(1.0 / std::sqrt(static_cast<double>(expected_rank)));
        pass_or_fail(check, boba::norm_frobenius(svd.S - expected), 1.0e-8);
        const auto singular = svd.S.const_view();
        size_t numerical_rank = 0;
        for (size_t j = 0; j < svd.S.size(); ++j)
        {
          if (singular(j) > 1.0e-7)
          {
            ++numerical_rank;
          }
        }
        std::cout << "ground cut " << cut << ", expected rank " << expected_rank
                  << ", numerical rank " << numerical_rank << '\n';
        pass_or_fail_bool(check, numerical_rank == expected_rank);
        pass_or_fail_bool(check, result.eigenvectors[0].ranks(cut) >= expected_rank);
      }
    }
  }
  matrix_t gram_identity({states, states});
  gram_identity.set_to_identity_matrix();
  pass_or_fail(check, boba::norm_frobenius(vectors.conjugate_transpose() * vectors - gram_identity), 1.0e-10);
  if (capped)
  {
    // H >= I-|ground><ground|, and a rank-(n^2-1) cut loses at least 1/n^2 fidelity.
    pass_or_fail_bool(check, !result.converged);
    pass_or_fail_bool(check, values(0) >= 1.0 / static_cast<double>(n * n) - 1.0e-8);
    for (const auto& vector : result.eigenvectors)
    {
      pass_or_fail_bool(check, vector.ranks(2) <= solver.max_allowed_ranks);
    }
  }
  else
  {
    pass_or_fail_bool(check, result.converged);
    if (format != "dense")
    {
      auto restart_solver = solver;
      restart_solver.number_eigenpairs = 1;
      restart_solver.kickrank = 0;
      const auto restarted = with_operator_format(a, format, [&](const auto& op)
      {
        return restart_solver.solve(op, result.eigenvectors[0], generator);
      });
      pass_or_fail_bool(check, restarted.converged && restarted.sweeps == 1);
      pass_or_fail(check, boba::norm_frobenius(restarted.eigenvalues), 1.0e-8);
    }
    if (iterative)
    {
      pass_or_fail_bool(check, result.iterative_local_solves > 0);
    }
  }
  return check;
}

int main(int argc, char** argv)
{
  // The CLI selects both a demonstration and a CI fixture. Keep the state count
  // separate from sweep width so all scalar/block and one-/two-site combinations
  // exercise the same public solver interface.
  size_t states = 1, sites = 2, dimension = 3, kickrank = 0, points = 4, local_iterations = 200, direct_size = 10000;
  size_t dense_core_size = size_t(8) * 1024 * 1024;
  double coupling = 0.35;
  std::string format = "dense";
  bool clustered = false, tt_reference = false, prescribed_spectrum = false, known_rank = false;
  bool iterative = false, coupled = false, degenerate = false, complex_data = false;
  bool residual_truncation = false, capped = false, verbose = false, edge_cases = false;
  boba::argparser args(argc, argv);
  args.add_optional_argument(states, "-b", "--states", "Number of lowest eigenpairs");
  args.add_optional_argument(sites, "-s", "--sites", "One or two updated sites");
  args.add_optional_argument(dimension, "-d", "--dimension", "Tensor dimension (1, 3, or 4; dimension 4 is real)");
  args.add_optional_argument(kickrank, "-k", "--kickrank", "Random rank enrichment");
  args.add_optional_argument(iterative, "-i", "--iterative", "Use LOBPCG when the local space permits");
  args.add_optional_argument(coupled, "-c", "--coupled", "Add nonseparable interactions");
  args.add_optional_argument(degenerate, "-g", "--degenerate", "Equal mode weights give repeated eigenvalues");
  args.add_optional_argument(complex_data, "-z", "--complex", "Complex Hermitian operator");
  args.add_optional_argument(residual_truncation, "-r", "--residual_truncation", "Residual-based SVD truncation");
  args.add_optional_argument(capped, "-q", "--capped", "Verify non-convergence with rank one and one sweep");
  args.add_optional_argument(verbose, "-v", "--verbose", "Print sweep diagnostics");
  args.add_optional_argument(edge_cases, "", "--edge_cases", "Check initial states and invalid inputs");
  args.add_optional_argument(points, "", "--points", "Physical points per mode");
  args.add_optional_argument(coupling, "", "--coupling", "Strength of adjacent diagonal interactions");
  args.add_optional_argument(clustered, "", "--clustered", "Split the first excited cluster by small unequal weights");
  args.add_optional_argument(tt_reference, "", "--tt_reference", "Use analytic eigenvalues and TT residuals without decompression (uncoupled)");
  args.add_optional_argument(local_iterations, "", "--local_iterations", "Local LOBPCG iteration budget");
  args.add_optional_argument(direct_size, "", "--direct_size", "Dense local dimension threshold");
  args.add_optional_argument(prescribed_spectrum, "", "--prescribed_spectrum", "Random eigenvectors, unequal mode sizes, and three clustered near-zero eigenvalues");
  args.add_optional_argument(known_rank, "", "--known_rank", "Interleaved entangled pairs with exact ground TT ranks (1,n,n^2,n,1), real scalars");
  args.add_optional_argument(format, "", "--operator_format", "TT operator storage: dense, coo, or bcoo");
  args.add_optional_argument(dense_core_size, "", "--dense_core_size", "Maximum entries in a temporary dense operator core; zero uses sparse column batches");
  args.parse_check();
  boba::init();
  bool check = false;
  try
  {
    // TT dimension is a template parameter, so dispatch only to explicitly compiled
    // cases. One mode exercises the no-bond boundary case; three/four modes exercise
    // internal transfers. The four-mode instantiation here covers real scalars only.
    if (known_rank)
    {
      if (complex_data)
      {
        throw std::invalid_argument("Known-rank fixture currently uses real scalars");
      }
      check = run_known_rank(points, states, sites, iterative, residual_truncation, kickrank, capped, local_iterations, format, dense_core_size);
    }
    else if (prescribed_spectrum)
    {
      check = complex_data ? run_prescribed_spectrum<std::complex<double>>(sites, iterative, residual_truncation, format, dense_core_size)
                           : run_prescribed_spectrum<double>(sites, iterative, residual_truncation, format, dense_core_size);
    }
    else if (edge_cases)
    {
      check = with_operator_format(make_hamiltonian<3, double>(4, true, false), format, [&](const auto& op)
      {
        return run_edge_cases(op, format, dense_core_size);
      });
    }
    else if (dimension == 1)
    {
      check = complex_data
                ? run_example<1, std::complex<double>>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose, points, coupling, clustered, tt_reference, local_iterations, direct_size, format, dense_core_size)
                : run_example<1, double>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose, points, coupling, clustered, tt_reference, local_iterations, direct_size, format, dense_core_size);
    }
    else if (dimension == 3)
    {
      check = complex_data
                ? run_example<3, std::complex<double>>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose, points, coupling, clustered, tt_reference, local_iterations, direct_size, format, dense_core_size)
                : run_example<3, double>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose, points, coupling, clustered, tt_reference, local_iterations, direct_size, format, dense_core_size);
    }
    else if (dimension == 4 && !complex_data)
    {
      check = run_example<4, double>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose, points, coupling, clustered, tt_reference, local_iterations, direct_size, format, dense_core_size);
    }
    else
    {
      throw std::invalid_argument("Example supports dimensions 1 and 3, and real dimension 4");
    }
  }
  catch (const std::exception& error)
  {
    // Convert a failed demonstration to the usual test exit status while still
    // reaching finalize() for BoBa runtime cleanup.
    std::cerr << error.what() << '\n';
  }
  boba::finalize();
  return final_check(check);
}
