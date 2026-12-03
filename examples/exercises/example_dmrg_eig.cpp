// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "../tests/common.hpp"

/**
 * @brief Build a small Hermitian Hamiltonian as a sum of rank-one TT operators.
 * With L=tridiag(-1,2,-1), D=diag(j-(n-1)/2), and identities on other modes,
 * H = sum_d w_d*L_d - 10*I + 0.35*sum_d D_d*D_(d+1).
 * The last sum is present only for coupled=true. Weights are 1+0.3*d, or all
 * one for degenerate=true. There is no mesh-spacing factor in this test stencil.
 * For complex scalars the off-diagonals acquire conjugate phases; the spectrum
 * is preserved while the eigenvectors require complex arithmetic.
 */
template <size_t dimension, typename data_t>
boba::TensorTrainMatrix<dimension, boba::host_space, data_t> make_hamiltonian(
  size_t n, bool coupled, bool degenerate)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  const auto sizes = boba::filled_array<dimension>(n);
  boba::TensorTrainMatrix<dimension, boba::host_space, data_t> a(sizes, sizes);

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

  // Sum rank-one operator products, with term indices organized as follows:
  //   [0,dimension)        one weighted Laplacian per physical mode;

  //   dimension           the -10*I shift, making low eigenvalues negative;

  //   dimension+1 onward  one D_d*D_(d+1) interaction per adjacent pair.
  // Equal weights give repeated levels in the uncoupled Kronecker sum. Coupling
  // makes the eigenvectors nonseparable, requiring the TT solver to adapt its bases.
  for (size_t term = 0; term < dimension + 1 + (coupled ? dimension - 1 : 0); ++term)
  {
    boba::TensorTrainMatrix<dimension, boba::host_space, data_t> product(sizes, sizes);
    for (size_t d = 0; d < dimension; ++d)
    {
      auto factor = identity;
      if (term < dimension && d == term)
      {
        factor = data_t(degenerate ? 1.0 : 1.0 + 0.3 * static_cast<double>(d)) * laplacian;
      }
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
          factor *= data_t(0.35);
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
 * Four points per mode keep dense reference calculations affordable for the explicit
 * dimensions instantiated in main. Decompression is for validation only; the solver
 * receives the TT operator throughout. capped=true is a deliberate failure-to-converge
 * case, so that path checks the returned status and structural invariants instead.
 */
template <size_t dimension, typename data_t>
bool run_example(size_t states, size_t sites, bool iterative, bool coupled, bool degenerate, bool residual_truncation, size_t kickrank, bool capped, bool verbose)
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  bool check = true;

  // 1. Configure the solve. states controls the number of simultaneous eigenvectors;

  // sites controls the local optimization width. They are independent choices.
  const auto a = make_hamiltonian<dimension, data_t>(4, coupled, degenerate);
  std::mt19937 generator(7891);
  boba::TensorTrainDMRGEigen<data_t> solver;
  solver.number_eigenpairs = states;
  solver.sites_per_step = sites;

  // A zero dense-size threshold requests LOBPCG, but local dimensions below 5*states
  // still use the solver's mandatory dense fallback. The default large threshold
  // makes all local solves dense for these small demonstration problems.
  solver.max_direct_solve_size = iterative ? 0 : 10000;
  solver.max_sweeps = capped ? 1 : 30;
  solver.max_allowed_ranks = capped ? 1 : 32;
  solver.kickrank = kickrank;
  solver.local_max_iterations = 200;
  solver.convergence_tolerance = 1.0e-8;

  // Keep compression tighter than the requested residual so ordinary success cases
  // test the eigensolver without an intentionally restrictive truncation budget.
  solver.truncation_tolerance = 1.0e-11;
  solver.residual_truncation = residual_truncation;
  solver.verbose = verbose;
  const auto result = solver.solve(a, generator);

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
      const boba::Multiindexer<dimension> modes(boba::filled_array<dimension>(4_z));
      for (size_t mode = 0; mode < modes.size(); ++mode)
      {
        const auto indices = modes.multiindex(mode);
        double value = -10.0;
        for (size_t d = 0; d < dimension; ++d)
        {
          const double weight = degenerate ? 1.0 : 1.0 + 0.3 * static_cast<double>(d);
          value += weight * (2.0 - 2.0 * std::cos(boba::pi * static_cast<double>(indices[d] + 1) / 5.0));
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
      pass_or_fail(check, boba::norm_frobenius(vectors * vectors.conjugate_transpose() - exact * exact.conjugate_transpose()), 2.0e-6);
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
bool run_edge_cases()
{
  bool check = true;
  const auto a = make_hamiltonian<3, double>(4, true, false);
  std::mt19937 generator(732);
  boba::TensorTrain<3, boba::host_space, double> initial(a.core_cols());
  initial.fill_with(1.0);
  boba::TensorTrainDMRGEigen<double> solver;
  solver.sites_per_step = 1;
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
  const auto block = block_solver.solve(coupled, generator);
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
  rectangular.cores[0].resize({1, 4, 3, a.cores[0].sizes(3)});
  rejects([&]()
  {
    solver.solve(rectangular, generator);
  });
  return check;
}

int main(int argc, char** argv)
{
  // The CLI selects both a demonstration and a CI fixture. Keep the state count
  // separate from sweep width so all scalar/block and one-/two-site combinations
  // exercise the same public solver interface.
  size_t states = 1, sites = 2, dimension = 3, kickrank = 0;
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
  args.parse_check();
  boba::init();
  bool check = false;
  try
  {
    // TT dimension is a template parameter, so dispatch only to explicitly compiled
    // cases. One mode exercises the no-bond boundary case; three/four modes exercise
    // internal transfers. The four-mode instantiation here covers real scalars only.
    if (edge_cases)
    {
      check = run_edge_cases();
    }
    else if (dimension == 1)
    {
      check = complex_data
                ? run_example<1, std::complex<double>>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose)
                : run_example<1, double>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose);
    }
    else if (dimension == 3)
    {
      check = complex_data
                ? run_example<3, std::complex<double>>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose)
                : run_example<3, double>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose);
    }
    else if (dimension == 4 && !complex_data)
    {
      check = run_example<4, double>(states, sites, iterative, coupled, degenerate, residual_truncation, kickrank, capped, verbose);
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
