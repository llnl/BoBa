// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "common.hpp"

/**
 * @brief Test dense and iterative Hermitian eigensolvers against a prescribed spectrum.
 * The same fixtures run with real and complex scalars. Matrix actions are supplied
 * through the public callbacks, and residuals/projectors are formed from returned
 * vectors so a successful status flag alone cannot make a test pass.
 */
template <typename data_t>
bool run_tests()
{
  using matrix_t = boba::Matrix<boba::host_space, data_t>;
  bool check = true;

  // 1. Build an independent spectral reference A=Q*diag(lambda)*Q^H.
  // The spectrum begins [-4,-4,-2,-1,0,...]; negative values distinguish the
  // algebraically smallest target from the eigenvalue nearest zero. The repeated
  // ground state exercises block independence and nonunique eigenvector bases.
  // A random orthogonal/unitary Q prevents a diagonal fixture from making the
  // iterative problem trivial, while preserving an exactly known target subspace.
  std::mt19937 generator(341);
  constexpr size_t n = 60;
  auto random = boba::detail::random_normal_matrix<data_t>(n, n, generator);
  boba::QR<boba::host_space, data_t> qr;
  qr(random);
  const auto& rotation = qr.Q;
  boba::Vector<boba::host_space, double> spectrum({n});
  auto spectrum_view = spectrum.view();
  boba::loop<boba::host_space, 1>(n, [=](boba::index_t j)
  {
    spectrum_view(j) = j < 2 ? -4.0 : static_cast<double>(j) - 4.0;
  });
  matrix_t scaled;
  boba::apply_as_diagonal_right(spectrum, rotation, scaled);
  const auto a = scaled * rotation.conjugate_transpose();
  auto apply = [&](const matrix_t& x)
  {
    return a * x;
  };

  // 2. Verify the dense backend against the prescribed spectrum before using it
  // as a reference for the small fallback case below. Check eigenvalues, residual,
  // and orthogonality separately: repeated columns could have small residuals but
  // would not constitute the requested orthonormal eigendecomposition.
  boba::HermitianEigen<boba::host_space, data_t> eig;
  eig(a);
  matrix_t identity({n, n});
  identity.set_to_identity_matrix();
  boba::apply_as_diagonal_right(eig.eigenvalues, eig.eigenvectors, scaled);
  pass_or_fail(check, boba::norm_frobenius(eig.eigenvalues - spectrum), 1.0e-10);
  pass_or_fail(check, boba::norm_frobenius(a * eig.eigenvectors - scaled), 1.0e-10);
  pass_or_fail(check, boba::norm_frobenius(eig.eigenvectors.conjugate_transpose() * eig.eigenvectors - identity), 1.0e-10);

  // 3. Exercise true iterations for b=1 and b=3. With n=60, both cases are above
  // the n<5*b fallback threshold; assert the reported path as well as accuracy.
  // The external absolute residual/eigenvalue tolerances include accumulated
  // floating-point error and are distinct from the solver's per-state relative test.
  for (const size_t states : {1_z, 3_z})
  {
    const auto initial = boba::detail::random_normal_matrix<data_t>(n, states, generator);
    boba::LOBPCG<data_t> solver;
    solver.max_iterations = 250;
    solver.tolerance_relative = 1.0e-10;
    const auto result = solver.solve(apply, initial);
    const auto& x = result.eigenvectors;
    identity.resize({states, states});
    identity.set_to_identity_matrix();
    boba::apply_as_diagonal_right(result.eigenvalues, x, scaled);
    pass_or_fail_bool(check, result.converged);
    pass_or_fail_bool(check, !result.used_dense_fallback);
    pass_or_fail(check, boba::norm_frobenius(result.eigenvalues - spectrum.get_subvector({0, states})), 1.0e-8);
    pass_or_fail(check, boba::norm_frobenius(x.conjugate_transpose() * x - identity), 1.0e-10);
    pass_or_fail(check, boba::norm_frobenius(a * x - scaled), 1.0e-8);
    if (states == 3)
    {
      // All of the double ground eigenvalue and the next eigenvalue are included.
      // Their projector is unique even though a returned basis may rotate or change
      // phase. For b=1, any direction in the two-dimensional ground space is valid,
      // so comparing with a particular column of Q would reject correct solutions.
      const auto reference = rotation.get_submatrix({0, n}, {0, states});
      pass_or_fail(check, boba::norm_frobenius(x * x.conjugate_transpose() - reference * reference.conjugate_transpose()), 1.0e-8);
    }

    // A zero iteration budget still performs Ritz evaluation, but must report the
    // random initial span as unconverged. Conversely, exact columns of Q should
    // pass before any search-space update even when a positive budget is available.
    solver.max_iterations = 0;
    const auto unfinished = solver.solve(apply, initial);
    pass_or_fail_bool(check, !unfinished.converged && unfinished.iterations == 0);
    solver.max_iterations = 10;
    const auto exact_initial = rotation.get_submatrix({0, n}, {0, states});
    const auto exact = solver.solve(apply, exact_initial);
    pass_or_fail_bool(check, exact.converged && exact.iterations == 0);
  }

  // 4. Exercise the optional preconditioner on the same indefinite A.
  // min(lambda)=-4, so A+5*I is positive definite and its inverse satisfies the
  // preconditioner contract. Constructing that inverse from the known spectrum
  // isolates callback/algorithm correctness from approximation quality of a real
  // application preconditioner. The operator whose eigenpairs we seek is still A.
  const auto initial = boba::detail::random_normal_matrix<data_t>(n, 3, generator);
  auto inverse_spectrum = spectrum;
  auto inverse_view = inverse_spectrum.view();
  boba::loop<boba::host_space, 1>(n, [=](boba::index_t j)
  {
    inverse_view(j) = 1.0 / (spectrum_view(j) + 5.0);
  });
  boba::apply_as_diagonal_right(inverse_spectrum, rotation, scaled);
  const auto inverse = scaled * rotation.conjugate_transpose();
  auto precondition = [&](const matrix_t& x)
  {
    return inverse * x;
  };
  boba::LOBPCG<data_t> solver;
  solver.tolerance_relative = 1.0e-10;
  const auto preconditioned = solver.solve(apply, initial, precondition);
  pass_or_fail_bool(check, preconditioned.converged);
  pass_or_fail(check, boba::norm_frobenius(preconditioned.eigenvalues - spectrum.get_subvector({0, 3})), 1.0e-8);

  // 5. Restrict to a 6-by-6 principal submatrix and request b=3, forcing n<5*b.
  // A principal submatrix of the rotated A generally does not have the first six
  // entries of the prescribed spectrum, so solve that submatrix for the reference.
  // Both the fallback flag and the leading eigenvalues must agree.
  const auto small = a.get_submatrix({0, 6}, {0, 6});
  auto small_apply = [&](const matrix_t& x)
  {
    return small * x;
  };
  const auto small_initial = boba::detail::random_normal_matrix<data_t>(6, 3, generator);
  const auto small_result = solver.solve(small_apply, small_initial);
  eig(small);
  pass_or_fail_bool(check, small_result.converged && small_result.used_dense_fallback);
  pass_or_fail(check, boba::norm_frobenius(small_result.eigenvalues - eig.eigenvalues.get_subvector({0, 3})), 1.0e-10);

  // 6. Check input contracts. Duplicating an initial column leaves fewer independent
  // states than requested; silently dropping a state would change the problem.
  // Empty, rectangular, and NaN-filled dense inputs must be rejected before Eigen
  // is asked to factor them. Only invalid_argument counts as the expected rejection.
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
  auto deficient = initial;
  deficient.replace_submatrix({0, n}, {1, 2}, initial.extract_columns(0));
  rejects([&]()
  {
    solver.solve(apply, deficient);
  });
  rejects([&]()
  {
    eig(matrix_t({0, 0}));
  });
  rejects([&]()
  {
    eig(matrix_t({2, 3}));
  });
  auto nonfinite = small;
  nonfinite.fill_with(data_t(std::numeric_limits<double>::quiet_NaN()));
  rejects([&]()
  {
    eig(nonfinite);
  });
  return check;
}

int main()
{
  boba::init();

  // The complex instantiation exercises conjugate projections and real eigenvalue
  // storage. Run it even if the real case fails, then combine both reports.
  bool check = run_tests<double>();
  check = run_tests<std::complex<double>>() && check;
  boba::finalize();
  return final_check(check);
}
