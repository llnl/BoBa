// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

namespace boba
{

/**
 * \brief Tensor-train matrix types supported by the AMEn solver.
 */
template <typename tensor_train_operator_t, size_t dimension, execution_space space, typename data_t>
concept TensorTrainOperatorType =
  std::same_as<
    std::remove_cvref_t<tensor_train_operator_t>, TensorTrainMatrix<dimension, space, data_t>> or
  is_sparse_tensor_train_matrix<std::remove_cvref_t<tensor_train_operator_t>, dimension, space, data_t>::value;

template <typename data_t>
struct TensorTrainAMEN
{
  /*
    This class is a reimplements Oseledets' amen_solve2 using the BoBa framework
    See https://github.com/oseledets/TT-Toolbox/blob/master/solve/amen_solve2.m
  */

  data_t convergence_tolerance = 1.0e-10;
  index_t kickrank = 4;
  data_t resid_damp = 2.0;
  int max_direct_solve_size = 1500;
  index_t max_allowed_ranks = 1000;
  size_t max_sweeps = 20;
  size_t minimum_sweeps = 1;
  bool verbose = false;

  /// Relative SVD tolerance used to truncate residual-enrichment bases.
  real_type_t<data_t> residual_enrichment_svd_tolerance_relative = 0.0;
  /// Absolute SVD tolerance used to truncate residual-enrichment bases.
  real_type_t<data_t> residual_enrichment_svd_tolerance_absolute = 0.0;
  /// Relative SVD tolerance used to split an updated local solution.
  real_type_t<data_t> local_solution_svd_tolerance_relative = 0.0;
  /// Absolute SVD tolerance used to split an updated local solution.
  real_type_t<data_t> local_solution_svd_tolerance_absolute = 0.0;

  Solve3D2MLOptions<data_t> solve3d_2ml_options;

  /**
   * @brief Solves a TT linear system using caller-owned randomness.
   * @tparam dimension Tensor dimension.
   * @tparam space Execution space.
   * @tparam random_generator_t Type satisfying the C++
   *         UniformRandomBitGenerator requirements.
   * @param crA Square TT matrix.
   * @param cry Right-hand-side TT.
   * @param tt_initial_guess Initial TT iterate.
   * @param[in,out] random_generator Generator used for residual enrichment.
   * @return The computed TT solution.
   * @note A zero RHS returns a zero TT with the initial guess's mode sizes.
   *       Zero projected RHSs use absolute residuals and a correctly sized zero site solution.
   */
  template <size_t dimension, execution_space space, typename tensor_train_operator_t, typename random_generator_t>
    requires(TensorTrainOperatorType<tensor_train_operator_t, dimension, space, data_t>)
  ::boba::TensorTrain<dimension, space, data_t> solve(
    const tensor_train_operator_t& crA,
    const ::boba::TensorTrain<dimension, space, data_t>& cry,
    const ::boba::TensorTrain<dimension, space, data_t>& tt_initial_guess,
    random_generator_t& random_generator)
  {
    BOBA_CALI_MARK
    checkpoint();

    boba_always_assert_equal(crA.rows(), crA.cols(), "To use AMEN with rectangular systems, first form the normal equations  A^TAx = A^Tb and solve that system instead.");

    auto crx = tt_initial_guess;
    data_t norm_cry = ::boba::norm_frobenius(cry);
    if (norm_cry <= data_t(0))
    {
      crx.fill_with_zeros();
      return crx;
    }

    checkpoint();
    ::boba::TensorTrain<dimension + 1, space, data_t> phia(::boba::filled_array<dimension + 1>(1_z));
    ::boba::TensorTrain<dimension + 1, space, data_t> phiy(::boba::filled_array<dimension + 1>(1_z));

    ::boba::TensorTrain<dimension + 1, space, data_t> phiza(::boba::filled_array<dimension + 1>(1_z));
    ::boba::TensorTrain<dimension + 1, space, data_t> phizy(::boba::filled_array<dimension + 1>(1_z));

    checkpoint();
    ::boba::TensorTrain<dimension, space, data_t> crz(cry.sizes());

    checkpoint();
    for (size_t d = 0; d < dimension; d++)
    {
      auto rank_left = (d == 0) ? 1 : kickrank;
      auto rank_right = (d == dimension - 1) ? 1 : kickrank;
      checkpoint();

      crz.cores[d].resize({rank_left, cry.sizes(d), rank_right});
      checkpoint();
      crz.cores[d].fill_with_random(random_generator);
    }

    checkpoint();

    auto rz = crz.ranks();

    checkpoint();
    phiza.fill_with(1);
    phizy.fill_with(1);
    phia.fill_with(1);
    phiy.fill_with(1);

    auto nrmsx = ::boba::filled_array<dimension - 1, data_t>(1.0);
    auto nrmsa = ::boba::filled_array<dimension - 1, data_t>(1.0);
    auto nrmsy = ::boba::filled_array<dimension - 1, data_t>(1.0);

    checkpoint();
    data_t nrmsc = 1.0;
    size_t rznew = 0;

    boba::Tensor<3, space, data_t> crznew_tensor;

    // AMEn sweeps
    bool last_sweep = false;
    bool converged = false;
    for (size_t swp = 0; swp < max_sweeps; swp++)
    {
      boba::Matrix<space, data_t> crznew;

      for (size_t i = dimension - 1; i > 0; i--)
      {
        // Update the Z in the ALS version
        checkpoint();
        if ((kickrank > 0) and (not(last_sweep)))
        {
          bool propagate_z_factor = false;
          auto current_z_right_rank = rz[i + 1];
          if (swp > 0)
          {
            // Update crz (we dont want just random-svd)
            checkpoint();
            auto crxi = crx.cores[i];
            auto crzAt = bfun3(phiza.cores[i], crA.cores[i], phiza.cores[i + 1], crxi);
            checkpoint();
            auto crzy2 = project_phizy(phizy.cores[i], cry.cores[i], phizy.cores[i + 1]);
            crzy2 *= nrmsc;
            crzy2 -= crzAt;
            crznew = boba::reshape_to_matrix(crzy2, {rz[i], cry.sizes(i) * rz[i + 1]});

            ::boba::SVD<space, data_t> svd;
            svd.tolerance_relative = residual_enrichment_svd_tolerance_relative;
            svd.tolerance_absolute = residual_enrichment_svd_tolerance_absolute;
            svd.max_kept_singular_values = kickrank;
            svd(crznew);
            crznew = svd.V;
          }
          else
          {
            checkpoint();
            propagate_z_factor = true;
            auto crznew_permute = crz.cores[i];
            current_z_right_rank = crznew_permute.sizes(2);
            crznew = boba::reshape_to_matrix(
                       crznew_permute,
                       {crznew_permute.sizes(0), crznew_permute.sizes(1) * crznew_permute.sizes(2)})
                       .transpose();
          }

          checkpoint();
          QR<space, data_t> qr;

          qr(crznew);
          crznew = qr.Q;
          auto rv = qr.R;

          checkpoint();
          rznew = crznew.cols();
          if ((swp == 0) && propagate_z_factor)
          {
            auto crz_prev = crz.cores[i - 1];
            crz.cores[i - 1] = ::boba::tensor_contraction<1>(
              {'S', 'n', 'R'}, crz_prev, {'k', 'R'}, rv, {'S', 'n', 'k'});
          }
          crz.cores[i] = boba::reshape_from_matrix<3>(crznew.transpose(), {rznew, cry.sizes(i), current_z_right_rank});
          checkpoint();
        }
        if (swp > 0)
        {
          // Remove old norm correction
          nrmsc = nrmsc / (nrmsy[i - 1] / (nrmsa[i - 1] * nrmsx[i - 1]));
        }

        checkpoint();
        auto cr = crx.cores[i];
        auto unfold = ::boba::compute_unfold_right(cr).transpose();

        checkpoint();
        QR<space, data_t> qr;
        qr(unfold);
        cr = boba::reshape_from_matrix<3>(qr.Q.transpose(), {qr.Q.cols(), crx.sizes(i), crx.ranks(i + 1)});
        auto rv = qr.R;

        checkpoint();
        auto cr2 = crx.cores[i - 1];

        auto new_cr2mat = ::boba::tensor_contraction<1>(
          {'L', 'n', 'J'}, cr2, {'k', 'J'}, rv, {'L', 'n', 'k'});

        checkpoint();
        auto curnorm = ::boba::norm_frobenius(new_cr2mat);

        if (not(::boba::is_tiny(curnorm)))
        {
          new_cr2mat *= (1.0 / curnorm);
        }
        else
        {
          curnorm = 1;
        }

        checkpoint();

        nrmsx[i - 1] *= curnorm;
        crx.cores[i - 1] = new_cr2mat;
        crx.cores[i] = cr;

        checkpoint();
        std::tie(phia.cores[i], nrmsa[i - 1]) = compute_next_Phi<dimension>(phia.cores[i + 1], cr, crA.cores[i], cr, false, -1.0);
        std::tie(phiy.cores[i], nrmsy[i - 1]) = compute_next_Phi<dimension>(phiy.cores[i + 1], cr, cry.cores[i], false, -1.0);

        // Add new scales
        nrmsc = nrmsc * (nrmsy[i - 1] / (nrmsa[i - 1] * nrmsx[i - 1]));

        if ((kickrank > 0) and (not(last_sweep)))
        {
          rz[i] = rznew;
          std::tie(phiza.cores[i], std::ignore) = compute_next_Phi<dimension>(phiza.cores[i + 1], crz.cores[i], crA.cores[i], crx.cores[i], false, nrmsa[i - 1]);
          std::tie(phizy.cores[i], std::ignore) = compute_next_Phi<dimension>(phizy.cores[i + 1], crz.cores[i], cry.cores[i], false, nrmsy[i - 1]);
        }
      }
      checkpoint();

      data_t max_res = 0.0;
      data_t max_dx = 0.0;

      checkpoint();

      for (size_t i = 0; i < dimension; i++)
      {
        // Extract partial projections (and scales)
        auto y1 = cry.cores[i];

        // Rescale the RHS
        y1 *= nrmsc;

        auto rhs_tensor = project_phizy(phiy.cores[i], y1, phiy.cores[i + 1]);
        auto rhs_flat = flatten(rhs_tensor);

        auto norm_rhs = ::boba::norm_frobenius(rhs_flat);
        const auto residual_scale = norm_rhs > 0 ? norm_rhs : data_t(1);

        // We need slightly better accuracy for the solution, since otherwise
        // the truncation will catch the noise and report the full rank
        auto real_tol = (convergence_tolerance / ::boba::sqrt(dimension)) / resid_damp;
        checkpoint();

        data_t res_new, res_prev;
        boba::Vector<space, data_t> sol({crx.cores[i].size()});
        boba::Matrix<space, data_t> B;
        auto sol_prev = crx.cores[i];

        auto linear_solve_size_estimate = crx.ranks(i) * crx.sizes(i) * crx.ranks(i + 1);
        if ((linear_solve_size_estimate < static_cast<size_t>(max_direct_solve_size)) or (max_direct_solve_size == -1)) // Full solution
        {
          checkpoint();
          auto phi1A1phi2 = project_operator_A(phia.cores[i], crA.cores[i], phia.cores[i + 1]);

          checkpoint();
          auto Bsol_prev = boba::tensor_contraction<3>(
            {'J', 'K', 'n', 'C', 'M', 'N'}, phi1A1phi2, {'K', 'C', 'N'}, sol_prev, {'J', 'n', 'M'});

          res_prev = ::boba::norm_difference_frobenius(boba::flatten(Bsol_prev), rhs_flat);
          res_prev /= residual_scale;

          boba::permute(
            {'J', 'K', 'n', 'C', 'M', 'N'},
            phi1A1phi2,
            {'J', 'n', 'M', 'K', 'C', 'N'});

          checkpoint();
          auto B_rows = phi1A1phi2.sizes(0) * phi1A1phi2.sizes(1) * phi1A1phi2.sizes(2);
          B = reshape_to_matrix(phi1A1phi2, {B_rows, B_rows});

          checkpoint();
          if (norm_rhs > 0)
          {
            sol = backsolve(B, rhs_flat);
          }
          else
          {
            sol.fill_with_zeros();
          }

          res_new = ::boba::norm_difference_frobenius(B * sol, rhs_flat);
          res_new /= residual_scale;
        }
        else // Structured Solution
        {
          checkpoint();
          auto bfun_sol_prev = bfun3(phia.cores[i], crA.cores[i], phia.cores[i + 1], sol_prev);

          checkpoint();
          res_prev = norm_difference_frobenius(bfun_sol_prev, rhs_tensor) / residual_scale;

          if (norm_rhs > 0)
          {
            checkpoint();
            auto sol_tensor = solve3d_2ml(phia.cores[i], crA.cores[i], phia.cores[i + 1], rhs_tensor, real_tol * norm_rhs, sol_prev, solve3d_2ml_options);
            sol = flatten(sol_tensor);
            auto bfun_sol = bfun3(phia.cores[i], crA.cores[i], phia.cores[i + 1], sol_tensor);
            res_new = norm_difference_frobenius(bfun_sol, rhs_tensor) / residual_scale;
          }
          else
          {
            checkpoint();
            boba_assert_equal(sol.size(), sol_prev.size(), "Unexpected size");
            sol.fill_with_zeros();
            res_new = 0.0;
          }
        }

        if ((res_new > real_tol) and ((res_prev / res_new) < resid_damp))
        {
          boba_warn("the residual damp was smaller than in the truncation ");
          //  Bad things may happen. We are to introduce an error definetly
          // larger than the improvement by the local solution. Usually it
          // means that a preconditioner is needed.
        }

        checkpoint();
        auto sol_diff = sol - boba::flatten(sol_prev);
        const auto norm_sol = ::boba::norm_frobenius(sol);
        const auto update_scale = norm_sol > 0 ? norm_sol : ::boba::norm_frobenius(sol_prev);
        const auto dx = update_scale > 0 ? ::boba::norm_frobenius(sol_diff) / update_scale : data_t(0);
        max_dx = boba::max(max_dx, dx);
        max_res = boba::max(max_res, res_prev);

        // Truncation
        checkpoint();
        auto sol_matrix = reshape_to_matrix(sol, {crx.ranks(i) * cry.sizes(i), crx.ranks(i + 1)});

        boba::SVD<space, data_t> svd;
        svd.tolerance_relative = local_solution_svd_tolerance_relative;
        svd.tolerance_absolute = local_solution_svd_tolerance_absolute;

        boba::Matrix<space, data_t> u, s, v;
        index_t r = boba::min(crx.ranks(i) * cry.sizes(i), crx.ranks(i + 1));

        checkpoint();
        if ((kickrank >= 0) and (i < dimension - 1))
        {
          svd(sol_matrix);

          r = min(r, svd.U.cols());
          r = min(r, svd.V.cols());

          u = svd.U;
          s = boba::diagonalize(svd.S);
          v = svd.V;
          for (; r > 1; r--)
          {
            svd.truncate(r);
            auto cursol = svd.reform_matrix();
            data_t res;
            auto linear_system_solution_size = crx.ranks(i) * cry.sizes(i) * crx.ranks(i + 1);
            if ((linear_system_solution_size < static_cast<size_t>(max_direct_solve_size)) or (max_direct_solve_size == -1))
            {
              auto diff = B * boba::flatten(cursol) - rhs_flat;
              res = ::boba::norm_frobenius(diff) / residual_scale;
            }
            else
            {
              auto s0 = phia.cores[i].sizes(0);
              auto s1 = crA.core_cols(i);
              auto s2 = phia.cores[i + 1].sizes(0);
              checkpoint();
              auto cursol_ten = boba::reshape_from_matrix<3>(cursol, {s0, s1, s2});
              auto bfun_rhs = flatten(bfun3(phia.cores[i], crA.cores[i], phia.cores[i + 1], cursol_ten));
              bfun_rhs -= rhs_flat;
              res = ::boba::norm_frobenius(bfun_rhs) / residual_scale;
            }
            if (res > boba::max(real_tol * resid_damp, res_new))
            {
              break;
            }
          }
          checkpoint();

          r += 1;
          r = boba::min(r, s.size());
          r = boba::min(r, max_allowed_ranks);
          r = boba::max(r, size_t(1));
          checkpoint();
        }
        else
        {
          QR<space, data_t> _qr;
          _qr(sol_matrix);
          u = _qr.Q;
          v = _qr.R.transpose();
          r = u.cols();
          auto svec = svd.S;
          svec.resize({r});
          svec.fill_with(1.0);
          s = boba::diagonalize(svec);
          checkpoint();
        }

        checkpoint();
        u.resize({u.rows(), r});
        v.resize({v.rows(), r});
        auto svec = boba::diagonalize(s);
        svec.resize({r});

        boba::apply_as_diagonal_right_in_place(svec, v);

        if ((kickrank > 0) and (not(last_sweep)))
        {
          // Update crz (we dont want just random-svd)
          checkpoint();
          auto uvT = boba::reshape_from_matrix<3>(u * v.transpose(), {crx.ranks(i), cry.sizes(i), crx.ranks(i + 1)});
          checkpoint();
          auto crzAt = bfun3(phiza.cores[i], crA.cores[i], phiza.cores[i + 1], uvT);

          auto crzy = project_phizy(phizy.cores[i], y1, phizy.cores[i + 1]);

          checkpoint();
          crzy -= crzAt;
          crznew = boba::reshape_to_matrix(crzy, {rz[i] * cry.sizes(i), rz[i + 1]});

          ::boba::SVD<space, data_t> _svd;
          _svd.tolerance_relative = residual_enrichment_svd_tolerance_relative;
          _svd.tolerance_absolute = residual_enrichment_svd_tolerance_absolute;
          _svd.max_kept_singular_values = kickrank;
          _svd(crznew);
          crznew = _svd.U;

          QR<space, data_t> qr;
          qr(crznew);
          crznew = qr.Q;

          rznew = crznew.cols();
          crznew_tensor = boba::reshape_from_matrix<3>(crznew, {rz[i], cry.sizes(i), rznew});
          crz.cores[i] = crznew_tensor;
        }

        if (i < dimension - 1) // enrichment, etc
        {
          if ((kickrank > 0) and (not(last_sweep)))
          {
            // Enrichment in X
            checkpoint();
            auto uvT = boba::reshape_from_matrix<3>(u * v.transpose(), {crx.ranks(i), cry.sizes(i), crx.ranks(i + 1)});
            auto leftresid = bfun3(phia.cores[i], crA.cores[i], phiza.cores[i + 1], uvT);

            // leftresid = leftresid(rx, n, rzp1)
            checkpoint();
            auto leftresid_mat = boba::reshape_to_matrix(leftresid, {crx.ranks(i) * cry.sizes(i), rz[i + 1]});

            auto lefty_new_temp = project_phizy(phiy.cores[i], y1, phizy.cores[i + 1]);

            checkpoint();
            // lefty_new(rx, n, ryp1) = lefty_new_temp(1, rz, n, 1, ry3)
            auto lefty_rows = lefty_new_temp.sizes(0) * cry.sizes(i);
            auto lefty_cols = lefty_new_temp.size() / lefty_rows;
            auto lefty_mat = boba::reshape_to_matrix(lefty_new_temp, {lefty_rows, lefty_cols});

            checkpoint();
            auto u_kick = lefty_mat - leftresid_mat;
            auto u_kicked = boba::concatenate_columns(u, u_kick);

            QR<space, data_t> qr;
            qr(u_kicked);

            u = qr.Q;
            auto rv = qr.R;

            if (u_kick.cols() > 0)
            {
              boba::Matrix<space, data_t> zeros({crx.ranks(i + 1), u_kick.cols()});
              zeros.fill_with_zeros();
              auto v_expand = boba::concatenate_columns(v, zeros);

              auto v_temp = boba::tensor_contraction<1>(
                {'I', 'k'}, v_expand, {'B', 'k'}, rv, {'I', 'B'});
              checkpoint();
              v = boba::reshape_to_matrix(v_temp, v_temp.sizes());
            }
            else
            {
              auto v_temp = boba::tensor_contraction<1>(
                {'I', 'k'}, v, {'B', 'k'}, rv, {'I', 'B'});
              v = boba::reshape_to_matrix(v_temp, v_temp.sizes());
            }
            checkpoint();
          }

          r = u.cols();
          auto cr2 = crx.cores[i + 1];

          checkpoint();
          auto v_new = boba::tensor_contraction<1>(
            {'M', '?'}, v, {'M', 'D', 'O'}, cr2, {'?', 'D', 'O'});

          v = boba::reshape_to_matrix(v_new, {v_new.sizes(0), v_new.sizes(1) * v_new.sizes(2)});

          // Remove old scale component from nrmsc
          nrmsc = nrmsc / (nrmsy[i] / (nrmsa[i] * nrmsx[i]));

          auto curnorm = ::boba::norm_frobenius(v);
          if (curnorm > 0)
          {
            v *= (1.0 / curnorm);
          }
          else
          {
            curnorm = 1.0;
          }

          nrmsx[i] *= curnorm;

          checkpoint();
          auto u_tensor = boba::reshape_from_matrix<3>(u, {crx.ranks(i), cry.sizes(i), r});
          checkpoint();
          auto v_tensor = boba::reshape_from_matrix<3>(v, {r, cry.sizes(i + 1), crx.ranks(i + 2)});

          // Recompute phi.
          std::tie(phia.cores[i + 1], nrmsa[i]) = compute_next_Phi<dimension>(phia.cores[i], u_tensor, crA.cores[i], u_tensor, true, -1.0);
          std::tie(phiy.cores[i + 1], nrmsy[i]) = compute_next_Phi<dimension>(phiy.cores[i], u_tensor, cry.cores[i], true, -1.0);

          // Add new scales
          nrmsc *= (nrmsy[i] / (nrmsa[i] * nrmsx[i]));

          crx.cores[i] = u_tensor;
          crx.cores[i + 1] = v_tensor;

          // Update z and its projections
          if ((kickrank > 0) and (not(last_sweep)))
          {
            checkpoint();
            crznew_tensor = boba::reshape_from_matrix<3>(crznew, {rz[i], cry.sizes(i), rznew});
            rz[i + 1] = rznew;
            std::tie(phiza.cores[i + 1], std::ignore) = compute_next_Phi<dimension>(phiza.cores[i], crznew_tensor, crA.cores[i], crx.cores[i], true, nrmsa[i]);
            std::tie(phizy.cores[i + 1], std::ignore) = compute_next_Phi<dimension>(phizy.cores[i], crznew_tensor, cry.cores[i], true, nrmsy[i]);
          }
        }
        else // i==d
        {
          checkpoint();
          crx.cores[i] = boba::reshape<3>(sol, {crx.ranks(i), cry.sizes(i), crx.ranks(i + 1)});
        }
      }
      data_t raw_global_res = 0.0;
      data_t global_res = 0.0;
      bool have_global_res = false;
      if (verbose)
      {
        auto raw_global_residual = crA.TensorTrainMatrix_vector_multiply(crx);
        raw_global_residual -= cry;
        raw_global_res = ::boba::norm_frobenius(raw_global_residual) / norm_cry;

        auto crx_rescaled = crx;
        auto scaled_nrmsx = boba::exp(boba::sum(boba::log(nrmsx)) / static_cast<data_t>(dimension));
        for (index_t k = 0; k < dimension; k++)
        {
          crx_rescaled.cores[k] = crx_rescaled.cores[k] * scaled_nrmsx;
        }

        auto global_residual = crA.TensorTrainMatrix_vector_multiply(crx_rescaled);
        global_residual -= cry;
        global_res = ::boba::norm_frobenius(global_residual) / norm_cry;
        have_global_res = true;
      }

      if (verbose)
      {
        std::cout << "TensorTrainAMEN: sweep " << swp << ", max_dx: " << max_dx << ", max_res: " << max_res << ", ranks: " << crx.ranks_string() << ", CR: " << crx.compression_rate() << ", raw_global_res: " << raw_global_res << ", global_res: " << global_res << std::endl;
      }

      if (last_sweep)
      {
        break;
      }

      if ((swp + 1 >= minimum_sweeps) && (max_res < convergence_tolerance))
      {
        if (!have_global_res)
        {
          //
          // Compute global residual  - TODO! move this to a function
          //
          auto crx_rescaled = crx;
          auto scaled_nrmsx = boba::exp(boba::sum(boba::log(nrmsx)) / static_cast<data_t>(dimension));
          for (index_t k = 0; k < dimension; k++)
          {
            crx_rescaled.cores[k] = crx_rescaled.cores[k] * scaled_nrmsx;
          }

          auto global_residual = crA.TensorTrainMatrix_vector_multiply(crx_rescaled);
          global_residual -= cry;
          global_res = ::boba::norm_frobenius(global_residual) / norm_cry;
        }

        //
        // Only exit if the global residual is ALSO satisfied
        //
        if(global_res < convergence_tolerance)
        {
          converged = true;
          break;
        }

      }
    }

    if (!converged)
    {
      boba_warn("TensorTrainAMEN did not certify convergence before max_sweeps; returning the last iterate.");
    }

    checkpoint();
    // Redistribute norms equally
    auto scaled_nrmsx = boba::exp(boba::sum(boba::log(nrmsx)) / static_cast<data_t>(dimension));
    for (index_t k = 0; k < dimension; k++)
    {
      crx.cores[k] = crx.cores[k] * scaled_nrmsx;
    }

    checkpoint();
    return crx;
  }

  /**
   * @brief Solves a TT system using the process-wide default generator.
   *
   * Calling `boba::random::set_seed()` resets the sequence used for residual
   * enrichment.
   *
   * @tparam dimension Tensor dimension.
   * @tparam space Execution space.
   * @param crA Square TT matrix.
   * @param cry Right-hand-side TT.
   * @param tt_initial_guess Initial TT iterate.
   * @return The computed TT solution.
   */
  template <size_t dimension, execution_space space, typename tensor_train_operator_t>
    requires(TensorTrainOperatorType<tensor_train_operator_t, dimension, space, data_t>)
  ::boba::TensorTrain<dimension, space, data_t> solve(
    const tensor_train_operator_t& crA,
    const ::boba::TensorTrain<dimension, space, data_t>& cry,
    const ::boba::TensorTrain<dimension, space, data_t>& tt_initial_guess)
  {
    auto& random_generator = ::boba::random::default_context();
    return solve(crA, cry, tt_initial_guess, random_generator);
  }

private:
  /** @brief Project borrowed environments/core to (left-out,left-in,row,col,right-out,right-in).
   * Right environments use (right-in,operator-rank,right-out), as in compute_next_Phi
   * and bfun3 */
  template <execution_space space, typename tensor_4_t>
  Tensor<6, space, data_t> project_operator_A(
    const Tensor<3, space, data_t>& phia_i,
    const tensor_4_t& A_core,
    const Tensor<3, space, data_t>& phia_ip1)
  {
    BOBA_CALI_MARK
    checkpoint();

    // The first contraction creates either [rx, rx_, row, col, rap1] or
    // [ra, row, col, rxp1, rxp1_]. Estimate both associations before
    // materializing either intermediate tensor.

    const long double left_environment_extent =
      static_cast<long double>(phia_i.sizes(0)) * static_cast<long double>(phia_i.sizes(1));
    const long double right_environment_extent =
      static_cast<long double>(phia_ip1.sizes(0)) * static_cast<long double>(phia_ip1.sizes(2));

    const auto [operator_left_rank, operator_row_extent, operator_column_extent, operator_right_rank] = A_core.sizes();
    const long double physical_extent = operator_row_extent * operator_column_extent;

    auto left_first_work = physical_extent * left_environment_extent * operator_right_rank *
                                  (operator_left_rank + right_environment_extent);
    auto right_first_work = physical_extent * operator_left_rank * right_environment_extent *
                                   (operator_right_rank + left_environment_extent);
    auto left_first_intermediate =
      physical_extent * left_environment_extent * operator_right_rank;
    auto right_first_intermediate =
      physical_extent * operator_left_rank * right_environment_extent;

    // Sparse operator contractions visit stored entries instead of the full
    // operator extent, so replace the first-contraction cost accordingly.
    if constexpr (IsSparseCoreType<tensor_4_t>)
    {
      const auto operator_nonzeros = static_cast<long double>(A_core.number_nonzeros());
      left_first_work = operator_nonzeros * left_environment_extent +
                        physical_extent * left_environment_extent * operator_right_rank * right_environment_extent;
      right_first_work = operator_nonzeros * right_environment_extent +
                         physical_extent * operator_left_rank * left_environment_extent * right_environment_extent;
    }

    const double work_difference = static_cast<double>(right_first_work - left_first_work);
    const double intermediate_difference = static_cast<double>(right_first_intermediate - left_first_intermediate);
    const bool work_estimates_equal = is_tiny(work_difference);
    const bool contract_right_first =
      (not(work_estimates_equal) and (work_difference < 0.0)) or
      (work_estimates_equal and
       not(is_tiny(intermediate_difference)) and (intermediate_difference < 0.0));

    if (contract_right_first)
    {
      auto Aphi2 = ::boba::tensor_contraction<1>(
        {'G', 'I', 'A', 'H'}, A_core,
        {'N', 'H', 'M'}, phia_ip1,
        {'G', 'I', 'A', 'M', 'N'});

      checkpoint();
      return ::boba::tensor_contraction<1>(
        {'J', 'K', 'G'}, phia_i,
        {'G', 'I', 'A', 'M', 'N'}, Aphi2,
        {'J', 'K', 'I', 'A', 'M', 'N'});
    }

    auto phi1A1 = ::boba::tensor_contraction<1>(
      {'J', 'K', 'G'}, phia_i,
      {'G', 'I', 'A', 'H'}, A_core,
      {'J', 'K', 'I', 'A', 'H'});

    checkpoint();
    return ::boba::tensor_contraction<1>(
      {'J', 'K', 'I', 'A', 'H'}, phi1A1,
      {'N', 'H', 'M'}, phia_ip1,
      {'J', 'K', 'I', 'A', 'M', 'N'});
  }

  template <execution_space space>
  Tensor<3, space, data_t> project_phizy(
    const Tensor<3, space, data_t>& phizy_i,
    const Tensor<3, space, data_t>& y1,
    const Tensor<3, space, data_t>& phizy_ip1)
  {
    BOBA_CALI_MARK
    checkpoint();
    auto phizyy1 = boba::tensor_contraction<1>(
      {'R', 'P', 'E'}, phizy_i, {'P', 'n', 'Q'}, y1, {'R', 'E', 'n', 'Q'});

    checkpoint();
    auto crzy = boba::tensor_contraction<1>(
      {'R', 'E', 'n', 'Q'}, phizyy1, {'Q', 'F', 'T'}, phizy_ip1, {'R', 'E', 'n', 'F', 'T'});

    // crzy(rz, n, rzp1)
    auto crzy_final = reshape<3>(crzy, {crzy.sizes(0), crzy.sizes(2), crzy.sizes(4)});

    return crzy_final;
  }
};

} // namespace boba
