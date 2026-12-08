// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "common.hpp"
#include "common_ttm.hpp"

#include <BOBA/boba.hpp>
#include <iostream>
#include <stdio.h>

constexpr boba::execution_space space = boba::default_execution_space;
constexpr boba::tictoc_units tictoc_units = boba::tictoc_units::milliseconds;

/*
   Tests for tensor train and tensor train matrix norms.
*/

void test_kronecker_sum(bool& check)
{
  boba::Matrix<boba::host_space, double> a({2, 2}), b({3, 3});
  a.fill_with(1.0);
  a.fill_diagonal(0, 2.0);
  b.fill_with(0.5);
  b.fill_diagonal(0, -1.0);
  const boba::Array<boba::Matrix<space, double>, 2> factors{a, b};
  const auto op = boba::make_ttm_kronecker_sum(factors);

  const boba::Multiindexer<2> modes({2, 3});
  boba::Matrix<boba::host_space, double> reference({6, 6});
  auto reference_view = reference.view();
  const auto a_view = a.const_view();
  const auto b_view = b.const_view();
  for (size_t row = 0; row < 6; ++row)
  {
    const auto [rx, ry] = modes.multiindex(row);
    for (size_t col = 0; col < 6; ++col)
    {
      const auto [cx, cy] = modes.multiindex(col);
      reference_view({row, col}) = (ry == cy ? a_view({rx, cx}) : 0.0) +
                                   (rx == cx ? b_view({ry, cy}) : 0.0);
    }
  }
  const boba::Matrix<space, double> expected_matrix(reference);
  pass_or_fail(check, boba::norm_difference_inf(op.decompress(), expected_matrix), 1.0e-12);

  boba::Tensor<2, space, double> input({2, 3});
  input.fill_with_random();
  boba::Vector<space, double> vector_input({input.size()});
  vector_input.reshape(input);
  const auto expected_vector = expected_matrix * vector_input;
  boba::Tensor<2, space, double> expected(input.sizes());
  expected.reshape(expected_vector);
  pass_or_fail(check, boba::norm_difference_inf(
    op.TensorTrainMatrix_vector_multiply(input, false), expected), 1.0e-12);
  pass_or_fail(check, boba::norm_difference_inf(
    op.TensorTrainMatrix_vector_multiply(input, true), expected), 1.0e-12);
  pass_or_fail(check, boba::norm_difference_inf(op * vector_input, expected_vector), 1.0e-12);
  const auto train_input = boba::compress_to_TensorTrain(input);
  pass_or_fail(check, boba::norm_difference_inf((op * train_input).decompress(), expected), 1.0e-12);
}

int main(int argc, char* argv[])
{

  boba::splash();
  std::cout << "Tests for boba tensor train matrix Frobenius norm." << std::endl;
  boba::init();

  BOBA_CALI_EXTERNAL_MARK

  bool check = true;
  checkpoint();

  size_t n = 6;
  size_t m = 6;
  size_t num = 2;

  ::boba::argparser args(argc, argv);

  args.add_optional_argument(n,
                             "-n",
                             "--rows",
                             "Number of rows to test.");

  args.add_optional_argument(m,
                             "-m",
                             "--columns",
                             "Number of columns to test.");

  args.parse_check();

  test_kronecker_sum(check);

  //
  // Test norm frobenius
  //
  auto inner_product_based_norm = [](boba::TensorTrain<3, space, double> const& train)
  {
    const auto product = train.inner_product(train);
    return ::boba::sqrt(::boba::abs(product));
  };

  auto inner_product_based_ttm_norm = [](boba::TensorTrainMatrix<2, space, double> const& ttm)
  {
    boba::Vector<space, double> in;
    boba::Vector<space, double> out;

    for (size_t d = 2; d > 0; d--)
    {
      auto this_core_view = ttm.cores[d - 1].const_view();
      const size_t this_ranks_left = ttm.get_ranks_left(d - 1);
      const size_t this_ranks_right = ttm.get_ranks_right(d - 1);
      const size_t this_rows = ttm.core_rows(d - 1);
      const size_t this_cols = ttm.core_cols(d - 1);

      const size_t new_ranks_left = ::boba::pow(this_ranks_left, 2);
      const size_t new_ranks_right = ::boba::pow(this_ranks_right, 2);
      if (d == 2)
      {
        in.resize(1);
        in.fill_with(1.0);
      }
      else
      {
        in = out;
      }
      out.resize(new_ranks_left);
      out.fill_with_zeros();

      auto rank_left_view = ::boba::Multiindexer<2>({this_ranks_left, this_ranks_left});
      auto rank_right_view = ::boba::Multiindexer<2>({this_ranks_right, this_ranks_right});

      boba::Matrix<space, double> temp({new_ranks_left, new_ranks_right});
      temp.fill_with_zeros();
      auto temp_atomic_view = temp.atomic_view();

      auto loop_indexer = ::boba::Multiindexer<4>({new_ranks_left, this_rows, this_cols, new_ranks_right});
      ::boba::loop<space, 1>(loop_indexer.size(),
                             [=] __boba_host_device__(size_t I)
      {
        auto lijk = loop_indexer.multiindex(I);
        auto [l, i, j, k] = lijk;
        auto rank_left_mid = rank_left_view.multiindex(l);
        auto rank_right_mid = rank_right_view.multiindex(k);
        auto value_this_1 = this_core_view({rank_left_mid[0], i, j, rank_right_mid[0]});
        auto value_this_2 = this_core_view({rank_left_mid[1], i, j, rank_right_mid[1]});
        temp_atomic_view({l, k}) += value_this_1 * value_this_2;
      });

      out = temp * in;
    }

    return ::boba::sqrt(::boba::abs(out.sum_reduce()));
  };

  {
    boba::Tensor<3, space, double> test_tensor({4, 5, 6});
    auto test_tensor_view = test_tensor.view();
    ::boba::loop<space, 3>(test_tensor.sizes(),
                            [=] __boba_host_device__(::boba::Array<size_t, 3> ijk)
    {
      auto [i, j, k] = ijk;
      test_tensor_view({i, j, k}) = static_cast<double>((i + 1) * (j + 2)) + 0.1 * static_cast<double>(k);
    });

    auto test_tt = ::boba::compress_to_TensorTrain(test_tensor, 1.0e-14, 1.0e-14);
    const auto inner_product_norm = inner_product_based_norm(test_tt);
    const auto orthogonalization_norm = ::boba::norm_frobenius(test_tt);
    pass_or_fail(check, ::boba::abs(orthogonalization_norm - inner_product_norm), 1.0e-12);
  }

  //
  // Test TTM compression
  //
  checkpoint();
  {
    boba::Matrix<::space, double> test_matrix({n * n, n * n});
    test_matrix.set_to_identity_matrix();

    boba::TensorTrainMatrix<2, space, double> test_ttm_A({n, n}, {n, n});
    test_ttm_A.rename("test_ttm_A");
    boba::TensorTrainMatrix<2, space, double> test_ttm_B({n, n}, {n, n});
    test_ttm_B.rename("test_ttm_B");

    checkpoint();
    boba::TicToc<tictoc_units> time_a;
    checkpoint();
    test_ttm_A.compress(test_matrix);
    time_a.end_and_print("compress ttm");

    const auto inner_product_ttm_norm = inner_product_based_ttm_norm(test_ttm_A);
    const auto orthogonalization_ttm_norm = ::boba::norm_frobenius(test_ttm_A);
    pass_or_fail(check, ::boba::abs(orthogonalization_ttm_norm - inner_product_ttm_norm), 1.0e-12);

    checkpoint();
    boba::TicToc<tictoc_units> time_b;
    test_ttm_B.compress_via_tt(test_matrix);
    time_b.end_and_print("compress ttm via tt");

    pass_or_fail(check, boba::norm_difference_inf(test_ttm_A.decompress(), test_matrix), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_inf(test_ttm_B.decompress(), test_matrix), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_inf(test_ttm_A.decompress(), test_ttm_B.decompress()), 1.0e-11);
  }

  //
  // Test TTM add and round
  //
  checkpoint();
  {
    boba::Matrix<space, double> A({m, n});
    A.fill_with_random();

    boba::Matrix<space, double> B({m, n});
    B.fill_with_random();

    auto C = boba::make_ttm_from_matrices<3, space, double>({A, B, A}) +
             boba::make_ttm_from_matrices<3, space, double>({B, A, A}) +
             boba::make_ttm_from_matrices<3, space, double>({B, B, A});

    std::cout << "before rounding" << std::endl
              << "  rows  " << C.core_rows() << std::endl
              << "  cols  " << C.core_cols() << std::endl
              << "  ranks " << C.ranks_string() << std::endl;

    C.round();

    std::cout << "after rounding" << std::endl
              << "  rows  " << C.core_rows() << std::endl
              << "  cols  " << C.core_cols() << std::endl
              << "  ranks " << C.ranks_string() << std::endl;

    auto D = C.decompress();

    std::cout << "after unrolling" << std::endl
              << "  rows  " << D.rows() << std::endl
              << "  cols  " << D.cols() << std::endl;
  }

  //
  // Test TTM compression via operators
  //
  checkpoint();
  {
    // call helper function to generate
    common_ttm<2, space, double> operators(n, 1.0, false);

    boba::TensorTrainMatrix<2, space, double> test_ttm_C;
    test_ttm_C = operators.laplacian_interior;
    auto test_matrix = test_ttm_C.decompress();

    boba::TensorTrainMatrix<2, space, double> test_ttm_A({n, n}, {n, n});
    test_ttm_A.rename("test_ttm_A");
    boba::TensorTrainMatrix<2, space, double> test_ttm_B({n, n}, {n, n});
    test_ttm_B.rename("test_ttm_B");

    checkpoint();
    boba::TicToc<tictoc_units> time_a;
    checkpoint();
    test_ttm_A.compress(test_matrix);
    time_a.end_and_print("compress ttm");

    checkpoint();
    boba::TicToc<tictoc_units> time_b;
    test_ttm_B.compress_via_tt(test_matrix);
    time_b.end_and_print("compress ttm via tt");

    pass_or_fail(check, boba::norm_difference_inf(test_ttm_A.decompress(), test_matrix), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_inf(test_ttm_B.decompress(), test_matrix), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_inf(test_ttm_C.decompress(), test_matrix), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_frobenius(test_ttm_A, test_ttm_B), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_frobenius(test_ttm_A, test_ttm_C), 1.0e-11);
    pass_or_fail(check, boba::norm_difference_frobenius(test_ttm_B, test_ttm_C), 1.0e-11);
  }

  size_t constexpr dimension = 2;
  auto row_sizes = ::boba::filled_array<dimension>(n);
  auto col_sizes = ::boba::filled_array<dimension>(m);

  size_t N = ::boba::product(row_sizes);
  size_t M = ::boba::product(col_sizes);

  ::boba::Matrix<space, double> test_matrix1({N, M});
  auto test_matrix1_view = test_matrix1.view();

  ::boba::loop<space, 2>({N, M},
                         [=] __boba_host_device__(::boba::Array<size_t, 2> ij)
  {
    size_t i = ij[0];
    size_t j = ij[1];
    test_matrix1_view({i, j}) = num;
  });
  double fnorm1_exact = ::boba::sqrt(num * num * N * M);

  ::boba::Matrix<space, double> test_matrix2({N, M});
  auto test_matrix2_view = test_matrix2.view();

  ::boba::loop<space, 2>({N, M},
                         [=] __boba_host_device__(::boba::Array<size_t, 2> ij)
  {
    size_t i = ij[0];
    size_t j = ij[1];
    test_matrix2_view({i, j}) = i + 1;
  });
  double fnorm2_exact = ::boba::sqrt(double(M * N * (N + 1) * (2 * N + 1)) / double(6));

  ::boba::Matrix<space, double> test_matrix3({M, N});
  auto test_matrix3_view = test_matrix3.view();

  ::boba::loop<space, 2>({M, N},
                         [=] __boba_host_device__(::boba::Array<size_t, 2> ij)
  {
    size_t i = ij[0];
    size_t j = ij[1];
    test_matrix3_view({i, j}) = ::boba::mod(i, 2);
  });
  double fnorm3_exact = ::boba::sqrt(::boba::floor(M / 2) * N);

  // Computing the norm and comparing it with the exact value for accuracy.
  double fnorm1 = ::boba::norm_frobenius(test_matrix1);
  double fnorm2 = ::boba::norm_frobenius(test_matrix2);
  double fnorm3 = ::boba::norm_frobenius(test_matrix3);

  pass_or_fail(check, fnorm1 - fnorm1_exact, 1.0e-13);
  pass_or_fail(check, fnorm2 - fnorm2_exact, 1.0e-13);
  pass_or_fail(check, fnorm3 - fnorm3_exact, 1.0e-13);

  boba::TensorTrainMatrix<dimension, space, double> test_ttm_1(row_sizes, col_sizes);
  boba::TensorTrainMatrix<dimension, space, double> test_ttm_2(row_sizes, col_sizes);
  boba::TensorTrainMatrix<dimension, space, double> test_ttm_3(col_sizes, row_sizes);

  test_ttm_1.compress(test_matrix1);
  test_ttm_2.compress(test_matrix2);
  test_ttm_3.compress(test_matrix3);

  double ttm_norm_1 = ::boba::norm_frobenius(test_ttm_1);
  double ttm_norm_2 = ::boba::norm_frobenius(test_ttm_2);
  double ttm_norm_3 = ::boba::norm_frobenius(test_ttm_3);

  pass_or_fail(check, ::boba::abs(ttm_norm_1 - fnorm1_exact), 1.0e-11);
  pass_or_fail(check, ::boba::abs(ttm_norm_2 - fnorm2_exact), 1.0e-11);
  pass_or_fail(check, ::boba::abs(ttm_norm_3 - fnorm3_exact), 1.0e-11);

  std::cout << " ----------------------------" << std::endl;
  std::cout << " Test ttm compress/unroll" << std::endl;
  std::cout << " ----------------------------" << std::endl;
  size_t Ipowmax = 3;

  for (size_t Ipow = 0; Ipow < Ipowmax; Ipow++)
  {
    size_t I = 6 * ::boba::pow(2, Ipow);
    size_t J = 8 * ::boba::pow(3, Ipow);
    size_t K = 2 * ::boba::pow(2, Ipow);

    size_t Ir = I + 1;
    size_t Jr = J + 1;
    size_t Kr = K + 1;

    {
      std::cout << "Testing sizes J = " << J << "  I = " << I << std::endl;
      ::boba::Matrix<space, double> full_matrix({Ir * Jr, I * J});
      full_matrix.set_to_identity_matrix();

      ::boba::TensorTrainMatrix<2, space, double> ttm({Jr, Ir}, {J, I});
      ttm.compress(full_matrix);

      auto ttm_decompress = ttm.decompress();
      boba_print(ttm.ranks_string());
      boba_print(ttm.compression_rate());
      pass_or_fail(check, ::boba::norm_difference_inf(ttm_decompress, full_matrix), 1.0e-09);

      ttm.compress(ttm_decompress);
      pass_or_fail(check, ::boba::norm_difference_inf(ttm.decompress(), full_matrix), 1.0e-09);

      auto ttm_decompress_2 = ttm.decompress();
      pass_or_fail(check, ::boba::norm_difference_inf(ttm_decompress_2, full_matrix), 1.0e-09);

      ::boba::TensorTrainSplitMatrix<2, space, double> sttm(ttm);
      boba_print(sttm.ranks_string());
      boba_print(sttm.compression_rate());
      pass_or_fail(check, ::boba::norm_difference_inf(sttm.decompress(), full_matrix), 1.0e-08);
    }
    if (Ipow == 0)
    {
      std::cout << "Testing sizes K = " << K << "  J = " << J << "  I = " << I << std::endl;
      ::boba::Matrix<space, double> full_matrix({Kr * Jr * Ir, K * J * I});
      full_matrix.set_to_identity_matrix();

      ::boba::TensorTrainMatrix<3, space, double> ttm({Kr, Jr, Ir}, {K, J, I});

      ttm.compress(full_matrix);
      boba_print(ttm.ranks_string());
      boba_print(ttm.compression_rate());
      auto ttm_decompress = ttm.decompress();
      pass_or_fail(check, ::boba::norm_difference_inf(ttm_decompress, full_matrix), 1.0e-09);

      ::boba::TensorTrainSplitMatrix<3, space, double> sttm(ttm);
      boba_print(sttm.ranks_string());
      boba_print(sttm.compression_rate());
      pass_or_fail(check, ::boba::norm_difference_inf(sttm.decompress(), full_matrix), 1.0e-07);
    }
    {
      std::cout << "Testing tensor products " << std::endl;
      ::boba::Matrix<space, double> matrix_A({Ir, I});
      ::boba::Matrix<space, double> matrix_B({Jr, J});
      matrix_B.set_to_identity_matrix();
      matrix_B.fill_row(2, 2.0);
      matrix_B.fill_col(3, -1.0);

      matrix_A.set_to_identity_matrix();
      matrix_A.fill_diagonal(1, -1.0);
      matrix_A.fill_diagonal(0, 2.0);
      matrix_A.fill_diagonal(-1, -1.0);

      auto full_matrix = ::boba::tensor_product(matrix_B, matrix_A);

      ::boba::TensorTrainMatrix<2, space, double> ttm({Jr, Ir}, {J, I});
      ttm.compress(full_matrix);

      auto ttm_from_matrices = ::boba::make_ttm_from_matrices<2, space, double>({matrix_B, matrix_A});
      pass_or_fail(check, ::boba::norm_difference_inf(ttm.decompress(), ttm_from_matrices.decompress()), 1.0e-09);

      auto ttm_decompress = ttm.decompress();
      boba_print(ttm.ranks_string());
      boba_print(ttm.compression_rate());
      pass_or_fail(check, ::boba::norm_difference_inf(ttm_decompress, full_matrix), 1.0e-09);

      ttm.compress(ttm_decompress);
      pass_or_fail(check, ::boba::norm_difference_inf(ttm.decompress(), full_matrix), 1.0e-09);

      auto ttm_decompress_2 = ttm.decompress();
      pass_or_fail(check, ::boba::norm_difference_inf(ttm_decompress_2, full_matrix), 1.0e-09);

      ::boba::TensorTrainSplitMatrix<2, space, double> sttm(ttm);
      boba_print(sttm.ranks_string());
      boba_print(sttm.compression_rate());
      pass_or_fail(check, ::boba::norm_difference_inf(sttm.decompress(), full_matrix), 1.0e-09);
    }
  }

  boba::finalize();
  return final_check(check);
}
