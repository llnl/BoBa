// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

#include <filesystem>

constexpr boba::execution_space space = boba::default_execution_space;
constexpr boba::tictoc_units tictoc_units = boba::tictoc_units::milliseconds;

/*
  Tests writing various tensor objects to a file and reading them back in.
*/

template <typename tensor_sizes, typename data_t>
void initialize(::boba::Tensor<tensor_sizes{}.size(), space, data_t>& test)
{
  constexpr auto dimension = tensor_sizes{}.size();
  auto sizes = ::boba::to_array(tensor_sizes{});
  test.resize(sizes);
  test.fill_with_random();
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::TensorTrain<tensor_sizes{}.size(), space, data_t>& test_tt)
{
  constexpr auto dimension = tensor_sizes{}.size();
  static_assert(dimension > 2, "Must be 3D");
  static_assert(dimension <= 5, "Must be at most 5D");

  auto sizes = ::boba::to_array(tensor_sizes{});
  constexpr auto R1 = 5;
  constexpr auto R2 = 3;
  constexpr auto R3 = (dimension >= 4) ? 3 : 1;
  constexpr auto R4 = (dimension >= 5) ? 2 : 1;

  test_tt.cores[0].resize({1, sizes[0], R1});
  test_tt.cores[1].resize({R1, sizes[1], R2});
  test_tt.cores[2].resize({R2, sizes[2], (dimension <= 3) ? 1 : R3});
  if constexpr (dimension >= 4)
  {
    test_tt.cores[3].resize({R3, sizes[3], (dimension <= 4) ? 1 : R4});
  }
  if constexpr (dimension >= 5)
  {
    test_tt.cores[4].resize({R4, sizes[4], 1});
  }

  //
  // Fill cores
  //
  for (size_t d = 0; d < dimension; d++)
  {
    test_tt.cores[d].fill_with_random();
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::TensorTrainMatrix<tensor_sizes{}.size(), space, data_t>& test)
{
  checkpoint();
  constexpr auto dimension = tensor_sizes{}.size();
  static_assert(dimension > 2, "Must be 3D");
  static_assert(dimension <= 5, "Must be at most 5D");

  auto rows = ::boba::to_array(tensor_sizes{});
  auto cols = rows + 1_z;
  constexpr auto R1 = 5;
  constexpr auto R2 = 3;
  constexpr auto R3 = (dimension >= 4) ? 3 : 1;
  constexpr auto R4 = (dimension >= 5) ? 2 : 1;

  test.cores[0].resize({1, rows[0], cols[0], R1});
  test.cores[1].resize({R1, rows[1], cols[1], R2});
  test.cores[2].resize({R2, rows[2], cols[2], (dimension <= 3) ? 1 : R3});
  if constexpr (dimension >= 4)
  {
    test.cores[3].resize({R3, rows[3], cols[3], (dimension <= 4) ? 1 : R4});
  }
  if constexpr (dimension >= 5)
  {
    test.cores[4].resize({R4, rows[4], cols[4], 1});
  }

  //
  // Fill cores
  //
  checkpoint();
  for (size_t d = 0; d < dimension; d++)
  {
    test.cores[d].fill_with_random();
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::Tucker<tensor_sizes{}.size(), space, data_t>& test_Tucker)
{
  constexpr auto dimension = tensor_sizes{}.size();
  static_assert(dimension > 2, "Must be 3D");
  static_assert(dimension <= 5, "Must be at most 5D");

  auto sizes = ::boba::to_array(tensor_sizes{});
  auto R_core_resize = sizes;
  constexpr auto R0 = 3;
  constexpr auto R1 = 5;
  constexpr auto R2 = 3;
  constexpr auto R3 = (dimension >= 4) ? 3 : 1;
  constexpr auto R4 = (dimension >= 5) ? 2 : 1;

  R_core_resize[0] = R0;
  R_core_resize[1] = R1;
  R_core_resize[2] = R2;
  test_Tucker.cores[0].resize({sizes[0], R0});
  test_Tucker.cores[1].resize({sizes[1], R1});
  test_Tucker.cores[2].resize({sizes[2], R2});
  if constexpr (dimension >= 4)
  {
    test_Tucker.cores[3].resize({sizes[3], R3});
    R_core_resize[3] = R3;
  }
  if constexpr (dimension >= 5)
  {
    test_Tucker.cores[4].resize({sizes[4], R4});
    R_core_resize[4] = R4;
  }

  test_Tucker.R_core.resize(R_core_resize);
  test_Tucker.R_core.fill_with_random();

  //
  // Fill cores
  //
  for (size_t d = 0; d < dimension; d++)
  {
    test_Tucker.cores[d].fill_with_random();
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::CanonicalPolyadicDecomposition<tensor_sizes{}.size(), space, data_t>& test_CPD)
{
  constexpr auto dimension = tensor_sizes{}.size();
  static_assert(dimension > 2, "Must be 3D");
  static_assert(dimension <= 5, "Must be at most 5D");

  auto sizes = ::boba::to_array(tensor_sizes{});
  constexpr auto R0 = 3;
  test_CPD.m_cores[0].resize({sizes[0], R0});
  test_CPD.m_cores[1].resize({sizes[1], R0});
  test_CPD.m_cores[2].resize({sizes[2], R0});
  if constexpr (dimension >= 4)
  {
    test_CPD.m_cores[3].resize({sizes[3], R0});
  }
  if constexpr (dimension >= 5)
  {
    test_CPD.m_cores[4].resize({sizes[4], R0});
  }

  test_CPD.m_weights.resize({R0});
  test_CPD.m_weights.fill_with_random();

  //
  // Fill cores
  //
  for (size_t d = 0; d < dimension; d++)
  {
    test_CPD.m_cores[d].fill_with_random();
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::BlockVector<boba::TensorTrain<tensor_sizes{}.size(), space, data_t>>& test)
{
  checkpoint();
  for (size_t row = 0; row < test.block_size; row++)
  {
    initialize<tensor_sizes>(test({row}));
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::BlockOperator<boba::TensorTrainMatrix<tensor_sizes{}.size(), space, data_t>>& test)
{
  checkpoint();
  for (size_t row = 0; row < test.block_rows; row++)
  {
    for (size_t col = 0; col < test.block_cols; col++)
    {
      initialize<tensor_sizes>(test({row, col}));
    }
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::BlockVector<boba::Tensor<tensor_sizes{}.size(), space, data_t>>& test)
{
  checkpoint();
  for (size_t row = 0; row < test.block_size; row++)
  {
    initialize<tensor_sizes>(test({row}));
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::QuantizedTensorTrain<space, data_t>& test_qtt)
{
  constexpr auto dimension = tensor_sizes{}.size();
  static_assert(dimension > 2, "Must be 3D");
  static_assert(dimension <= 5, "Must be at most 5D");

  auto sizes = ::boba::to_array(tensor_sizes{});
  auto base = sizes[0];
  constexpr auto R1 = 5;
  constexpr auto R2 = 3;
  constexpr auto R3 = (dimension >= 4) ? 3 : 1;
  constexpr auto R4 = (dimension >= 5) ? 2 : 1;
  test_qtt.base = base;
  test_qtt.exponent = dimension;
  test_qtt.cores[0].resize({1, base, R1});
  test_qtt.cores[1].resize({R1, base, R2});
  test_qtt.cores[2].resize({R2, base, (dimension <= 3) ? 1 : R3});
  if constexpr (dimension >= 4)
  {
    test_qtt.cores[3].resize({R3, base, (dimension <= 4) ? 1 : R4});
  }
  if constexpr (dimension >= 5)
  {
    test_qtt.cores[4].resize({R4, base, 1});
  }

  //
  // Fill cores
  //
  for (size_t d = 0; d < dimension; d++)
  {
    test_qtt.cores[d].fill_with_random();
  }
}

template <typename tensor_sizes, typename data_t>
void initialize(::boba::HierarchicalTucker<tensor_sizes{}.size(), space, data_t>& test_HTucker)
{
  constexpr auto dimension = tensor_sizes{}.size();
  static_assert(dimension > 2, "Must be 3D");
  static_assert(dimension <= 5, "Must be at most 5D");

  test_HTucker.fill_with_random();
}

//
// Test runner
//

template <size_t dimension, boba::execution_space array_space, typename data_t>
bool same_array(const boba::Tensor<dimension, array_space, data_t>& A,
                const boba::Tensor<dimension, array_space, data_t>& B)
{
  return A.sizes() == B.sizes() && boba::norm_difference_inf(A, B) <= 0;
}

template <typename object_t>
bool same_sparse_storage(const object_t& A, const object_t& B)
{
  if constexpr (requires { A.cores; })
  {
    for (size_t d = 0; d < A.get_number_cores(); ++d)
    {
      if (!same_sparse_storage(A.cores[d], B.cores[d]))
      {
        return false;
      }
    }
    return true;
  }
  else if constexpr (requires { A.linear_indices(); })
  {
    return A.sizes() == B.sizes() && same_array(A.linear_indices(), B.linear_indices()) &&
           same_array(A.values(), B.values());
  }
  else
  {
    bool equal = same_array(A.m_values, B.m_values);
    if constexpr (requires { A.m_row_offsets; })
    {
      equal = equal && same_array(A.m_row_offsets, B.m_row_offsets);
    }
    if constexpr (requires { A.m_column_indices; })
    {
      equal = equal && same_array(A.m_column_indices, B.m_column_indices);
    }
    if constexpr (requires { A.m_indices; })
    {
      equal = equal && same_array(A.m_indices, B.m_indices);
    }
    if constexpr (requires { A.m_sizes; })
    {
      return equal && A.sizes() == B.sizes();
    }
    else if constexpr (requires { A.m_rows_per_block; })
    {
      return equal && A.m_rows_per_block == B.m_rows_per_block && A.m_cols_per_block == B.m_cols_per_block &&
             A.m_block_grid_rows == B.m_block_grid_rows && A.m_block_grid_cols == B.m_block_grid_cols;
    }
    else if constexpr (requires { A.m_width; })
    {
      return equal && A.shape() == B.shape() && A.m_width == B.m_width;
    }
    else
    {
      return equal && A.shape() == B.shape();
    }
  }
}

template <size_t dimension, typename data_t>
auto make_sparse_tensor(boba::Array<boba::index_t, dimension> sizes)
{
  boba::Tensor<dimension, boba::host_space, data_t> dense(sizes);
  dense.fill_with_random();
  auto sparse = boba::convert_to_SparseTensor(dense, [](data_t, auto indices)
  {
    return indices[0] % 2_z == 0;
  });
  sparse.set(boba::filled_array<dimension>(0_z), data_t{0});
  return sparse;
}

template <typename tensor_sizes, typename data_t>
struct run
{
  using real_data_t = boba::real_type_t<data_t>;

  run(bool& check, const std::string& type_id, real_data_t sampling_tolerance, size_t which_test)
  {
    go(check, type_id, sampling_tolerance, which_test);
  }

  /**
   * @brief Checks I/O round trips against the original objects.
   * @param check Accumulates round-trip failures.
   * @param type_id Scalar label used in filenames.
   * @param sampling_tolerance Maximum accepted reconstruction error.
   * @param which_test Case selector; zero runs all cases.
   * @note Object kinds use distinct filenames so CI cases can run concurrently.
   */
  void go(bool& check, const std::string& type_id, real_data_t sampling_tolerance, size_t which_test)
  {
    //
    // Create data and write to file
    //
    static constexpr size_t dimension = tensor_sizes{}.size();

    checkpoint();
    std::string exe_string = ::boba::name_flag();
    std::string prefix = "file_";
    std::string suffix = type_id + "_" + std::to_string(dimension) + "d" + exe_string;

    std::cout << "dimension = " << dimension << " data_t = " << type_id << std::endl;

    if ((which_test == 0) or (which_test == 1))
    {
      boba_print("\n tensor i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      boba::Tensor<dimension, space, data_t> test(sizes);
      test.rename(prefix + "tensor_" + suffix);
      initialize<tensor_sizes>(test);

      auto error_measurement = [](const auto& A, const auto& B)
      {
        return ::boba::norm_inf(A - B);
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 2))
    {
      boba_print("\n TT i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      boba::TensorTrain<dimension, space, data_t> test(sizes);
      test.rename(prefix + "tt_" + suffix);
      initialize<tensor_sizes>(test);

      auto error_measurement = [](const auto& A, const auto& B)
      {
        return ::boba::norm_inf((A - B).decompress());
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 3))
    {
      boba_print("\n TTM i/o tests");
      auto rows = ::boba::to_array(tensor_sizes{});
      auto cols = rows + 1_z;
      boba::TensorTrainMatrix<dimension, space, data_t> test(rows, cols);
      test.rename(prefix + "ttm_" + suffix);
      initialize<tensor_sizes>(test);

      auto error_measurement = [](const auto& A, const auto& B)
      {
        return ::boba::norm_inf((A - B).decompress());
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 4))
    {
      boba_print("\n Tucker i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      boba::Tucker<dimension, space, data_t> test(sizes);
      test.rename(prefix + "tucker_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [](const auto& A, const auto& B)
      {
        return ::boba::norm_inf((A - B).decompress());
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 5))
    {
      boba_print("\n CPD i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      boba::CanonicalPolyadicDecomposition<dimension, space, double> test(sizes);
      test.rename(prefix + "cpd_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [](const auto& A, const auto& B)
      {
        return ::boba::norm_inf(A.decompress() - B.decompress());
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 6))
    {
      boba_print("\n QTT i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      auto base = sizes[0];

      boba::QuantizedTensorTrain<space, data_t> test(base, dimension);
      test.rename(prefix + "qtt_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [](const auto& A, const auto& B)
      {
        return ::boba::norm_inf(A.decompress() - B.decompress());
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 7))
    {
      boba_print("\n Block vector i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      constexpr size_t block_size = 2;
      ::boba::BlockVector<boba::TensorTrain<dimension, space, data_t>> test(block_size);
      test.rename(prefix + "block_vector_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [block_size](const auto& A, const auto& B)
      {
        real_data_t total_error = 0.0;
        for (size_t row = 0; row < block_size; row++)
        {
          auto error_element = ::boba::norm_inf((A({row}) - B({row})).decompress());
          total_error += error_element;
        }
        return total_error;
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 8))
    {
      boba_print("\n Block operator i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      constexpr size_t block_rows = 2;
      constexpr size_t block_cols = 2;
      ::boba::BlockOperator<boba::TensorTrainMatrix<tensor_sizes{}.size(), space, data_t>> test(block_rows, block_cols);
      test.rename(prefix + "block_operator_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [block_rows, block_cols](const auto& A, const auto& B)
      {
        real_data_t total_error = 0.0;
        for (size_t row = 0; row < block_rows; row++)
        {
          for (size_t col = 0; col < block_cols; col++)
          {
            auto error_element = ::boba::norm_inf((A({row, col}) - B({row, col})).decompress());
            total_error += error_element;
          }
        }
        return total_error;
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 9))
    {
      boba_print("\n Block tensor i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      constexpr size_t block_size = 2;
      ::boba::BlockVector<boba::Tensor<dimension, space, data_t>> test(block_size);
      test.rename(prefix + "block_tensor_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [block_size](const auto& A, const auto& B)
      {
        real_data_t total_error = 0.0;
        for (size_t row = 0; row < block_size; row++)
        {
          auto error_element = ::boba::norm_inf(A({row}) - B({row}));
          total_error += error_element;
        }
        return total_error;
      };

      run_tests(test, error_measurement, check, sampling_tolerance);
    }

    if ((which_test == 0) or (which_test == 10))
    {
      boba_print("\n HTucker i/o tests");
      auto sizes = ::boba::to_array(tensor_sizes{});
      auto dim_tree = ::boba::DimensionTree(boba::BalancedTreeBuilder(dimension));
      ::boba::HierarchicalTucker<dimension, space, data_t> test(sizes, dim_tree);
      test.set_name(prefix + "htucker_" + suffix);
      initialize<tensor_sizes>(test);
      auto error_measurement = [](const auto& A, const auto& B)
      {
        auto error = A - B;

        if constexpr (std::is_floating_point_v<std::remove_cv_t<data_t>>)
        {
          error.orthogonalize();
        }

        return ::boba::norm_inf(error.decompress());
      };

      auto htucker_tolerance = sampling_tolerance;
      // TODO<htucker> This test requires a very high tolerance to pass consistently (otherwise sometimes randomly fails)
      if constexpr ((dimension == 5) && std::is_same_v<std::remove_cv_t<data_t>, boba::complex<float>>)
      {
        htucker_tolerance = real_data_t{3.0e-2};
      }
      run_tests(test, error_measurement, check, htucker_tolerance);
    }

    if ((which_test == 0) or (which_test == 11))
    {
      boba_print("\n Sparse matrix i/o tests");
      run_sparse_matrix_tests<boba::COOMatrix>(prefix + "coo_" + suffix, check);
      run_sparse_matrix_tests<boba::CSRMatrix>(prefix + "csr_" + suffix, check);
      run_sparse_matrix_tests<boba::ELLPACKMatrix>(prefix + "ellpack_" + suffix, check);
      run_sparse_matrix_tests<boba::BCOOMatrix>(prefix + "bcoo_" + suffix, check);
    }

    if ((which_test == 0) or (which_test == 12))
    {
      boba_print("\n Sparse tensor i/o tests");
      const auto sizes = boba::to_array(tensor_sizes{});
      boba::SparseTensor<dimension, space, data_t> test = make_sparse_tensor<dimension, data_t>(sizes);
      test.rename(prefix + "sparse_tensor_" + suffix);
      run_sparse_tests(test, check);
      boba::SparseTensor<dimension, space, data_t> empty(sizes);
      empty.rename(test.name() + "_empty");
      run_sparse_tests(empty, check);
      empty = {};
      empty.rename(test.name() + "_default");
      run_sparse_tests(empty, check);
    }

    if ((which_test == 0) or (which_test == 13))
    {
      boba_print("\n Sparse tensor-train matrix i/o tests");
      const auto rows = boba::to_array(tensor_sizes{});
      const auto cols = rows + 1_z;
      boba::SparseTensorTrainMatrix<dimension, space, data_t> test(rows, cols);
      for (size_t d = 0; d < dimension; ++d)
      {
        const boba::index_t left = d == 0 ? 1_z : 2_z;
        const boba::index_t right = d + 1 == dimension ? 1_z : 2_z;
        test.cores[d] = make_sparse_tensor<4, data_t>({left, rows[d], cols[d], right});
      }
      test.rename(prefix + "sparse_ttm_" + suffix);
      run_sparse_tests(test, check);
      auto block_test = boba::convert_to_BCOOTensorTrainMatrix(test);
      block_test.rename(prefix + "bcoo_ttm_" + suffix);
      run_sparse_tests(block_test, check);
      test.cores[1] = boba::SparseTensor<4, space, data_t>(test.cores[1].sizes());
      test.rename(test.name() + "_empty_core");
      run_sparse_tests(test, check);
      boba::SparseTensorTrainMatrix<dimension, space, data_t> empty(rows, cols);
      empty.rename(test.name() + "_empty");
      run_sparse_tests(empty, check);
      boba::BCOOTensorTrainMatrix<dimension, space, data_t> empty_blocks(rows, cols);
      empty_blocks.rename(block_test.name() + "_empty");
      run_sparse_tests(empty_blocks, check);
      empty = {};
      empty.rename(test.name() + "_default");
      run_sparse_tests(empty, check);
      empty_blocks = {};
      empty_blocks.rename(block_test.name() + "_default");
      run_sparse_tests(empty_blocks, check);
    }
  }

  template <typename object_t>
  void run_sparse_tests(const object_t& test, bool& check, std::string filename = "")
  {
    auto error = [](const object_t& A, const object_t& B)
    {
      return same_sparse_storage(A, B) ? real_data_t{0} : real_data_t{1};
    };
    run_tests(test, error, check, real_data_t{1}, filename);

    if constexpr (requires { test.name(); })
    {
      if (filename.empty())
      {
        filename = test.name();
      }
    }
    auto overwritten = test;
    if constexpr (requires { overwritten.values(); })
    {
      overwritten.values().fill_with_zeros();
    }
    else if constexpr (requires { overwritten.m_values; })
    {
      overwritten.m_values.fill_with_zeros();
    }
    boba::read_from_file(overwritten, filename);
    pass_or_fail_bool(check, same_sparse_storage(overwritten, test));

    const auto working_directory = std::filesystem::current_path();
    if constexpr (!requires { test.name(); })
    {
      const auto default_io_directory = filename + "_default_io";
      std::filesystem::create_directories(default_io_directory);
      std::filesystem::current_path(default_io_directory);
    }
    boba::write_to_file(test);
    boba::read_from_file(overwritten);
    std::filesystem::current_path(working_directory);
    pass_or_fail_bool(check, same_sparse_storage(overwritten, test));
  }

  template <template <boba::execution_space, typename> class matrix_t>
  void run_sparse_matrix_tests(const std::string& filename, bool& check)
  {
    using host_matrix_t = matrix_t<boba::host_space, data_t>;
    host_matrix_t host;
    if constexpr (std::is_same_v<host_matrix_t, boba::BCOOMatrix<boba::host_space, data_t>>)
    {
      host = host_matrix_t(2_z, 3_z, 3_z, 2_z);
      host.m_indices.resize({2_z, 2_z});
      host.m_values.resize({2_z, 3_z, 2_z});
    }
    else
    {
      host = host_matrix_t(6_z, 8_z);
      if constexpr (std::is_same_v<host_matrix_t, boba::COOMatrix<boba::host_space, data_t>>)
      {
        host.m_indices.resize({2_z, 2_z});
        host.m_values.resize({2_z});
      }
      else if constexpr (std::is_same_v<host_matrix_t, boba::CSRMatrix<boba::host_space, data_t>>)
      {
        host.m_column_indices.resize({2_z});
        host.m_values.resize({2_z});
        auto offsets = host.m_row_offsets.view();
        for (boba::index_t row = 1; row <= host.rows(); ++row)
        {
          offsets(row) = row < 3_z ? 1 : 2;
        }
      }
      else
      {
        host = host_matrix_t(6_z, 8_z, 3_z);
      }
    }
    host.m_values.fill_with_zeros();
    auto values = host.m_values.view();
    values(0) = data_t{3};
    if constexpr (requires { host.m_indices; })
    {
      auto indices = host.m_indices.view();
      indices({0_z, 0_z}) = 2_z;
      indices({0_z, 1_z}) = 1_z;
      indices({1_z, 0_z}) = 0_z;
      indices({1_z, 1_z}) = 0_z;
    }
    else
    {
      auto indices = host.m_column_indices.view();
      if constexpr (requires { host.m_width; })
      {
        indices({0_z, 0_z}) = 7;
        indices({2_z, 0_z}) = 1;
      }
      else
      {
        indices(0_z) = 7;
        indices(1_z) = 1;
      }
    }
    matrix_t<space, data_t> test(host);
    run_sparse_tests(test, check, filename);

    if constexpr (requires { host.m_rows_per_block; })
    {
      host = host_matrix_t(2_z, 3_z, 3_z, 2_z);
    }
    else
    {
      host = host_matrix_t(6_z, 8_z);
    }
    test = host;
    run_sparse_tests(test, check, filename + "_empty");
    test = matrix_t<space, data_t>{};
    run_sparse_tests(test, check, filename + "_default");
  }

  template <typename test_object_t>
  void run_tests(const test_object_t& test_object, auto error_measurement_function, bool& check, real_data_t sampling_tolerance, std::string name = "")
  {
    ::boba::TicToc<tictoc_units> timer;

    if constexpr (requires { test_object.name(); })
    {
      if (name.empty())
      {
        name = test_object.name();
      }
    }
    checkpoint();
    {
      {
        boba_print("Testing writer...");
        timer.tic();
        boba::write_to_file(test_object, name);
        timer.end_and_print("write_to_file");
      }
      if constexpr (boba::is_boba_MATLAB_enabled())
      {
        boba_print("Testing MATLAB mat file writer");
        timer.tic();
        boba::write_to_mat_file(test_object, name);
        timer.end_and_print("write_to_file matlab");
      }
      if constexpr (boba::is_boba_hdf5_enabled())
      {
        std::cout << "Testing hdf5 writer" << std::endl;
        timer.tic();
        std::string filename = name + ".hdf5";
        boba::write_to_hdf5_file(test_object, filename, name);
        boba::detail::HDF5File test_file(filename, "rw");
        test_file.write_int("test_int", 4);
        timer.end_and_print("write_to_file hdf5");
      }
    }

    //
    // Read from file
    //
    {
      boba_print("Testing boba reader...");
      test_object_t test_io;
      timer.tic();
      boba::read_from_file(test_io, name);
      timer.end_and_print("read_from_file");
      timer.tic();
      auto discrepancy = error_measurement_function(test_io, test_object);
      timer.end_and_print("verify io");

      pass_or_fail(check, discrepancy, sampling_tolerance);
    }
    if constexpr (boba::is_boba_MATLAB_enabled())
    {
      boba_print("Testing MATLAB mat file read/write.");
      test_object_t test_matlab;
      timer.tic();
      boba::read_from_mat_file(test_matlab, name);
      timer.end_and_print("read_from_file matlab");
      timer.tic();
      auto discrepancy = error_measurement_function(test_matlab, test_object);
      timer.end_and_print("verify read_from_file matlab");
      pass_or_fail(check, discrepancy, sampling_tolerance);
    }
    if constexpr (boba::is_boba_hdf5_enabled())
    {
      boba_print("Testing hdf5 file read/write.");
      test_object_t test_h5;
      timer.tic();
      std::string filename = name + ".hdf5";
      boba::read_from_hdf5_file(test_h5, filename, name);
      timer.end_and_print("read_from_file hdf5");
      timer.tic();
      auto discrepancy = error_measurement_function(test_h5, test_object);
      timer.end_and_print("verify read_from_file hdf5");
      pass_or_fail(check, discrepancy, sampling_tolerance);
      boba::detail::HDF5File test_file(filename, "r");
      auto test_int = test_file.read_int("test_int");
      pass_or_fail(check, static_cast<double>(test_int - 4), 1.0e-13);
    }
  }
};

//
//
//
int main(int argc, char* argv[])
{

  boba::splash();
  boba::init();
  std::cout << "Tests for tensor train io" << std::endl;

  BOBA_CALI_EXTERNAL_MARK

  bool check = true;

  checkpoint();

  using tensor_sizes_5d = boba::StaticArray<size_t, 3, 2, 2, 1, 2>;
  using tensor_sizes_4d = boba::StaticArray<size_t, 3, 3, 1, 2>;
  using tensor_sizes_3d = boba::StaticArray<size_t, 5, 4, 6>;

  size_t which_data_type = 0;
  size_t run_dimension = 0;
  size_t which_test = 0;

  ::boba::argparser args(argc, argv);

  args.add_optional_argument(which_data_type,
                             "-t",
                             "--datatype",
                             "Data type (1 = float, 2 = complex_float, 3 = double, 4 = complex_double, 0 = all.");

  args.add_optional_argument(run_dimension,
                             "-d",
                             "--dimension",
                             "Table dimensionality.");

  args.add_optional_argument(which_test,
                             "-w",
                             "--which",
                             "Pick which test (11 = sparse matrices, 12 = sparse tensor, 13 = sparse tensor-train matrix).");

  args.parse_check();

  if ((run_dimension == 3_z) or (run_dimension == 0_z))
  {
    if ((which_data_type == 1_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_3d, float>(check, "float", 1.0e-03f, which_test);
    }

    if ((which_data_type == 2_z) or (which_data_type == 0_z))
    {
#ifdef BOBA_CPU
      run<tensor_sizes_3d, boba::complex<float>>(check, "complex_float", 1.0e-03f, which_test);
#else
      boba_error("Complex IO is not yet supported on GPU");
#endif
    }

    if ((which_data_type == 3_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_3d, double>(check, "double", 1.0e-10, which_test);
    }

    if ((which_data_type == 4_z) or (which_data_type == 0_z))
    {
#ifdef BOBA_CPU
      run<tensor_sizes_3d, boba::complex<double>>(check, "complex_double", 1.0e-10, which_test);
#else
      boba_error("Complex IO is not yet supported on GPU");
#endif
    }

    if ((which_data_type == 5_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_3d, size_t>(check, "size_t", 1, which_test);
    }

    if ((which_data_type == 6_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_3d, int>(check, "int", 1, which_test);
    }
  }

  if ((run_dimension == 4_z) or (run_dimension == 0_z))
  {
    if ((which_data_type == 1_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_4d, float>(check, "float", 1.0e-03f, which_test);
    }

    if ((which_data_type == 2_z) or (which_data_type == 0_z))
    {
#ifdef BOBA_CPU
      run<tensor_sizes_4d, boba::complex<float>>(check, "complex_float", 1.0e-03f, which_test);
#else
      boba_error("Complex IO is not yet supported on GPU");
#endif
    }

    if ((which_data_type == 3_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_4d, double>(check, "double", 1.0e-10, which_test);
    }

    if ((which_data_type == 4_z) or (which_data_type == 0_z))
    {
#ifdef BOBA_CPU
      run<tensor_sizes_4d, boba::complex<double>>(check, "complex_double", 1.0e-10, which_test);
#else
      boba_error("Complex IO is not yet supported on GPU");
#endif
    }

    if ((which_data_type == 5_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_4d, size_t>(check, "size_t", 1, which_test);
    }

    if ((which_data_type == 6_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_4d, int>(check, "int", 1, which_test);
    }
  }

  if ((run_dimension == 5_z) or (run_dimension == 0_z))
  {
    if ((which_data_type == 1_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_5d, float>(check, "float", 1.0e-03f, which_test);
    }

    if ((which_data_type == 2_z) or (which_data_type == 0_z))
    {
#ifdef BOBA_CPU
      run<tensor_sizes_5d, boba::complex<float>>(check, "complex_float", 1.0e-03f, which_test);
#else
      boba_error("Complex IO is not yet supported on GPU");
#endif
    }

    if ((which_data_type == 3_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_5d, double>(check, "double", 1.0e-10, which_test);
    }

    if ((which_data_type == 4_z) or (which_data_type == 0_z))
    {
#ifdef BOBA_CPU
      run<tensor_sizes_5d, boba::complex<double>>(check, "complex_double", 1.0e-10, which_test);
#else
      boba_error("Complex IO is not yet supported on GPU");
#endif
    }

    if ((which_data_type == 5_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_5d, size_t>(check, "size_t", 1, which_test);
    }

    if ((which_data_type == 6_z) or (which_data_type == 0_z))
    {
      run<tensor_sizes_5d, int>(check, "int", 1, which_test);
    }
  }

  boba::finalize();
  return final_check(check);
}
