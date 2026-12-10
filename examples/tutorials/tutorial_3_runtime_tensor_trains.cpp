// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../tests/common.hpp"

/*
  Mirrors tutorial_3_tensor_trains: compression, core access, sparsity versus
  low rank, and coordinate ordering. Also demonstrates changing order at runtime.
*/

constexpr boba::execution_space space = boba::default_execution_space;
using runtime_tt = boba::TensorTrain<0, space, double>;

int main(int argc, char* argv[])
{
  boba::splash();
  boba::init();
  BOBA_CALI_EXTERNAL_MARK
  bool check = true;
  size_t order = 3;
  size_t resolution = 8;
  boba::argparser args(argc, argv);
  args.add_optional_argument(order, "-d", "--dimension", "Number of physical axes, chosen at runtime.");
  args.add_optional_argument(resolution, "-n", "--resolution", "Extent of each physical axis (at least two).");
  args.parse_check();
  boba_always_assert_positive(order, "A train needs at least one physical axis");
  boba_always_assert_ge(resolution, 2_z, "Examples need at least two entries per axis");

  {
    boba_print("Compressing a tensor whose order comes from the command line");
    const std::vector<boba::index_t> sizes(order, resolution);
    runtime_tt train(sizes);

    // Runtime dense data is a vector. Physical axis zero varies fastest.
    boba::Vector<space, double> dense({static_cast<size_t>(train.get_full_size())});
    dense.fill_with(1.0);
    train.compress(dense);
    boba_print(train.get_dimension());
    boba_print(train.sizes());
    boba_print(train.ranks_string());
    boba_print(train.compression_rate());
    boba_print(dense.get_number_elements());
    boba_print(train.get_number_elements());
    pass_or_fail(check, boba::norm_difference_inf(train.decompress(), dense), 1.0e-10);

    runtime_tt constant(sizes);
    constant.fill_with(1.0);
    pass_or_fail(check, boba::norm_frobenius(train - constant), 1.0e-10);

    boba_print("Cores are ordinary three-dimensional tensors");
    train.fill_with(1.0);
    auto first_core = train.cores[0].view();
    boba::loop<space, 3>(first_core.sizes(), [=] __boba_host_device__(boba::Array<size_t, 3> mid)
    {
      first_core(mid) = static_cast<double>(mid[1]);
    });
    train.cores[0].print();
    std::vector<size_t> indices(order, 0);
    indices[0] = resolution - 1;
    pass_or_fail(check, train.unroll_value(indices) - static_cast<double>(resolution - 1), 1.0e-10);

    boba_print("The same arithmetic, rounding, and elementwise functions work at runtime order");
    auto squared = boba::elementwise_square(train);
    squared.round();
    const auto flat_values = train.decompress();
    pass_or_fail(check, boba::norm_difference_inf(squared.decompress(), boba::elementwise_product(flat_values, flat_values)), 1.0e-10);
    const auto summed = boba::sum_and_round({train, train});
    pass_or_fail(check, boba::norm_difference_inf(summed.decompress(), 2.0 * flat_values), 1.0e-10);

    // Insert a unit-size physical axis and merge it back without changing the data.
    const auto inserted = train.insert_dimension(1);
    const auto restored = inserted.partial_decompress(1);
    boba_print(inserted.get_dimension());
    boba_print(restored.get_dimension());
    pass_or_fail(check, boba::norm_difference_inf(restored.decompress(), flat_values), 1.0e-10);

    auto start = std::vector<size_t>(order, 0);
    auto end = sizes;
    end[0] = 2;
    const auto crop = train.unroll_subtensor(start, end);
    boba_print(crop.size());

    // Chunking limits the amount of dense data needed by a nonlinear function.
    auto chunks = std::vector<size_t>(order, 1);
    chunks[0] = 2;
    const auto shifted_square = train.apply_function_elementwise(
      [] __boba_host_device__(double x) { return x * x + 1.0; }, chunks);
    pass_or_fail(check, boba::norm_difference_inf(shifted_square.decompress(), squared.decompress() + dense), 1.0e-10);

    // The same object can be reinitialized with a different order and shape.
    train.resize({2, 3});
    train.fill_with(2.0);
    boba_print(train.get_dimension());
    boba_print(train.sizes());
    pass_or_fail(check, train.unroll_value({1, 2}) - 2.0, 1.0e-10);
  }

  {
    boba_print("Sparse versus low rank: an identity tensor still has full rank");
    boba::Tensor<2, space, double> identity({resolution, resolution});
    auto identity_view = identity.view();
    boba::loop<space, 2>(identity.sizes(), [=] __boba_host_device__(boba::Array<size_t, 2> mid)
    {
      identity_view(mid) = mid[0] == mid[1] ? 1.0 : 0.0;
    });

    // A shaped dense tensor can be compressed directly after setting runtime extents.
    const auto train = boba::compress_to_TensorTrain(identity, std::vector<size_t>{resolution, resolution});
    const auto fixed = boba::compress_to_TensorTrain(identity);
    boba::Vector<space, double> expected({identity.size()});
    expected.reshape(identity);
    boba_print(identity.number_nonzeros());
    boba_print(train.get_number_elements());
    boba_print(train.ranks_string());
    boba_print(train.compression_rate());
    pass_or_fail_bool(check, train.get_ranks_right(0) == resolution);
    pass_or_fail(check, boba::norm_difference_inf(train.decompress(), expected), 1.0e-10);
    expected.reshape(fixed.decompress());
    pass_or_fail(check, boba::norm_difference_inf(train.decompress(), expected), 1.0e-10);
  }

  {
    boba_print("Coordinate ordering affects runtime and fixed-order trains in the same way");
    boba::Tensor<3, space, double> tensor({8, 6, 10});
    auto tensor_view = tensor.view();
    boba::loop<space, 3>(tensor.sizes(), [=] __boba_host_device__(boba::Array<size_t, 3> mid)
    {
      const double x = static_cast<double>(mid[0]) / static_cast<double>(tensor_view.sizes(0));
      const double z = static_cast<double>(mid[2]) / static_cast<double>(tensor_view.sizes(2));
      tensor_view(mid) = x * z + x * x * z * z + x * x * x * z * z * z;
    });

    const auto tensor_sizes = tensor.sizes();
    const auto train = boba::compress_to_TensorTrain(tensor, std::vector<size_t>(tensor_sizes.begin(), tensor_sizes.end()));
    boba_print(train.ranks_string());
    boba_print(train.get_number_elements());

    auto permuted_tensor = tensor;
    boba::permute({'x', 'y', 'z'}, permuted_tensor, {'x', 'z', 'y'});
    const auto permuted_sizes = permuted_tensor.sizes();
    const auto permuted = boba::compress_to_TensorTrain(permuted_tensor, std::vector<size_t>(permuted_sizes.begin(), permuted_sizes.end()));
    boba_print(permuted.ranks_string());
    boba_print(permuted.get_number_elements());
    pass_or_fail_bool(check, permuted.get_number_elements() < train.get_number_elements());

    const auto fixed = boba::compress_to_TensorTrain(permuted_tensor);
    boba::Vector<space, double> expected({permuted_tensor.size()});
    expected.reshape(fixed.decompress());
    pass_or_fail(check, boba::norm_difference_inf(permuted.decompress(), expected), 1.0e-10);

    // The existing dense permutation search can also guide runtime TT construction.
    const auto [optimal_order, optimal_fixed] = boba::find_optimal_tensor_permutation(tensor, train.svd_tolerance_relative, false);
    boba_print(optimal_order);
    const auto optimal_sizes = optimal_fixed.sizes();
    runtime_tt optimal(std::vector<size_t>(optimal_sizes.begin(), optimal_sizes.end()));
    expected.reshape(optimal_fixed.decompress());
    optimal.compress(expected);
    pass_or_fail(check, boba::norm_difference_inf(optimal.decompress(), expected), 1.0e-10);
  }

  {
    boba_print("Rank-one trains can be built from a runtime-length sequence of vectors");
    std::vector<boba::Vector<space, double>> factors;
    factors.emplace_back(boba::Array<size_t, 1>{3});
    factors.emplace_back(boba::Array<size_t, 1>{4});
    factors[0].fill_with(2.0);
    factors[1].fill_with(3.0);
    const auto train = boba::make_tt_from_vectors(factors);
    boba_print(train.sizes());
    boba_print(train.ranks_string());
    pass_or_fail(check, train.unroll_value({1, 2}) - 6.0, 1.0e-10);
  }

  boba::finalize();
  return final_check(check);
}
