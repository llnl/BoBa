// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

#include <BOBA/boba.hpp>
#include <iostream>
#include <string>

constexpr boba::execution_space space = boba::default_execution_space;

static_assert([]
{
  constexpr ::boba::Array<char, 2> labels_A{'i', 'k'};
  constexpr ::boba::Array<char, 2> labels_B{'k', 'j'};
  constexpr auto common = ::boba::get_common_labels<1>({'i', 'k'}, {'k', 'j'});
  constexpr auto explicit_common = ::boba::get_common_labels<1, 2, 2>({'i', 'k'}, {'k', 'j'});
  static_assert(::boba::get_common_labels<1>({'i', 'k'}, labels_B)[0] == 'k');
  static_assert(::boba::get_common_labels<1>(labels_A, {'k', 'j'})[0] == 'k');
  constexpr auto indices_A = ::boba::get_label_indices({'i', 'k'}, common);
  constexpr auto indices_B = ::boba::get_label_indices({'k', 'j'}, common);
  static_assert(::boba::get_label_indices({'i', 'k'}, {'k'})[0] == 1);
  static_assert(::boba::get_label_indices(labels_A, {'k'})[0] == 1);
  constexpr auto uncontracted = ::boba::get_uncontracted_labels(
    {'i', 'k'}, indices_A, {'k', 'j'}, indices_B);
  static_assert(::boba::get_uncontracted_labels({'i', 'k'}, indices_A, labels_B, indices_B)[0] == 'i');
  static_assert(::boba::get_uncontracted_labels(labels_A, indices_A, {'k', 'j'}, indices_B)[1] == 'j');
  constexpr auto missing = ::boba::get_missing_labels({'i', 'k'}, {'i'});
  static_assert(::boba::get_missing_labels({'i', 'k'}, common)[0] == 'i');
  static_assert(::boba::get_missing_labels(labels_A, {'i'})[0] == 'k');
  constexpr auto permuted = ::boba::permute({'i', 'j'}, ::boba::Array<double, 2>{2.0, 3.0}, {'j', 'i'});
  constexpr auto permuted_labels = ::boba::permute({'i', 'j'}, uncontracted, {'j', 'i'});
  constexpr auto no_common = ::boba::get_common_labels<0>({'i', 'k'}, {'j', 'l'});
  constexpr auto no_missing = ::boba::get_missing_labels({'i', 'k'}, {'k', 'i'});
  constexpr auto no_indices = ::boba::get_label_indices<0>({'i', 'k'}, {});
  constexpr auto no_uncontracted = ::boba::get_uncontracted_labels<1>({'i'}, {0}, {'i'}, {0});
  return common[0] == 'k' && explicit_common[0] == 'k' && indices_A[0] == 1 && indices_B[0] == 0 &&
         uncontracted[0] == 'i' && uncontracted[1] == 'j' && missing[0] == 'k' &&
         permuted[0] > 2.9 && permuted[0] < 3.1 && permuted[1] > 1.9 && permuted[1] < 2.1 &&
         permuted_labels[0] == 'j' && permuted_labels[1] == 'i' &&
         no_common.empty() && no_missing.empty() && no_indices.empty() && no_uncontracted.empty();
}());

template <typename Label>
concept tensor_label_type = requires(
  ::boba::Array<Label, 2> labels,
  ::boba::Array<Label, 1> output_labels,
  ::boba::Tensor<2, space, double>& tensor)
{
  ::boba::permute(labels, tensor, labels);
  ::boba::tensor_reduction<1>(labels, tensor, output_labels);
  ::boba::tensor_contraction<1>(labels, tensor, labels, tensor, labels);
};

static_assert(tensor_label_type<char>);
static_assert(not(tensor_label_type<int>));
static_assert(not(tensor_label_type<std::string>));

template <typename Label>
concept helper_label_type = requires(const Label (&labels)[2])
{
  ::boba::get_common_labels<1>(labels, labels);
  ::boba::get_label_indices(labels, labels);
  ::boba::get_missing_labels(labels, labels);
  ::boba::get_uncontracted_labels<1>(labels, {0}, labels, {0});
};

static_assert(helper_label_type<char>);
static_assert(not(helper_label_type<int>));
static_assert(not(helper_label_type<std::string>));

void test_tensor_label_apis(bool& check)
{
  ::boba::Tensor<2, space, double> tensor_A({2, 3});
  ::boba::Tensor<2, space, double> tensor_B({3, 4});
  auto view_A = tensor_A.view();
  auto view_B = tensor_B.view();
  ::boba::loop<space, 1>(0_z, view_A.size(), [=] __boba_host_device__(size_t index)
  {
    auto mid = view_A.multiindex(index);
    view_A(index) = 1.0 + static_cast<double>(mid[0]) + 2.0 * static_cast<double>(mid[1]);
  });
  ::boba::loop<space, 1>(0_z, view_B.size(), [=] __boba_host_device__(size_t index)
  {
    auto mid = view_B.multiindex(index);
    view_B(index) = 2.0 + 3.0 * static_cast<double>(mid[0]) + static_cast<double>(mid[1]);
  });

  auto permuted = tensor_A;
  ::boba::permute({'i', 'k'}, permuted, {'k', 'i'});
  auto reduced = ::boba::tensor_reduction<1>({'i', 'k'}, tensor_A, {'i'});
  auto contracted = ::boba::tensor_contraction<1>({'i', 'k'}, tensor_A, {'k', 'j'}, tensor_B, {'j', 'i'});
  pass_or_fail_bool(check, (permuted.sizes() == ::boba::Array<size_t, 2>{3, 2}));
  pass_or_fail_bool(check, (reduced.sizes() == ::boba::Array<size_t, 1>{2}));
  pass_or_fail_bool(check, (contracted.sizes() == ::boba::Array<size_t, 2>{4, 2}));

  ::boba::Tensor<2, ::boba::host_space, double> host_permuted(permuted);
  ::boba::Tensor<1, ::boba::host_space, double> host_reduced(reduced);
  ::boba::Tensor<2, ::boba::host_space, double> host_contracted(contracted);
  auto permuted_view = host_permuted.const_view();
  auto reduced_view = host_reduced.const_view();
  auto contracted_view = host_contracted.const_view();
  for (size_t i = 0; i < 2; i++)
  {
    double expected_reduction = 0.0;
    for (size_t k = 0; k < 3; k++)
    {
      double value_A = 1.0 + static_cast<double>(i) + 2.0 * static_cast<double>(k);
      pass_or_fail(check, ::boba::abs(permuted_view({k, i}) - value_A), 1.0e-13);
      expected_reduction += value_A;
    }
    pass_or_fail(check, ::boba::abs(reduced_view(i) - expected_reduction), 1.0e-13);
    for (size_t j = 0; j < 4; j++)
    {
      double expected_contraction = 0.0;
      for (size_t k = 0; k < 3; k++)
      {
        double value_A = 1.0 + static_cast<double>(i) + 2.0 * static_cast<double>(k);
        double value_B = 2.0 + 3.0 * static_cast<double>(k) + static_cast<double>(j);
        expected_contraction += value_A * value_B;
      }
      pass_or_fail(check, ::boba::abs(contracted_view({j, i}) - expected_contraction), 1.0e-13);
    }
  }
}

int main()
{
  boba::splash();
  boba::init();
  std::cout << "Tests for constexpr einsum labels." << std::endl;

  bool check = true;
  test_tensor_label_apis(check);

  boba::finalize();
  return final_check(check);
}
