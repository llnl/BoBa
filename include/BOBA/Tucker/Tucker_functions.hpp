// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/boba.hpp"

namespace boba
{

// -------------------------------------------------------------------------
// NaN checks
// -------------------------------------------------------------------------

template <size_t dimension, ::boba::execution_space space, typename data_t>
void nan_check(Tucker<dimension, space, data_t> const& tucker)
{
  for (size_t d = 0; d < dimension; d++)
  {
    ::boba::nan_check(tucker.cores[d]);
  }
  ::boba::nan_check(tucker.R_core);
}

// -------------------------------------------------------------------------------------
// Section: Cumulative sum (CDF)
// -------------------------------------------------------------------------------------

/**
 * \brief Computes the multi-dimensional cumulative sum of a Tucker tensor (a discrete CDF over bins).
 *
 * For a Tucker decomposition representing `pdf(i)`, this returns a Tucker decomposition representing
 * `cdf(j) = sum_{i<=j} pdf(i)` (axis-aligned lower-orthant cumulative sum).
 *
 * The returned Tucker is computed by replacing each factor matrix column with its 1D prefix sum
 * along the physical index; the Tucker core is unchanged.
 */
template <size_t dimension, ::boba::execution_space space, typename data_t>
Tucker<dimension, space, data_t>
cumulative_sum(const Tucker<dimension, space, data_t>& pdf)
{
  BOBA_CALI_MARK

  Tucker<dimension, space, data_t> cdf(pdf);
  cdf.rename(pdf.name() + "_cumulative_sum");

  for (size_t d = 0; d < dimension; ++d)
  {
    auto core_view = cdf.cores[d].view();
    const index_t rows = cdf.cores[d].rows();
    const index_t cols = cdf.cores[d].cols();

    ::boba::detail::loop<space>(0_z, static_cast<size_t>(cols), [=] __boba_host_device__(size_t r)
    {
      const auto rr = static_cast<index_t>(r);
      for (index_t i = 1; i < rows; ++i)
      {
        core_view({i, rr}) += core_view({i - 1, rr});
      }
    });
  }

  return cdf;
}

// -------------------------------------------------------------------------------------
// Section: Linear prefix sum
// -------------------------------------------------------------------------------------

/**
 * \brief Computes the inclusive prefix sum in the represented tensor's linear storage order.
 *
 * Dimension zero is the fastest-varying dimension. Term `d` uses full column sums in
 * earlier modes, an inclusive prefix for `d == 0` or an exclusive prefix otherwise in
 * mode `d`, and original factors in later modes. Each factor or prefix column is stored
 * once. Full column sums are contracted into the central core, sharing one constant
 * basis vector per mode that precedes the last mode.
 *
 * For two factors `A` and `B`, the terms use `(inclusive_prefix(A), B)` and
 * `(full_sum(A), exclusive_prefix(B))`, both with the original central core.
 * Here `full_sum(A)` repeats each column's sum along the physical index.
 *
 * The result is formed without decompression or rounding. For `dimension > 1`, the
 * stored mode ranks are `r_0 + 1`, `2*r_d + 1` in interior modes, and `2*r_last`.
 * The 1D rank is unchanged. The central core therefore has
 * `(r_0 + 1) * prod_{0<d<last}(2*r_d + 1) * (2*r_last)` entries, compared with
 * `dimension^dimension * prod_d(r_d)` when adding separate Tucker terms.
 * Call `round()` explicitly if further compression is desired.
 */
template <size_t dimension, ::boba::execution_space space, typename data_t>
Tucker<dimension, space, data_t>
linear_prefix_sum(const Tucker<dimension, space, data_t>& input)
{
  BOBA_CALI_MARK

  Tucker<dimension, space, data_t> output;
  output.max_ranks = input.max_ranks;
  output.svd_tolerance_relative = input.svd_tolerance_relative;
  output.svd_tolerance_absolute = input.svd_tolerance_absolute;

  const auto input_ranks = input.ranks();
  Array<index_t, dimension> output_ranks;
  Array<index_t, dimension> prefix_offsets;
  Array<index_t, dimension> constant_columns;
  Array<Vector<space, data_t>, dimension> full_sums;

  for (size_t d = 0; d < dimension; ++d)
  {
    const index_t rank = input_ranks[d];
    const index_t rows = input.cores[d].rows();
    const bool inclusive = d == 0;
    const bool has_constant = d + 1 < dimension;
    const index_t prefix_offset = inclusive ? 0_z : rank;
    const index_t constant_column = prefix_offset + rank;
    prefix_offsets[d] = prefix_offset;
    constant_columns[d] = constant_column;
    output_ranks[d] = constant_column + (has_constant ? 1_z : 0_z);
    output.cores[d].resize({rows, output_ranks[d]});
    full_sums[d].resize(rank);
    auto basis_view = output.cores[d].view();
    auto sums_view = full_sums[d].view();
    const auto input_view = input.cores[d].const_view();

    ::boba::loop<space, 1>(rank, [=] __boba_host_device__(size_t r)
    {
      data_t prefix{};
      for (index_t i = 0; i < rows; ++i)
      {
        const data_t value = input_view({i, r});
        if (!inclusive)
        {
          basis_view({i, r}) = value;
        }
        basis_view({i, prefix_offset + r}) = inclusive ? prefix + value : prefix;
        prefix += value;
      }
      sums_view(r) = prefix;
    });

    if (has_constant)
    {
      ::boba::loop<space, 1>(rows, [=] __boba_host_device__(size_t i)
      {
        basis_view({i, constant_column}) = data_t{1};
      });
    }
  }

  output.R_core.resize(output_ranks);
  output.R_core.fill_with_zeros();
  auto output_core_view = output.R_core.view();
  Tensor<dimension, space, data_t> contracted_core;

  for (size_t d = 0; d < dimension; ++d)
  {
    const auto term_core_view = d == 0 ? input.R_core.const_view() : contracted_core.const_view();

    // Earlier modes use the shared constant column; this mode uses its prefix block.
    // These index regions are disjoint across terms, so no atomic accumulation is needed.
    ::boba::loop<space, 1>(term_core_view.size(), [=] __boba_host_device__(size_t i)
    {
      auto core_index = term_core_view.multiindex(i);
      for (size_t k = 0; k < d; ++k)
      {
        core_index[k] = constant_columns[k];
      }
      core_index[d] += prefix_offsets[d];
      output_core_view(core_index) = term_core_view(i);
    });

    if (d + 1 < dimension)
    {
      auto contracted_sizes = term_core_view.sizes();
      contracted_sizes[d] = 1;
      Tensor<dimension, space, data_t> next_core(contracted_sizes);
      auto next_core_view = next_core.view();
      const auto sums_view = full_sums[d].const_view();
      const index_t rank = input_ranks[d];
      ::boba::loop<space, 1>(next_core_view.size(), [=] __boba_host_device__(size_t i)
      {
        auto core_index = next_core_view.multiindex(i);
        data_t coefficient{};
        for (index_t r = 0; r < rank; ++r)
        {
          core_index[d] = r;
          coefficient += term_core_view(core_index) * sums_view(r);
        }
        next_core_view(i) = coefficient;
      });
      contracted_core = std::move(next_core);
    }
  }

  output.rename(input.name() + "_linear_prefix_sum");
  return output;
}

// -------------------------------------------------------------------------
// norms
// -------------------------------------------------------------------------

/**
 * \brief Frobenius norm of the Tucker tensor in the sense of vectors.
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
auto norm_frobenius(Tucker<dimension, space, data_t> const& tucker)
{
  BOBA_CALI_MARK
  const auto product = tucker.inner_product(tucker);
  const auto abs_product = boba::abs(product);
  return boba::sqrt(abs_product);
}

// -------------------------------------------------------------------------
// sum and round
// -------------------------------------------------------------------------

/**
 * @brief Computes the sum of a sequence of Tucker tensors,
 * rounding after each addition.
 *
 * Each tensor in @p sequence is added to an accumulator, followed by a rounding
 * operation to maintain a low-rank representation.
 *
 * @tparam dimension  Number of tensor dimensions.
 * @tparam space      Execution space (e.g., host or device).
 * @tparam data_t  Value type for tensor entries.
 * @param sequence std::span of HierarchicalTucker tensors to be summed and rounded.
 * @return A new Tucker tensor representing the accumulated and rounded result.
 */
template <size_t dimension, ::boba::execution_space space, typename data_t>
Tucker<dimension, space, data_t>
sum_and_round(std::span<const Tucker<dimension, space, data_t>> sequence)
{
  using tucker_t = Tucker<dimension, space, data_t>;

  boba_always_assert(!sequence.empty(), "Cannot perform sum_and_round on an empty sequence.");

  // Use the first tensor to infer shape
  const auto& first = sequence.front();
  tucker_t output(first.sizes());

  for (const auto& item : sequence)
  {
    output += item;
    output.round();
  }

  return output;
}

/**
 * @brief Lightweight adapter for converting std::vector into std::span for
 * addition and rounding.
 *
 * @tparam dimension  Number of tensor dimensions.
 * @tparam space      Execution space.
 * @tparam data_t  Value type for tensor entries.
 * @param sequence std::vector of Tucker tensors to be summed and rounded.
 * @return A new Tucker tensor representing the accumulated and rounded result.
 */
template <size_t dimension, ::boba::execution_space space, typename data_t>
Tucker<dimension, space, data_t>
sum_and_round(const std::vector<Tucker<dimension, space, data_t>>& sequence)
{
  using tucker_t = Tucker<dimension, space, data_t>;
  return sum_and_round(std::span<const tucker_t>{sequence});
}

/**
 * @brief Lightweight adapter for converting std::initializer_list into
 * std::span for addition and rounding.
 *
 * @note This overload is convenient, but it may copy the input tensors into the
 * initializer-list backing array. Prefer the std::span or std::vector overloads
 * for performance-sensitive code.
 *
 * @tparam dimension  Number of tensor dimensions.
 * @tparam space      Execution space.
 * @tparam data_t  Value type for tensor entries.
 * @param sequence Initializer list of Tucker tensors to be summed and rounded.
 * @return A new Tucker tensor representing the accumulated and rounded result.
 */
template <size_t dimension, ::boba::execution_space space, typename data_t>
Tucker<dimension, space, data_t>
sum_and_round(const std::initializer_list<Tucker<dimension, space, data_t>> sequence)
{
  using tucker_t = Tucker<dimension, space, data_t>;
  return sum_and_round(std::span<const tucker_t>{sequence.begin(), sequence.size()});
}

// -------------------------------------------------------------------------------------
// Section: Norm differences
// -------------------------------------------------------------------------------------

/**
 * \brief Compute the Frobenius norm difference between two Tucker tensors.
 *
 * \param[in] tucker_A first Tucker tensor
 * \param[in] tucker_B second Tucker tensor
 * \return Frobenius norm of the difference
 */

template <size_t dimension, execution_space space, typename data_t>
auto norm_difference_frobenius(
  Tucker<dimension, space, data_t> const& tucker_A,
  Tucker<dimension, space, data_t> const& tucker_B)
{
  BOBA_CALI_MARK
  checkpoint();
  Tucker<dimension, space, data_t> temp = tucker_A - tucker_B;
  checkpoint();
  temp.rename("norm_difference_temp");
  temp.round();
  data_t diff_frobenius = ::boba::norm_frobenius(temp);
  return diff_frobenius;
}

// -------------------------------------------------------------------------------------
// Section: Multiply
// -------------------------------------------------------------------------------------

/**
 * \brief Perform the elementwise product of two Tucker tensors.
 *
 * \param[in] tucker_A first Tucker tensor
 * \param[in] tucker_B second Tucker tensor
 * \return Tucker tensor containing the Hadamard product
 */

template <size_t dimension, execution_space space, typename data_t>
Tucker<dimension, space, data_t> elementwise_product(
  Tucker<dimension, space, data_t> const& tucker_A,
  Tucker<dimension, space, data_t> const& tucker_B)
{
  BOBA_CALI_MARK

  Tucker<dimension, space, data_t> output;

  for (size_t d = 0; d < dimension; d++)
  {
    auto new_core = mode_n_tensor_product(tucker_A.cores[d], tucker_B.cores[d], 1);
    output.cores[d] = new_core;
  }

  auto new_R_core = tensor_product(tucker_A.R_core, tucker_B.R_core);
  output.R_core = new_R_core;
  return output;
}

// -------------------------------------------------------------------------------------
// Section: Inner product
// -------------------------------------------------------------------------------------

/**
 * \brief Compute the inner product of two Tucker tensors.
 *
 * \param[in] tuck_A first Tucker tensor
 * \param[in] tuck_B second Tucker tensor
 * \return inner product of the two inputs
 */

template <size_t dimension, execution_space space, typename data_t>
data_t inner_product(
  Tucker<dimension, space, data_t> const& tuck_A,
  Tucker<dimension, space, data_t> const& tuck_B)
{
  checkpoint();
  return tuck_A.inner_product(tuck_B);
}

/**
 * \brief
 * Write the tt to a file in a way consistent with Tensor::write_to_file
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
void write_to_file(const Tucker<dimension, space, data_t>& Tucker, std::string_view filename = "")
{
  std::string print_filename = "";

  if (filename.empty())
  {
    print_filename = Tucker.name();
  }
  else
  {
    print_filename = std::string(filename);
  }

  for (size_t d = 0; d < dimension; d++)
  {
    write_to_file(Tucker.cores[d], print_filename + "_core_" + std::to_string(d));
  }
  write_to_file(Tucker.R_core, print_filename + "_R_core");
}

/**
 * \brief
 * Read from a file generated from write_to_file
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
void read_from_file(Tucker<dimension, space, data_t>& Tucker, std::string_view filename = "")
{
  std::ofstream file;
  std::string print_filename = "";

  if (filename.empty())
  {
    print_filename = Tucker.name();
  }
  else
  {
    print_filename = std::string(filename);
  }

  for (size_t d = 0; d < dimension; d++)
  {
    read_from_file(Tucker.cores[d], print_filename + "_core_" + std::to_string(d));
  }
  read_from_file(Tucker.R_core, print_filename + "_R_core");
}

/**
 * \brief
 * Write the tt to a MATLAB mat-file in a way consistent with Tensor::write_to_mat_file
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
void write_to_mat_file(const Tucker<dimension, space, data_t>& Tucker, std::string_view filename = "")
{
  std::string print_filename = "";

  if (filename.empty())
  {
    print_filename = Tucker.name();
  }
  else
  {
    print_filename = std::string(filename);
  }

  detail::MatFile matlab_file(print_filename, "w");

  for (size_t d = 0; d < dimension; d++)
  {
    std::string print_core = print_filename + "_core_" + std::to_string(d);
    matlab_file.write_array(print_core, Tucker.cores[d]);
  }
  std::string print_core = print_filename + "_R_core";
  matlab_file.write_array(print_core, Tucker.R_core);
}

/**
 * \brief
 * Read from a file generated from write_to_mat_file
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
void read_from_mat_file(Tucker<dimension, space, data_t>& Tucker, std::string_view filename = "")
{
  std::ofstream file;
  std::string print_filename = "";

  if (filename.empty())
  {
    print_filename = Tucker.name();
  }
  else
  {
    print_filename = std::string(filename);
  }

  detail::MatFile matlab_file(print_filename, "r");

  for (size_t d = 0; d < dimension; d++)
  {
    std::string print_core = print_filename + "_core_" + std::to_string(d);
    matlab_file.read_array(print_core, Tucker.cores[d]);
  }
  std::string print_core = print_filename + "_R_core";
  matlab_file.read_array(print_core, Tucker.R_core);
}

/**
 * \brief
 * Write the tt to a hdf5 mat-file in a way consistent with Tensor::write_to_hdf5_file
 * mode is used to determine if file should be truncated on open "w", or untruncated "rw"
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
void write_to_hdf5_file(const Tucker<dimension, space, data_t>& Tucker, std::string_view filename, std::string object_name = "", std::string mode = "w")
{
  if (object_name.empty())
  {
    object_name = Tucker.name();
  }

  detail::HDF5File h5_file(filename, mode);

  for (size_t d = 0; d < dimension; d++)
  {
    std::string print_core = object_name + "_core_" + std::to_string(d);
    h5_file.write_array(print_core, Tucker.cores[d]);
  }
  std::string print_core = object_name + "_R_core";
  h5_file.write_array(print_core, Tucker.R_core);
}

/**
 * \brief
 * Read from a file generated from write_to_hdf5_file
 */

template <size_t dimension, ::boba::execution_space space, typename data_t>
void read_from_hdf5_file(Tucker<dimension, space, data_t>& Tucker, std::string_view filename, std::string object_name = "")
{
  if (object_name.empty())
  {
    object_name = Tucker.name();
  }

  detail::HDF5File h5_file(filename, "r");

  for (size_t d = 0; d < dimension; d++)
  {
    std::string print_core = object_name + "_core_" + std::to_string(d);
    h5_file.read_array(print_core, Tucker.cores[d]);
  }
  std::string print_core = object_name + "_R_core";
  h5_file.read_array(print_core, Tucker.R_core);
}

// -------------------------------------------------------------------------------------
// Section: FFT
// -------------------------------------------------------------------------------------

/**
 * \brief
 * fft along one dimension of the decomposition, consistent with fft_along_dimension
 */

template <size_t dimension, execution_space space, typename data_t>
[[nodiscard]]
Tucker<dimension, space, complex<data_t>> fft_along_dimension(
  const Tucker<dimension, space, complex<data_t>>& input,
  index_t transform_dimension,
  fft_operation operation)
{
  auto output = input;
  auto extent_dimension = 0_z;
  output.cores[transform_dimension].reshape(fft_along_dimension<2, space, data_t>(input.cores[transform_dimension], extent_dimension, operation));
  return output;
}

} // namespace boba
