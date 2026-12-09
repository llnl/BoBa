// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "BOBA/tensors/Tensor_io.hpp"
#include "BOBA/tensors/Vector.hpp"

#include <string_view>
#include <type_traits>

namespace boba
{
namespace sparse_detail
{

template <typename object_t>
struct io_traits;

template <typename object_t>
concept HasSparseIO = requires { io_traits<object_t>::default_name; };

template <typename object_t>
std::string io_name(object_t const& object)
{
  if constexpr (requires { object.name(); })
  {
    return object.name();
  }
  else
  {
    return std::string(io_traits<object_t>::default_name);
  }
}

template <size_t dimension, typename io_t>
Array<index_t, dimension> io_shape(Array<index_t, dimension> sizes, io_t& io)
{
  Vector<host_space, index_t> shape({dimension});
  auto shape_view = shape.view();
  for (size_t d = 0; d < dimension; ++d)
  {
    shape_view(d) = sizes[d];
  }
  io("_shape", shape);
  boba_always_assert_equal(shape.size(), dimension, "Sparse shape has the wrong dimension");
  shape_view = shape.view();
  for (size_t d = 0; d < dimension; ++d)
  {
    sizes[d] = shape_view(d);
  }
  return sizes;
}

} // namespace sparse_detail

/**
 * \brief Writes sparse storage as BoBa text arrays named `filename_shape`, `filename_values`, etc.
 *
 * Shape and native storage are preserved, including explicit zeros, unused slots,
 * and block sizes. Tensor-train fields additionally use a `_core_d` prefix.
 * No dense expansion is performed. An empty filename uses the object name,
 * or its type name for sparse matrices.
 */
template <sparse_detail::HasSparseIO object_t>
void write_to_file(object_t const& input, std::string_view filename = "")
{
  const auto prefix = filename.empty() ? sparse_detail::io_name(input) : std::string(filename);
  auto write = [&prefix](std::string const& suffix, auto const& array)
  {
    boba::write_to_file(array, prefix + suffix);
  };
  sparse_detail::io_traits<object_t>::fields(input, write);
}

/** \brief Reads sparse shape and native storage from files written by write_to_file. */
template <sparse_detail::HasSparseIO object_t>
void read_from_file(object_t& input, std::string_view filename = "")
{
  const auto prefix = filename.empty() ? sparse_detail::io_name(input) : std::string(filename);
  auto read = [&prefix](std::string const& suffix, auto& array)
  {
    boba::read_from_file(array, prefix + suffix);
  };
  sparse_detail::io_traits<object_t>::fields(input, read);
}

/** \brief Writes sparse shape and native storage as separate arrays in a MATLAB MAT-file. */
template <sparse_detail::HasSparseIO object_t>
void write_to_mat_file(object_t const& input, std::string_view filename = "")
{
  const auto prefix = filename.empty() ? sparse_detail::io_name(input) : std::string(filename);
  detail::MatFile file(prefix, "w");
  auto write = [&file, &prefix](std::string const& suffix, auto const& array)
  {
    file.write_array(prefix + suffix, array);
  };
  sparse_detail::io_traits<object_t>::fields(input, write);
}

/** \brief Reads sparse shape and native storage from a MATLAB MAT-file. */
template <sparse_detail::HasSparseIO object_t>
void read_from_mat_file(object_t& input, std::string_view filename = "")
{
  const auto prefix = filename.empty() ? sparse_detail::io_name(input) : std::string(filename);
  detail::MatFile file(prefix, "r");
  auto read = [&file, &prefix](std::string const& suffix, auto& array)
  {
    file.read_array(prefix + suffix, array);
  };
  sparse_detail::io_traits<object_t>::fields(input, read);
}

/** \brief Writes sparse shape and native storage to HDF5, using the object name by default. */
template <sparse_detail::HasSparseIO object_t>
void write_to_hdf5_file(object_t const& input, std::string_view filename, std::string object_name = "")
{
  const auto prefix = object_name.empty() ? sparse_detail::io_name(input) : object_name;
  detail::HDF5File file(filename, "w");
  auto write = [&file, &prefix](std::string const& suffix, auto const& array)
  {
    file.write_array(prefix + suffix, array);
  };
  sparse_detail::io_traits<object_t>::fields(input, write);
}

/** \brief Reads sparse shape and native storage from HDF5, using the object name by default. */
template <sparse_detail::HasSparseIO object_t>
void read_from_hdf5_file(object_t& input, std::string_view filename, std::string object_name = "")
{
  const auto prefix = object_name.empty() ? sparse_detail::io_name(input) : object_name;
  detail::HDF5File file(filename, "r");
  auto read = [&file, &prefix](std::string const& suffix, auto& array)
  {
    file.read_array(prefix + suffix, array);
  };
  sparse_detail::io_traits<object_t>::fields(input, read);
}

} // namespace boba
