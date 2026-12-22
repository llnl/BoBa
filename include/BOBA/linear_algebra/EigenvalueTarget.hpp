// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

namespace boba
{
/** @brief Ordering for general eigenvalues; ties use increasing real and imaginary parts. */
enum class EigenvalueTarget
{
  smallest_real_part,
  largest_magnitude
};
} // namespace boba
