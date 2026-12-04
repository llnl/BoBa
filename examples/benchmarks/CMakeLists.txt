# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(BOBA_ENABLE_TESTS)
  add_subdirectory(matrix_norms)
endif()
if(BOBA_ENABLE_BENCHMARKS)
  add_subdirectory(matrix_transpose)
  add_subdirectory(norm_frobenius)
  add_subdirectory(unary_sum_reduce)
endif()
