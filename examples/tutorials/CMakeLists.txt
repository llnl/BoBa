# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception



FILE(GLOB boba_tutorials tutorial_*.cpp)
# Runtime-order tensor trains are verified on CPU and CUDA; HIP is untested.
if(BOBA_ENABLE_HIP)
  filter_regex(EXCLUDE "tutorial_3_runtime_tensor_trains" boba_tutorials ${boba_tutorials})
endif()
foreach(tutorial ${boba_tutorials})
  get_filename_component(basename "${tutorial}" NAME_WLE)
  message(STATUS "Adding tutorial: ${tutorial}")
  boba_add_executable(
    NAME ${basename}${boba_nameflag}
    SOURCES ${basename}.cpp
  )
endforeach()
