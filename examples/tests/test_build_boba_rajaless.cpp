// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common.hpp"

int main(int argc, char* argv[])
{
  bool require_boba_rajaless_build = false;
  boba::argparser args(argc, argv);
  args.add_optional_argument(require_boba_rajaless_build, "", "--require-boba-rajaless-build",
                             "Require the CPU Eigen/Umpire configuration used by the BoBa rajaless build.");
  args.parse_check();

  boba::init();
  bool check = true;
  if (require_boba_rajaless_build)
  {
#if defined(BOBA_CPU) && defined(BOBA_ENABLE_EIGEN) && defined(BOBA_UMPIRE) && \
    !defined(BOBA_ENABLE_CAMP) && !defined(BOBA_RAJA) && !defined(BOBA_KOKKOS) && \
    !defined(BOBA_ENABLE_MPI)
    pass_or_fail_bool(check, true);
#else
    std::cout << "The BoBa rajaless build requires CPU Eigen/Umpire with BoBa camp, RAJA, Kokkos, and MPI disabled.\n";
    pass_or_fail_bool(check, false);
#endif
  }

  {
    constexpr auto space = boba::execution_space::CPU;
    boba::Matrix<space, double> identity({4, 4});
    identity.set_to_identity_matrix();
    auto scaled_identity = identity * 2.0;
    boba::Vector<space, double> input({4});
    input.fill_with(3.0);
    auto expected = input * 2.0;
    auto result = scaled_identity * input;
    pass_or_fail(check, boba::norm_difference_inf(result, expected), 1.0e-12);
  }

  boba::finalize();
  return final_check(check);
}
