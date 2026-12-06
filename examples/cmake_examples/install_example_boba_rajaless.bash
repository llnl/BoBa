#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir"

: "${BOBA_TPL_FARM:?Supply an ENV variable BOBA_TPL_FARM}"
recipe=${BOBA_RECIPE:-$script_dir/../../recipes/boba_build_dane.json}
toolchain=$(python3 - "$recipe" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    recipe = json.load(stream)
print(recipe['cmake_path'])
print(recipe['libraries']['BOBA']['cmake']['CMAKE_CXX_COMPILER'])
PY
)
mapfile -t recipe_tools <<< "$toolchain"
CMAKE=${recipe_tools[0]}
CMAKE_CXX=${recipe_tools[1]}

# Match the builder's export_suffix paths; BLT is a source-only dependency.
BLT_DIR=${BLT_DIR:-$BOBA_TPL_FARM/tpl/blt}
FMT_DIR=${FMT_DIR:-$BOBA_TPL_FARM/install/fmt_cpu/lib/cmake/fmt}
EIGEN_DIR=${EIGEN_DIR:-$BOBA_TPL_FARM/install/eigen_cpu/share/eigen3/cmake}
UMPIRE_DIR=${UMPIRE_DIR:-$BOBA_TPL_FARM/install/umpire_cpu/lib/cmake/umpire}
for dependency_dir in "$BLT_DIR" "$FMT_DIR" "$EIGEN_DIR" "$UMPIRE_DIR"; do
  if [[ ! -d "$dependency_dir" ]]; then
    echo "Dependency source/export directory does not exist: $dependency_dir" >&2
    exit 1
  fi
done
if [[ ! -f "$BLT_DIR/SetupBLT.cmake" ]]; then
  echo "BLT_DIR must contain SetupBLT.cmake: $BLT_DIR" >&2
  exit 1
fi

# Preserve absolute paths when the builder changes directories.
recipe=$(cd -- "$(dirname -- "$recipe")" && pwd)/$(basename -- "$recipe")
BLT_DIR=$(cd -- "$BLT_DIR" && pwd)
FMT_DIR=$(cd -- "$FMT_DIR" && pwd)
EIGEN_DIR=$(cd -- "$EIGEN_DIR" && pwd)
UMPIRE_DIR=$(cd -- "$UMPIRE_DIR" && pwd)

rm -rf example_boba_rajaless
mkdir -p example_boba_rajaless
cd example_boba_rajaless

echo "BoBa builder phase"
python3 ../../../boba_builder.py \
  --recipe "$recipe" \
  --BLT_DIR "$BLT_DIR" \
  --FMT_DIR "$FMT_DIR" \
  --EIGEN_DIR "$EIGEN_DIR" \
  --UMPIRE_DIR "$UMPIRE_DIR" \
  --boba \
  --ci \
  --clone Off \
  --cpu On \
  --blt On \
  --eigen On \
  --fmt On \
  --umpire On \
  --RAJA Off \
  --camp Off \
  --kokkos Off \
  --mpi Off \
  --openmp Off \
  --Caliper Off \
  --hdf5 Off \
  --metal_cpp_compute Off \
  --examples Off \
  --tutorials Off \
  --tests Off

RELATIVE_PATH_TO_EXPORT=install/BOBA_cpu/share/boba/cmake
BOBA_DIR=$(pwd)/$RELATIVE_PATH_TO_EXPORT
if [[ ! -f "$BOBA_DIR/boba-config.cmake" ]]; then
  echo "BoBa export not found: $BOBA_DIR/boba-config.cmake" >&2
  exit 1
fi

echo "Miniapp installation phase"
"$CMAKE" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$CMAKE_CXX" \
  -DENABLE_CUDA=Off \
  -DENABLE_HIP=Off \
  -DENABLE_OPENMP=Off \
  -DSOURCEFILE=../tests/test_build_boba_rajaless.cpp \
  -DBOBA_DIR="$BOBA_DIR" \
  -DCMAKE_VERBOSE_MAKEFILE=On \
  ../

make VERBOSE=1 -j 10

echo "Run phase"
./example --require-boba-rajaless-build
