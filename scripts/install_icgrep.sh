#!/bin/bash
set -euo pipefail
set -x

# Ensure BITGEN_ROOT is set
if [[ -z "${BITGEN_ROOT:-}" ]]; then
  echo "Error: BITGEN_ROOT environment variable is not set."
  exit 1
fi
cd "$BITGEN_ROOT"

if [[ -d "parabix-devel" ]]; then
  rm -rf parabix-devel
fi
git clone https://github.com/getianao/parabix-devel.git
cd parabix-devel
git checkout 36b65049bc2602e16daeaa99aab91d34cfe0ae56

cd $BITGEN_ROOT/parabix-devel && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DBOOST_ROOT=/opt/boost-1.86 -DBoost_NO_SYSTEM_PATHS=ON \
      -DBoost_NO_BOOST_CMAKE=ON ../
make -j"$(nproc)"