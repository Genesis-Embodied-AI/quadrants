#!/bin/bash
set -euo pipefail
pip install --prefer-binary --group test
mkdir -p pointer-probe
{
  sw_vers
  xcodebuild -version
  system_profiler SPDisplaysDataType
  git rev-parse HEAD
} 2>&1 | tee pointer-probe/environment.log
export QD_OFFLINE_CACHE=0
export QD_DUMP_MSL=1
result=0
for mode in preserved final_address; do
  if [ "$mode" = final_address ]; then
    export QD_PROBE_DISABLE_PHYSICAL_PTR_COMPONENTS=1
  else
    unset QD_PROBE_DISABLE_PHYSICAL_PTR_COMPONENTS
  fi
  python tests/run_tests.py -v -s -t 1 --maxfail 0 --arch "$MAC_TEST_ARCH" \
    ndarray_physical_ptr tensor_compound_layout simt \
    2>&1 | tee "pointer-probe/${mode}.log" || result=1
done
exit "$result"
