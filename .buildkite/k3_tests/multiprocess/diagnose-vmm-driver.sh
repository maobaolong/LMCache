#!/usr/bin/env bash
set -euo pipefail
source .buildkite/k3_tests/multiprocess/scripts/engines/vllm.sh
engine_setup_environment "$PWD"
host_driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
if [[ "$host_driver" != "570.195.03" ]]; then
    echo "The incident comparison expects R570.195.03 on the host" >&2
    exit 1
fi
native=$(ldconfig -p | awk '/libcuda\.so\.1 / && $NF !~ /compat/ { print $NF; exit }')
compat=/usr/local/cuda-13.2/compat/libcuda.so.1
test -f "$native"
test -f "$compat"
LD_PRELOAD="$compat" python3 .buildkite/k3_tests/multiprocess/diagnose-vmm-driver.py "$native" "$compat"
