#!/usr/bin/env bash
set -euo pipefail
source .buildkite/k3_tests/multiprocess/scripts/engines/vllm.sh
engine_setup_environment "$PWD"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python .buildkite/k3_tests/multiprocess/diagnose-vmm-registration.py --trials 8 --vllm-growth
