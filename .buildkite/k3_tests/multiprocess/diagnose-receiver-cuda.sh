#!/usr/bin/env bash
set -euo pipefail
if ! command -v strace >/dev/null; then
    apt-get update -o Acquire::Retries=3
    apt-get install -y --no-install-recommends strace
fi
strace -o strace-smoke.log -e trace=ioctl true
compat_root=$(mktemp -d)
trap 'rm -rf "$compat_root"' EXIT
package="$compat_root/cuda-compat.deb"
curl -fsSL --retry 3 --max-time 90 \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-0_580.105.08-0ubuntu1_amd64.deb \
        -o "$package"
printf '%s  %s\n' \
        7d4ef682f231a7bb924109005add6b7a8828dc6497a169a7545c6e5b2077d1be \
        "$package" | sha256sum --check
dpkg-deb -x "$package" "$compat_root"
export CI_ALT_RECEIVER_CUDA_DIRECTORY="$compat_root/usr/local/cuda-13.0/compat"
test -f "$CI_ALT_RECEIVER_CUDA_DIRECTORY/libcuda.so.1"
.buildkite/k3_tests/multiprocess/run.sh fault_tolerance
