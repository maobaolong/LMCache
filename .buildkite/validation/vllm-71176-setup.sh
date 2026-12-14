#!/usr/bin/env bash
set -euo pipefail

export PINNED_VLLM_VERSION="0.35.0rc1.dev914+g349acd674"
export PINNED_VLLM_FULL_SHA="349acd674cd14ca3e41774ebf9e6b134bb35bd07"
export VLLM_CUDA_VARIANT="cu132"
export PINNED_VLLM_ARCHIVE_INDEX_URL="https://wheels.vllm.ai/${PINNED_VLLM_FULL_SHA}/${VLLM_CUDA_VARIANT}"
source .buildkite/k3_harness/setup-env.sh

if [[ "${LMCACHE_VLLM_BASE_CONTROL:-0}" == "1" ]]; then
    echo "vLLM Python and native wheel source: ${PINNED_VLLM_FULL_SHA}"
else
candidate_head="1d4e09f787b0b979f8839cfd59f095219e66a209"
candidate_patch="$(mktemp)"
candidate_site="$(python -c 'from importlib.metadata import distribution; print(distribution("vllm").locate_file(""))')"
python -c 'import os; from importlib.metadata import version; assert version("vllm") == os.environ["PINNED_VLLM_VERSION"]'
curl --fail --silent --show-error --location --retry 3 \
    "https://github.com/vllm-project/vllm/compare/${PINNED_VLLM_FULL_SHA}...${candidate_head}.diff" \
    -o "$candidate_patch"
git -C "$candidate_site" apply --no-index --check --include='vllm/*' "$candidate_patch"
git -C "$candidate_site" apply --no-index --include='vllm/*' "$candidate_patch"
git -C "$candidate_site" apply --no-index --reverse --check --include='vllm/*' "$candidate_patch"
rm "$candidate_patch"
python - <<'PY'
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

assert "global_kv_cache_groups" in KVCacheConfig.__dataclass_fields__
assert not hasattr(KVCacheGroup, "distinct_specs")
PY
echo "vLLM Python source: ${candidate_head}; native wheel: ${PINNED_VLLM_FULL_SHA}"
fi
git diff --exit-code 31776f4c945632382f21596547893cafdcd1c4c0 -- lmcache tests
probe_vllm_cli
