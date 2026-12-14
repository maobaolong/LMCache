#!/usr/bin/env bash
set -euo pipefail

source .buildkite/validation/vllm-71176-setup.sh

model=Qwen/Qwen3.5-0.8B
model_revision=2fc06364715b967f1860aea9cf38778875588b17
lmcache server --transport grpc --host 127.0.0.1 --port 6000 \
    --l1-size-gb 4 --chunk-size 256 --eviction-policy LRU > pp2_lmcache.log 2>&1 &
cache_pid=$!
engine_pid=
cleanup() {
    if [[ -n "$engine_pid" ]]; then
        kill "$engine_pid" 2>/dev/null || true
    fi
    kill "$cache_pid" 2>/dev/null || true
}
trap cleanup EXIT
for ((attempt=1; attempt<=90; attempt++)); do
    if (echo > /dev/tcp/127.0.0.1/6000) 2>/dev/null; then
        break
    fi
    kill -0 "$cache_pid"
    sleep 1
done

export VLLM_SERVER_DEV_MODE=1
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-3,21}"
vllm serve "$model" --revision "$model_revision" --port 8000 \
    --pipeline-parallel-size 2 --enable-prefix-caching --enforce-eager \
    --max-model-len 8192 --gpu-memory-utilization 0.5 \
    --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"lmcache.mp.host":"grpc://127.0.0.1","lmcache.mp.port":6000,"lmcache.mp.mq_timeout":120}}' \
    > pp2_vllm.log 2>&1 &
engine_pid=$!
for ((attempt=1; attempt<=360; attempt++)); do
    if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$engine_pid"; then
        tail -100 pp2_vllm.log
        exit 1
    fi
    sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health

LMCACHE_PP_VALIDATION_MODEL="$model" python - <<'PY'
import json
import os
import time

import requests

address = "http://127.0.0.1:8000"
data = {
    "model": os.environ["LMCACHE_PP_VALIDATION_MODEL"],
    "messages": [{"role": "user", "content": (
        "Explain the role of the operating system. "
        "The operating system manages device access, memory and process scheduling. "
        * 200
    )}],
    "temperature": 0,
    "max_tokens": 12,
    "return_token_ids": True,
    "kv_transfer_params": {"cached_token_stats": True},
}

def request(label):
    result = requests.post(f"{address}/v1/chat/completions", json=data, timeout=180)
    if not result.ok:
        print(result.text)
    result.raise_for_status()
    result = result.json()
    with open(f"pp2_{label}.json", "w") as output:
        json.dump(result, output)
    stats = result["kv_transfer_params"]["cached_token_stats"]
    tokens = result["choices"][0]["token_ids"]
    print(label, stats, tokens, flush=True)
    assert tokens
    return stats, tokens

cold_stats, cold_tokens = request("cold")
assert cold_stats["num_lmcache_cached_tokens"] == 0
for attempt in range(8):
    reset = requests.post(
        f"{address}/reset_prefix_cache", params={"reset_external": "false"}, timeout=20
    )
    reset.raise_for_status()
    warm_stats, warm_tokens = request(f"warm_{attempt}")
    assert warm_stats["num_vllm_cached_tokens"] == 0
    if warm_stats["num_lmcache_cached_tokens"] > 0:
        assert warm_tokens == cold_tokens, (cold_tokens, warm_tokens)
        break
    time.sleep(3)
else:
    raise AssertionError("No LMCache hit after resetting the vLLM prefix cache")
PY
