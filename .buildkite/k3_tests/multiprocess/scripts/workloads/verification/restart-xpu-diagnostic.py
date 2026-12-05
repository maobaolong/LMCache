# SPDX-License-Identifier: Apache-2.0
"""Compare greedy completion with uncached, LMCache, and native vLLM prefill."""

import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

phase, engine_port, cache_port, model, chunk_size, output_dir = sys.argv[1:]
output_path = Path(output_dir) / f"{phase}_diagnostic.json"
engine = f"http://127.0.0.1:{engine_port}"
cache = f"http://127.0.0.1:{cache_port}"

store = "lmcache_mp_l1_write_chunks_total"
load = "lmcache_mp_num_chunks_loaded_total"
native = "vllm:prefix_cache_hits_total"
external = "vllm:external_prefix_cache_hits_total"


def http(base, path, data=None):
    request = Request(
        base + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        return response.read()


def metrics(base, names):
    values = dict.fromkeys(names, 0)
    for line in http(base, "/metrics").decode().splitlines():
        match = re.match(r"^([^ {]+)(?:\{.*\})?\s+(\S+)$", line)
        if match and match[1] in values:
            values[match[1]] += int(float(match[2]))
    return values


def snapshot():
    return metrics(cache, (store, load)) | metrics(engine, (native, external))


def clear_local():
    http(engine, "/reset_prefix_cache", {})


def clear_both():
    clear_local()
    http(cache, "/cache/clear", {})


def complete(prompt, limit=8):
    return json.loads(
        http(
            engine,
            "/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "temperature": 0.0,
                "max_tokens": limit,
                "seed": 0,
                "logprobs": 5,
            },
        )
    )


def wait_for_store(before):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if metrics(cache, (store,))[store] > before:
            return
        time.sleep(0.2)
    raise RuntimeError("No completed L1 store")


def capture(label, prompt, limit=8, wait_store=False):
    before = snapshot()
    response = complete(prompt, limit)
    if wait_store:
        wait_for_store(before[store])
    after = snapshot()
    delta = {name: after[name] - before[name] for name in before}
    results[label] = {"delta": delta, "response": response}
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"{phase} {label}: {delta}, text={response['choices'][0]['text']!r}", flush=True)


prompt = Path(__file__).with_name("restart-xpu-diagnostic-prompt.txt").read_text()
token_ids = json.loads(http(engine, "/tokenize", {"model": model, "prompt": prompt}))[
    "tokens"
]
boundary = int(chunk_size)
if not boundary + 1 < len(token_ids) < boundary * 2:
    raise RuntimeError(f"Unexpected prompt length: {len(token_ids)}")

results = {"prompt_tokens": len(token_ids), "matched_prefix_tokens": boundary}
clear_both()
capture("cold", prompt, wait_store=True)
clear_local()
capture("lmcache_hit", prompt)
clear_both()
capture("prime_native", token_ids[: boundary + 1], limit=1, wait_store=True)
capture("native_hit", prompt)
clear_both()
