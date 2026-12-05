# SPDX-License-Identifier: Apache-2.0
"""Sample cold-server REGISTER_KV_CACHE calls without reloading vLLM."""
import argparse
from contextlib import ExitStack, closing
from pathlib import Path
import socket
import subprocess
import sys
import time

import cupy
import torch

from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.platform.devices.cuda.utils import _cuda
from lmcache.v1.platform.fd_channel import fd_channel_path
from lmcache.v1.platform.ipc_policy import set_use_vmm_api
from lmcache.v1.platform.kv_wrap import kv_wrapper_fds_delivered, wrap_kv_caches

LAYERS = 40
SHAPE = (1688, 64, 8, 256)
LAYER_BYTES = 442499072


def checked(call, *args):
    error, *values = call(*args)
    if int(error):
        raise RuntimeError(f"{call.__name__} returned {error}")
    return values


def allocate_layers(stack):
    torch.cuda.init()
    driver = _cuda.driver
    prop = driver.CUmemAllocationProp()
    prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = 0
    prop.requestedHandleTypes = (
        driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )
    access = driver.CUmemAccessDesc()
    access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = 0
    access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    layers = {}
    with torch.cuda.device(0), cupy.cuda.Device(0):
        for index in range(LAYERS):
            (handle,) = checked(driver.cuMemCreate, LAYER_BYTES, prop, 0)
            stack.callback(checked, driver.cuMemRelease, handle)
            (address,) = checked(driver.cuMemAddressReserve, LAYER_BYTES, 0, 0, 0)
            stack.callback(checked, driver.cuMemAddressFree, address, LAYER_BYTES)
            checked(driver.cuMemMap, address, LAYER_BYTES, 0, handle, 0)
            stack.callback(checked, driver.cuMemUnmap, address, LAYER_BYTES)
            checked(driver.cuMemSetAccess, address, LAYER_BYTES, [access], 1)
            storage = cupy.cuda.UnownedMemory(int(address), LAYER_BYTES, owner=stack)
            array = cupy.ndarray(
                (LAYER_BYTES,),
                dtype=cupy.uint8,
                memptr=cupy.cuda.MemoryPointer(storage, 0),
            )
            layers[str(index)] = torch.from_dlpack(array).view(torch.bfloat16).view(SHAPE)
    return layers


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_for_server(server, log, l1_gib):
    deadline = time.monotonic() + 110
    saw_listener = False
    while time.monotonic() < deadline and server.poll() is None:
        output = log.read_text(errors="replace")
        saw_listener = "Uvicorn running on" in output
        expanded = "100.0%)" in output or l1_gib <= 20
        if saw_listener and expanded:
            return
        time.sleep(0.4)
    detail = "\n".join(log.read_text(errors="replace").splitlines()[-12:])
    raise RuntimeError(f"server never became ready (listen={saw_listener}): {log}\n{detail}")


def stop_server(server):
    if server.poll() is None:
        server.terminate()
    try:
        server.wait(timeout=25)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=10)


def run_trial(trial, layers, l1_gib, vllm_growth=False):
    request_port, http_port = free_port(), free_port()
    while http_port == request_port:
        http_port = free_port()
    log_path = Path(f"regstress-{trial:02d}.log")
    with log_path.open("w") as output, ExitStack() as stack:
        server = subprocess.Popen(
            [
                sys.executable, str(Path(__file__).parent / "scripts/trace-registration.py"),
                "server", "--transport", "grpc", "--grpc-server-mode", "aio",
                "--host", "127.0.0.1", "--port", str(request_port),
                "--http-port", str(http_port), "--l1-size-gb", str(l1_gib),
                "--eviction-policy", "LRU", "--max-workers", "4",
                "--supported-transfer-mode", "lmcache_driven",
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        stack.callback(stop_server, server)
        wait_for_server(server, log_path, l1_gib)
        with closing(RequestClientFactory.create(f"grpc://127.0.0.1:{request_port}")) as client:
            assert client.get_chunk_size().result(timeout=10) == 256
            growth_finished = None
            synchronized = False
            if vllm_growth:
                from vllm.utils.extensible_tensor import ExtensibleTensor
                from vllm.utils.vmm_driver import MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

                buffer = ExtensibleTensor(
                    2 * LAYERS * LAYER_BYTES, device="cuda:0", num_segments=LAYERS,
                    export_handle_types=MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                )
                # Match vLLM committing a small reserve for warmup, then remapping
                # into one VMM allocation per layer before IPC registration.
                buffer.resize_per_segment_(2 * 1024 * 1024, zero_new=True)
                buffer.release_physical()
                buffer.resize_per_segment_(LAYER_BYTES, zero_new=True)
                growth_finished = torch.cuda.Event()
                growth_finished.record()
                synchronized = trial % 2 == 0
                if synchronized:
                    growth_finished.synchronize()
                layers = {
                    str(i): buffer.segment_view(i).view(torch.bfloat16).view(SHAPE)
                    for i in range(LAYERS)
                }
            wrappers = wrap_kv_caches(layers)
            group = EngineGroupInfo(0, tuple(range(LAYERS)), tokens_per_block=64)
            with kv_wrapper_fds_delivered(wrappers, fd_channel_path(request_port), 10):
                growth_pending = growth_finished is not None and not growth_finished.query()
                busy_stream = torch.cuda.Stream()
                pending_work_done = torch.cuda.Event()
                with torch.cuda.stream(busy_stream):
                    for _ in range(32):
                        torch.cuda._sleep(1_000_000_000)
                    pending_work_done.record(busy_stream)
                if synchronized:
                    pending_work_done.synchronize()
                busy_at_submit = not pending_work_done.query()
                start = time.monotonic()
                try:
                    client.register_kv_cache(
                        1, wrappers, "Qwen/Qwen3-14B", 1, EngineType.VLLM,
                        {"kv_layout": "NHD"}, [group], None, 256,
                    ).result(timeout=60)
                finally:
                    elapsed = time.monotonic() - start
                    print(
                        f"REGSTRESS trial={trial} l1_gib={l1_gib} elapsed={elapsed:.3f} "
                        f"vllm_growth={vllm_growth} synchronized={synchronized} "
                        f"growth_pending={growth_pending} busy_at_submit={busy_at_submit} "
                        f"busy_at_reply={not pending_work_done.query()}",
                        flush=True,
                    )
                pending_work_done.synchronize()
            client.unregister_kv_cache(1).result(timeout=10)
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--l1-gib", type=int, default=80)
    parser.add_argument("--vllm-growth", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The probe expects exactly one visible CUDA GPU")
    set_use_vmm_api(True)
    slow = []
    with ExitStack() as stack:
        layers = {} if args.vllm_growth else allocate_layers(stack)
        for trial in range(1, args.trials + 1):
            elapsed = run_trial(trial, layers, args.l1_gib, args.vllm_growth)
            if elapsed >= 10:
                slow.append(trial)
                print(f"REGSTRESS crossed original 10-second limit: trial {trial}", flush=True)
        layers.clear()
    print(f"REGSTRESS completed {args.trials} trials, slow={slow}", flush=True)


if __name__ == "__main__":
    main()
