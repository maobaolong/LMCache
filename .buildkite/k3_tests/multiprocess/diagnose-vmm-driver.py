# SPDX-License-Identifier: Apache-2.0
"""Compare cross-process CUDA VMM registration with explicit driver libraries."""

from contextlib import ExitStack
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

from cuda.bindings import driver

LAYERS = 40
LAYER_BYTES = 442499072


def checked(fn, *args):
    started = monotonic()
    error, *values = fn(*args)
    elapsed = monotonic() - started
    if int(error):
        raise RuntimeError(f"{fn.__name__} failed with {error}")
    return values, elapsed


def initialize(expected_version, stack):
    checked(driver.cuInit, 0)
    (version,), _ = checked(driver.cuDriverGetVersion)
    driver_libraries = sorted(
        {
            line.rsplit(None, 1)[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libcuda.so" in line
        }
    )
    print(f"driver_version={version} libraries={driver_libraries}", flush=True)
    if version != expected_version:
        raise RuntimeError(
            f"expected driver API {expected_version}, received {version}"
        )
    (device,), _ = checked(driver.cuDeviceGet, 0)
    for attr in (
        "CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED",
        "CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED",
    ):
        (supported,), _ = checked(
            driver.cuDeviceGetAttribute,
            getattr(driver.CUdevice_attribute, attr),
            device,
        )
        print(f"{attr}={supported}", flush=True)
        if not supported:
            raise RuntimeError(f"{attr} is unavailable")
    (context,), _ = checked(driver.cuDevicePrimaryCtxRetain, device)
    stack.callback(checked, driver.cuDevicePrimaryCtxRelease, device)
    checked(driver.cuCtxSetCurrent, context)
    return device


def map_layer(handle, device, stack):
    (address,), reserve = checked(driver.cuMemAddressReserve, LAYER_BYTES, 0, 0, 0)
    stack.callback(checked, driver.cuMemAddressFree, address, LAYER_BYTES)
    _, mapped = checked(driver.cuMemMap, address, LAYER_BYTES, 0, handle, 0)
    stack.callback(checked, driver.cuMemUnmap, address, LAYER_BYTES)
    access = driver.CUmemAccessDesc()
    access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device
    access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _, access_time = checked(driver.cuMemSetAccess, address, LAYER_BYTES, [access], 1)
    return reserve, mapped, access_time


def receive_layers(sock, expected_version):
    with ExitStack() as stack:
        device = initialize(expected_version, stack)
        sock.sendall(b"R")
        handle_type = (
            driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        started = monotonic()
        for layer in range(LAYERS):
            marker, fds, _, _ = socket.recv_fds(sock, 1, 1)
            if marker != b"F" or len(fds) != 1:
                raise RuntimeError("incomplete producer FD transfer")
            fd = fds[0]
            try:
                (handle,), imported = checked(
                    driver.cuMemImportFromShareableHandle,
                    fd,
                    handle_type,
                )
            finally:
                os.close(fd)
            stack.callback(checked, driver.cuMemRelease, handle)
            reserve, mapped, access = map_layer(handle, device, stack)
            print(
                f"layer={layer} import={imported:.6f} reserve={reserve:.6f} "
                f"map={mapped:.6f} access={access:.6f}",
                flush=True,
            )
        print(f"all_layers_seconds={monotonic() - started:.6f}", flush=True)
        sock.sendall(b"A")


def receive_once(fds, receiver_library, expected_version, trial):
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(40)
        environment = dict(os.environ, LD_PRELOAD=receiver_library)
        output = Path(f"driver-vmm-{trial}.log")
        with (
            output.open("w") as log,
            subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--receive",
                    str(child.fileno()),
                    str(expected_version),
                ],
                pass_fds=(child.fileno(),),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            ) as receiver,
        ):
            child.close()
            try:
                if parent.recv(1) != b"R":
                    raise RuntimeError(f"receiver did not start: {output}")
                started = monotonic()
                for fd in fds:
                    socket.send_fds(parent, [b"F"], [fd])
                if parent.recv(1) != b"A":
                    raise RuntimeError(
                        f"receiver missed its completion marker: {output}"
                    )
                print(
                    f"DRIVER_VMM trial={trial} receiver_api={expected_version} "
                    f"ipc_seconds={monotonic() - started:.6f}",
                    flush=True,
                )
                if receiver.wait(timeout=15):
                    raise RuntimeError(f"receiver cleanup failed: {output}")
            finally:
                if receiver.poll() is None:
                    receiver.kill()


def main():
    if sys.argv[1] == "--receive":
        with socket.socket(fileno=int(sys.argv[2])) as sock:
            receive_layers(sock, int(sys.argv[3]))
        return

    native_library, compat_library = sys.argv[1:]
    with ExitStack() as stack:
        device = initialize(13020, stack)
        prop = driver.CUmemAllocationProp()
        prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device
        handle_type = (
            driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        prop.requestedHandleTypes = handle_type
        fds = []
        for _ in range(LAYERS):
            (handle,), _ = checked(driver.cuMemCreate, LAYER_BYTES, prop, 0)
            stack.callback(checked, driver.cuMemRelease, handle)
            map_layer(handle, device, stack)
            (fd,), _ = checked(
                driver.cuMemExportToShareableHandle, handle, handle_type, 0
            )
            fds.append(fd)
            stack.callback(os.close, fd)
        for trial in range(1, 13):
            library, version = (
                (native_library, 12080) if trial % 2 == 0 else (compat_library, 13020)
            )
            receive_once(fds, library, version, trial)


if __name__ == "__main__":
    main()
