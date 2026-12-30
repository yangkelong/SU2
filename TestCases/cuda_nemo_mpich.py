#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""mpiexec wrapper for MPICH builds that parse CUDA_VISIBLE_DEVICES with atoi.

The regression driver selects GPUs by full UUID. Set SU2_MPICH_ORDINALS to
the corresponding PCI_BUS_ID ordinals, e.g. 3,4. Check the requested UUIDs
before starting any ranks. CPU references never initialize CUDA here.
"""
import ctypes
import os
import re
import sys
import uuid


def verify(requested, numbers):
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", numbers):
        raise ValueError("Expected comma-separated ordinals in SU2_MPICH_ORDINALS")
    ids = [int(s) for s in numbers.split(",")]
    if len(ids) != len(requested) or len(set(ids)) != len(ids):
        raise ValueError("Provide one distinct ordinal per allocated GPU")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=numbers)
    driver = ctypes.CDLL("libcuda.so.1")

    def call(fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed with CUDA error {rc}")

    call(driver.cuInit, 0)
    count = ctypes.c_int()
    call(driver.cuDeviceGetCount, ctypes.byref(count))
    if count.value != len(ids):
        raise RuntimeError("CUDA device count does not match selected MPI allocation")
    for pos, expected in enumerate(requested):
        dev = ctypes.c_int()
        buf = ctypes.create_string_buffer(16)
        call(driver.cuDeviceGet, ctypes.byref(dev), pos)
        call(driver.cuDeviceGetUuid, buf, dev)
        actual = "GPU-" + str(uuid.UUID(bytes=buf.raw))
        if actual.lower() != expected.lower():
            raise RuntimeError(f"Ordinal {ids[pos]} is {actual}, expected {expected}")
        print(f"[MPICH] device={ids[pos]} uuid={actual}", flush=True)


if __name__ == "__main__":
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        verify(visible.split(","), os.environ.get("SU2_MPICH_ORDINALS", ""))
    os.execvp("mpiexec", ["mpiexec", *sys.argv[1:]])
