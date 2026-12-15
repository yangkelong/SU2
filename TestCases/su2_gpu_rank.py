#!/usr/bin/env python3
"""Pin one single-process GPU rank and exec its command without a child."""

import argparse
import os
import sys


RANK_VARIABLES = (
    "MPI_LOCALRANKID",
    "PMI_LOCAL_RANK",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "SLURM_LOCALID",
    "PMI_RANK",
)


class LaunchError(ValueError):
    pass


def parse_id_list(text, option):
    values = []
    parts = text.split(",")
    if not text or any(not part.strip() for part in parts):
        raise LaunchError("%s requires a comma-separated list of non-negative integers" % option)
    for part in parts:
        try:
            value = int(part, 10)
        except ValueError:
            raise LaunchError("%s contains invalid integer %r" % (option, part.strip()))
        if value < 0:
            raise LaunchError("%s contains negative ID %d" % (option, value))
        values.append(value)
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise LaunchError(
            "%s contains duplicate IDs: %s"
            % (option, ",".join(str(value) for value in duplicates))
        )
    return values


def local_rank(environ):
    for name in RANK_VARIABLES:
        if name not in environ:
            continue
        value = environ[name]
        try:
            rank = int(value, 10)
        except (TypeError, ValueError):
            raise LaunchError("%s must be a non-negative integer, got %r" % (name, value))
        if rank < 0:
            raise LaunchError("%s must be non-negative, got %d" % (name, rank))
        return rank
    raise LaunchError(
        "cannot determine local rank; expected one of %s" % ", ".join(RANK_VARIABLES)
    )


def select_cpu(rank, cpus, available_cpus):
    if rank >= len(cpus):
        raise LaunchError("local rank %d has no CPU; --cpus has %d entries" % (rank, len(cpus)))
    cpu = cpus[rank]
    if cpu not in available_cpus:
        raise LaunchError(
            "local rank %d requests CPU %d outside the available affinity mask %s"
            % (rank, cpu, ",".join(str(item) for item in sorted(available_cpus)))
        )
    return cpu


def visible_devices(environ):
    if "CUDA_VISIBLE_DEVICES" not in environ:
        return None
    raw = environ["CUDA_VISIBLE_DEVICES"]
    devices = [item.strip() for item in raw.split(",")]
    if not raw.strip() or any(not device for device in devices):
        raise LaunchError("existing CUDA_VISIBLE_DEVICES must name at least one GPU")
    duplicates = sorted({device for device in devices if devices.count(device) > 1})
    if duplicates:
        raise LaunchError(
            "existing CUDA_VISIBLE_DEVICES contains duplicate GPUs: %s" % ",".join(duplicates)
        )
    return devices


def select_gpu(rank, gpus, environ):
    visible = visible_devices(environ)
    if visible is not None and len(visible) == 1:
        return visible[0]
    if rank >= len(gpus):
        raise LaunchError("local rank %d has no GPU; --gpus has %d entries" % (rank, len(gpus)))
    gpu = gpus[rank]
    if visible is None:
        return str(gpu)
    if gpu >= len(visible):
        raise LaunchError(
            "local rank %d uses logical GPU %d, but CUDA_VISIBLE_DEVICES has only %d entries"
            % (rank, gpu, len(visible))
        )
    return visible[gpu]


def configuration(rank, cpus, gpus, environ, available_cpus):
    if rank < 0:
        raise LaunchError("local rank must be non-negative")
    cpu = select_cpu(rank, cpus, available_cpus)
    gpu = select_gpu(rank, gpus, environ)
    # MPICH CUDA IPC needs the same ordinal map on all ranks. CConfig
    # selects one GPU per node-local rank within this ordered allocation.
    direct = (environ.get("SU2_CUDA_COMM") == "MPI_DIRECT" or
              environ.get("SU2_CUDA_AMGX_COMM") == "MPI_DIRECT")
    if direct:
        visible = visible_devices(environ)
        if visible is None or len(visible) > 1:
            gpu = ",".join(select_gpu(i, gpus, environ) for i in range(len(gpus)))
        else:
            # A scheduler-imposed single-GPU mask must never be widened.
            # Avoid MPICH opening handles from devices invisible to this rank.
            environ = environ.copy()
            environ.setdefault("MPIR_CVAR_CH4_IPC_GPU_P2P_THRESHOLD", "2147483647")
    child_environ = environ.copy()
    child_environ["CUDA_VISIBLE_DEVICES"] = gpu
    child_environ["OMP_NUM_THREADS"] = "1"
    child_environ["SU2_CUDA_GPUS"] = "1"
    return cpu, child_environ


def argument_parser():
    parser = argparse.ArgumentParser(
        description="Pin one MPI local rank to one CPU and one GPU, then exec COMMAND."
    )
    parser.add_argument("--cpus", required=True, help="comma-separated CPU IDs, one per local rank")
    parser.add_argument("--gpus", required=True, help="comma-separated GPU IDs or logical positions")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    return parser


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")

    try:
        cpus = parse_id_list(args.cpus, "--cpus")
        gpus = parse_id_list(args.gpus, "--gpus")
        rank = local_rank(os.environ)
        available_cpus = os.sched_getaffinity(0)
        cpu, environ = configuration(rank, cpus, gpus, os.environ, available_cpus)
        try:
            os.sched_setaffinity(0, {cpu})
        except OSError as error:
            raise LaunchError("failed to pin local rank %d to CPU %d: %s" % (rank, cpu, error))
        try:
            os.execvpe(command[0], command, environ)
        except OSError as error:
            raise LaunchError("failed to exec %s: %s" % (command[0], error))
    except (LaunchError, OSError) as error:
        parser.exit(1, "%s: error: %s\n" % (parser.prog, error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
