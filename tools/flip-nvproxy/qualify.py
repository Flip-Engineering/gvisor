#!/usr/bin/env python3
# Copyright 2026 The gVisor Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qualify the four atari-homelab GPUs serially under the render farm lock."""

import argparse
from collections import Counter
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

DRIVER = "580.196.11"
RUNTIME = "runsc-nvproxy"
RUNTIME_PATH = "/usr/local/libexec/gvisor/flip-580.196.11/runsc"
RUNTIME_ARGS = [
    "--platform=systrap", "--overlay2=none", "--nvproxy",
    "--nvproxy-allowed-driver-capabilities=compute,utility,graphics,video",
]
DOCKER = ("docker", "--host", "unix:///var/run/docker.sock")
LOCK = "/usr/local/bin/hc-gpu-lock"
DEFAULT_LANES = Path(
    "/mnt/nvme4tb/automated-content-pipeline-homelab-20261002/WORKER-LANES.json"
)
SOURCE = Path(__file__).resolve().parent
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
GPU_FAULT = re.compile(r"NVRM: Xid|fallen off the bus|Surprise Down", re.I)


class UnsafeGPUState(ValueError):
    """Qualification must stop before starting another GPU job."""


def query(*args):
    return subprocess.check_output(("timeout", "--foreground", "60s", *args), text=True)


def gpu_query(*args):
    with subprocess.Popen(("nvidia-smi", *args), stdout=subprocess.PIPE, text=True) as probe:
        try:
            output, _ = probe.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            print("STOP: Host nvidia-smi is still running after one minute.", flush=True)
            probe.communicate()
            raise UnsafeGPUState("Host nvidia-smi health check stalled")
        if probe.returncode:
            raise UnsafeGPUState(f"Host nvidia-smi failed with status {probe.returncode}")
        return output


def driver_check():
    version = Path("/proc/driver/nvidia/version").read_text()
    if not re.search(
        rf"^NVRM version: NVIDIA UNIX \S+ Kernel Module\s+{re.escape(DRIVER)}\s",
        version,
        re.M,
    ):
        raise UnsafeGPUState(f"Expected loaded proprietary driver {DRIVER}")
    try:
        journal = query("sudo", "-n", "journalctl", "-k", "-b", "--no-pager")
    except subprocess.CalledProcessError as error:
        raise UnsafeGPUState("Could not read this boot's kernel journal") from error
    faults = GPU_FAULT.search(journal)
    if faults:
        raise UnsafeGPUState(f"GPU fault in this boot's kernel log ({faults[0]}). Stop and report.")


def inventory():
    rows = gpu_query(
        "--query-gpu=index,uuid,pci.device_id,driver_version",
        "--format=csv,noheader,nounits",
    )
    devices = {}
    for index, uuid, pci, version in csv.reader(rows.splitlines(), skipinitialspace=True):
        if (version != DRIVER or not index.isdecimal()
                or not GPU_UUID.fullmatch(uuid) or uuid in devices):
            raise ValueError(f"Unexpected inventory row for GPU {index}: {uuid}, {pci}, {version}")
        devices[uuid] = (index, pci.lower())
    if (Counter(pci for _, pci in devices.values()) != {"0x1db510de": 3, "0x20bb10de": 1}
            or len({index for index, _ in devices.values()}) != 4):
        raise ValueError(f"Expected three GV100s and one GA100 PG199. Inventory: {devices}")
    return devices


def paused_lanes(path):
    try:
        manifest = json.loads(path.read_text())
        admission_path = Path(manifest["source_root"]) / "maintenance/runtime-admission.json"
        state = json.loads(admission_path.read_text())
    except (KeyError, OSError, ValueError) as error:
        raise UnsafeGPUState(f"Could not read the render farm admission state: {error}") from error
    if (not isinstance(state, dict) or state.get("schema") != "acp.farm-admission-control/v1"
            or state.get("state") != "paused"):
        raise UnsafeGPUState("Render farm admission must be paused through qualification")
    return manifest["lanes"]


def confirm_container_stopped(container):
    reported = False
    while True:
        try:
            state = query(
                *DOCKER, "ps", "--all", "--no-trunc", "--filter", f"id={container}",
                "--format", "{{.State}}",
            ).strip()
            if state in ("", "exited"):
                return
            if state == "created":
                query(*DOCKER, "container", "rm", container)
                return
        except (OSError, subprocess.CalledProcessError):
            pass
        if not reported:
            print(f"STOP: Waiting for Docker to confirm {container} has stopped. "
                  "Retaining the GPU lock.", flush=True)
            reported = True
        time.sleep(5)


def run_case(args, uuid, runtime, *command):
    paused_lanes(args.lanes)
    container = query(
        *DOCKER, "create", "--rm", "--pull=never", "--runtime", runtime,
        "--gpus", f"device={uuid}", "--network=none",
        "--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
        "--mount", f"type=bind,src={SOURCE},dst=/qualification,readonly",
        "--mount", f"type=bind,src={args.cuda_smoke},dst=/cuda-smoke,readonly",
        "--mount", f"type=bind,src={args.blender},dst=/opt/blender,readonly",
        "--tmpfs", "/scratch", "--env", "TMPDIR=/scratch",
        "--entrypoint", command[0], args.image, *command[1:],
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{64}", container):
        raise UnsafeGPUState("Docker did not return a container ID")
    docker_args = (*DOCKER, "start", "--attach", container)
    try:
        paused_lanes(args.lanes)
        deadline = time.monotonic() + 300
        with subprocess.Popen(docker_args, stdout=subprocess.PIPE, text=True, pass_fds=(200,)) as job:
            while True:
                try:
                    output, _ = job.communicate(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    try:
                        driver_check()
                        paused_lanes(args.lanes)
                        if time.monotonic() >= deadline:
                            raise UnsafeGPUState(f"{command[0]} is still running after five minutes")
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        print(f"STOP: {error}. Retaining the GPU lock until the container stops.",
                              flush=True)
                        output, _ = job.communicate()
                        print(output, end="", flush=True)
                        raise UnsafeGPUState("Qualification stopped during the Docker command") from error
            if job.returncode:
                raise subprocess.CalledProcessError(job.returncode, docker_args, output=output)
            return output
    finally:
        confirm_container_stopped(container)


def qualify_card(args, index, uuid):
    lock_fd = 200
    if not os.path.samestat(os.fstat(lock_fd), os.stat(f"/run/lock/gpu-{index}.lock")):
        raise ValueError("Expected the host render farm GPU lock on fd 200")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    driver_check()
    if inventory()[uuid][0] != index:
        raise ValueError("GPU index changed while taking the lock")
    try:
        gpu = ET.fromstring(gpu_query("-q", "-x", "-i", uuid)).find("./gpu")
    except ET.ParseError as error:
        raise UnsafeGPUState("Could not read the selected card's process state") from error
    processes = gpu.find("processes") if gpu is not None else None
    if processes is None or (processes.text or "").strip().lower() not in (
        "", "none",
    ):
        raise UnsafeGPUState("GPU process state is unavailable")
    if len(processes):
        raise ValueError("GPU has active graphics or compute processes")

    print(f"Checking NVML visibility under {RUNTIME}", flush=True)
    listing = run_case(args, uuid, RUNTIME, "nvidia-smi", "-L")
    print(listing, end="", flush=True)
    if GPU_UUID.findall(listing) != [uuid] or len(listing.strip().splitlines()) != 1:
        raise ValueError("Sandbox NVML visibility differs from the selected GPU")
    driver_check()
    print(f"Checking CUDA device, compute and memory under {RUNTIME}", flush=True)
    print(run_case(args, uuid, RUNTIME, "/cuda-smoke", uuid), end="", flush=True)
    driver_check()

    means = []
    for runtime in (RUNTIME, "runc"):
        print(f"Running Flip Blender Cycles canary under {runtime}", flush=True)
        result = run_case(
            args, uuid, runtime, "/opt/blender/blender", "--background", "--factory-startup",
            "--threads", "2", "--python-exit-code", "1", "--python",
            "/qualification/cycles-smoke.py",
        )
        print(result, end="", flush=True)
        match = re.search(r"^Cycles render mean: ([0-9.]+)$", result, re.M)
        if not match:
            raise ValueError("Cycles render result is missing")
        means.append(float(match[1]))
        driver_check()
    if abs(means[0] - means[1]) > 0.005:
        raise ValueError(f"Cycles render differs from runc: {means}")
    print("PASS: NVML, CUDA query, CUDA memory and compute, and Cycles render", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--cuda-smoke", required=True, type=Path)
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--lanes", default=DEFAULT_LANES, type=Path)
    parser.add_argument("--image", default="flip-nvproxy-qualification:local")
    parser.add_argument("--include-off-lane", action="store_true",
                        help="include idle cards outside an Active render lane")
    parser.add_argument("--under-lock", nargs=2, metavar=("INDEX", "UUID"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    driver_check()
    args.cuda_smoke = args.cuda_smoke.resolve(strict=True)
    args.blender = args.blender.resolve(strict=True)
    if args.under_lock:
        qualify_card(args, *args.under_lock)
        return

    lanes = paused_lanes(args.lanes)
    runtimes = json.loads(query(*DOCKER, "info", "--format", "{{json .Runtimes}}"))
    runtime = runtimes.get(RUNTIME, {})
    if runtime.get("path") != RUNTIME_PATH or runtime.get("runtimeArgs") != RUNTIME_ARGS:
        raise ValueError(f"Docker runtime {RUNTIME} does not match the staged configuration")
    devices = inventory()
    ordered_cards = sorted(
        devices.items(), key=lambda card: (card[1][1] != "0x20bb10de", int(card[1][0]))
    )
    args.logs.mkdir(parents=True, exist_ok=False)
    passed = 0
    for uuid, (index, pci) in ordered_cards:
        matches = [lane for lane in lanes if lane["uuid"] == uuid]
        active = len(matches) == 1 and matches[0]["activation"] == "Active"
        path = args.logs / f"gpu-{index}-{uuid}.log"
        print(f"GPU {index} {uuid}: {path}", flush=True)
        with path.open("w") as log:
            print(f"GPU {index} {uuid}, PCI device {pci}, driver {DRIVER}, lanes {matches}",
                  file=log, flush=True)
            if not active and not args.include_off_lane:
                print("SKIP: GPU has no Active render lane", file=log)
                continue
            result = subprocess.run(
                [LOCK, index, sys.executable, __file__, *sys.argv[1:], "--under-lock", index, uuid],
                stdout=log, stderr=subprocess.STDOUT,
            )
            print(f"Card qualification exit status: {result.returncode}", file=log)
        if result.returncode == 2:
            raise UnsafeGPUState(f"Qualification stopped on GPU {index}. See {path}")
        driver_check()
        if result.returncode:
            inventory()
        passed += result.returncode == 0
    print(f"{passed}/{len(devices)} GPUs passed", flush=True)
    sys.exit(passed != len(devices))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        if error.output:
            print(error.output, end="", file=sys.stderr, flush=True)
        sys.exit(f"Qualification stopped: {error}")
    except UnsafeGPUState as error:
        print(f"Qualification stopped: {error}", file=sys.stderr, flush=True)
        sys.exit(2)
    except (KeyError, OSError, ValueError, subprocess.TimeoutExpired, ET.ParseError) as error:
        sys.exit(f"Qualification stopped: {error}")
