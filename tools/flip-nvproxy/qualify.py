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
import xml.etree.ElementTree as ET

DRIVER = "580.196.11"
RUNTIME = "runsc-nvproxy"
LOCK = "/usr/local/bin/hc-gpu-lock"
DEFAULT_LANES = Path(
    "/mnt/nvme4tb/automated-content-pipeline-homelab-20261002/WORKER-LANES.json"
)
SOURCE = Path(__file__).resolve().parent
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
GPU_FAULT = re.compile(r"NVRM: Xid|fallen off the bus|Surprise Down", re.I)


def query(*args):
    return subprocess.check_output(args, text=True, timeout=60)


def driver_check():
    version = Path("/proc/driver/nvidia/version").read_text()
    if not re.search(
        rf"^NVRM version: NVIDIA UNIX \S+ Kernel Module\s+{re.escape(DRIVER)}\s",
        version,
        re.M,
    ):
        raise ValueError(f"Expected loaded proprietary driver {DRIVER}")
    faults = GPU_FAULT.search(query("sudo", "-n", "journalctl", "-k", "-b", "--no-pager"))
    if faults:
        raise ValueError(f"GPU fault in this boot's kernel log ({faults[0]}). Stop and report.")


def inventory():
    rows = query(
        "nvidia-smi", "--query-gpu=index,uuid,pci.device_id,driver_version",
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


def run_case(args, uuid, runtime, *command):
    return subprocess.check_output(
        [
            "docker", "run", "--rm", "--pull=never", "--runtime", runtime,
            "--gpus", f"device={uuid}", "--network=none",
            "--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
            "--mount", f"type=bind,src={SOURCE},dst=/qualification,readonly",
            "--mount", f"type=bind,src={args.cuda_smoke},dst=/cuda-smoke,readonly",
            "--mount", f"type=bind,src={args.blender},dst=/opt/blender,readonly",
            "--tmpfs", "/scratch", "--env", "TMPDIR=/scratch",
            "--entrypoint", command[0], args.image, *command[1:],
        ],
        text=True,
        pass_fds=(200,),
    )


def qualify_card(args, index, uuid):
    lock_fd = 200
    if not os.path.samestat(os.fstat(lock_fd), os.stat(f"/run/lock/gpu-{index}.lock")):
        raise ValueError("Expected the host render farm GPU lock on fd 200")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    driver_check()
    if inventory()[uuid][0] != index:
        raise ValueError("GPU index changed while taking the lock")
    gpu = ET.fromstring(query("nvidia-smi", "-q", "-x", "-i", uuid)).find("./gpu")
    processes = gpu.find("processes") if gpu is not None else None
    if processes is None or len(processes) or (processes.text or "").strip().lower() not in (
        "", "none",
    ):
        raise ValueError("GPU has active graphics or compute processes, or process state is unavailable")

    print(f"Checking NVML visibility under {RUNTIME}", flush=True)
    listing = run_case(args, uuid, RUNTIME, "nvidia-smi", "-L")
    print(listing, end="", flush=True)
    if GPU_UUID.findall(listing) != [uuid] or len(listing.strip().splitlines()) != 1:
        raise ValueError("Sandbox NVML visibility differs from the selected GPU")
    driver_check()
    print(f"Checking CUDA device, compute and memory under {RUNTIME}", flush=True)
    print(run_case(args, uuid, RUNTIME, "/cuda-smoke"), end="", flush=True)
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

    devices = inventory()
    lanes = json.loads(args.lanes.read_text())["lanes"]
    if RUNTIME not in json.loads(query("docker", "info", "--format", "{{json .Runtimes}}")):
        raise ValueError(f"Docker runtime {RUNTIME} is unavailable")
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
    except (KeyError, OSError, ValueError, subprocess.TimeoutExpired, ET.ParseError) as error:
        sys.exit(f"Qualification stopped: {error}")
