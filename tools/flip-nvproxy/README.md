# Flip GPU qualification on atari-homelab

The branch extends Flip's gVisor master for the proprietary NVIDIA 580.196.11
driver. Its CUDA probe targets GV100 and GA100. The representative Flip job is
a Blender Cycles CUDA render. The qualifier compares that render with the same
scene on runc and records both results in a separate log for each GPU.

## Prepare from the branch

The upstream Bazel release target puts runsc and its matching sidecars in the
installed layout. Use the full output directory when installing.

```sh
mkdir -p .baton-validation/release .baton-validation/scratch
export TMPDIR="$PWD/.baton-validation/scratch"
make build TARGETS=//:release
make copy TARGETS=//:release DESTINATION="$PWD/.baton-validation/release"
(
  cd .baton-validation/release
  sha512sum runsc > ../runsc.sha512
  find . -type f -print0 | sort -z | xargs -0 sha512sum > ../release.sha512
)

/usr/local/cuda-12.8/bin/nvcc -O2 \
  -gencode arch=compute_70,code=sm_70 \
  -gencode arch=compute_80,code=sm_80 \
  tools/flip-nvproxy/cuda-smoke.cu -o .baton-validation/cuda-smoke
docker build --tag flip-nvproxy-qualification:local tools/flip-nvproxy
```

## Lead-only installation

After the scheduled reboot, confirm the driver verification service ran
successfully this boot and verified the four cards. Use a shell on atari-homelab
in this checkout.

```sh
sudo journalctl -b -u nvidia-r580-pg199-verify.service --no-pager
grep -E '^NVRM version: NVIDIA UNIX [^ ]+ Kernel Module +580\.196\.11 ' \
  /proc/driver/nvidia/version
```

After confirming those results, run the following in Bash. Docker applies the
additional runtime on a configuration reload.

```bash
set -eo pipefail
release=/usr/local/libexec/gvisor/flip-580.196.11
(cd .baton-validation/release && sha512sum -c ../release.sha512)
sudo install -d -m 0755 "$release"
sudo cp -a --no-preserve=ownership .baton-validation/release/. "$release/"
sudo "$release/runsc" install --runtime=runsc-nvproxy --clobber=false \
  --download-sidecars=NEVER --require-sidecars=ALWAYS -- \
  --platform=systrap --overlay2=none --nvproxy \
  --nvproxy-allowed-driver-capabilities=compute,utility,graphics,video
sudo dockerd --validate --config-file=/etc/docker/daemon.json
sudo systemctl reload docker
docker --host unix:///var/run/docker.sock info \
  --format '{{json (index .Runtimes "runsc-nvproxy")}}' \
  | jq -e --arg path "$release/runsc" \
    '.path == $path and .runtimeArgs == [
      "--platform=systrap", "--overlay2=none", "--nvproxy",
      "--nvproxy-allowed-driver-capabilities=compute,utility,graphics,video"
    ]'
```

The loaded Docker runtime should show this entry.

```json
{
  "runsc-nvproxy": {
    "path": "/usr/local/libexec/gvisor/flip-580.196.11/runsc",
    "runtimeArgs": [
      "--platform=systrap",
      "--overlay2=none",
      "--nvproxy",
      "--nvproxy-allowed-driver-capabilities=compute,utility,graphics,video"
    ]
  }
}
```

## Qualify each card

Use the host account authorized to use Docker, read this boot's kernel journal
with `sudo -n journalctl`, and take the render farm's
`/usr/local/bin/hc-gpu-lock` locks. Review the current WORKER-LANES.json.
Some render farm launchers use the farm's admission controls, so keep
admission paused until qualification ends. Before starting, confirm the
selected cards have no live render admissions, including jobs admitted
before the pause that have yet to start. Keep ad hoc render launches out of
this maintenance window.

```sh
farm=/mnt/nvme4tb/automated-content-pipeline-homelab-20261002
python3 "$farm/runtime_launch.py" -- farm.py admission status
# If admission is active, pause it through the farm's existing control.
python3 "$farm/runtime_launch.py" -- farm.py admission pause \
  --reason "Qualify Flip nvproxy on driver 580.196.11"
```

`--include-off-lane` explicitly includes idle cards outside an Active render
lane. This is needed to cover all four when the manifest omits or disables a
card. The qualifier takes each card's nonblocking lock, checks for existing GPU
processes, and keeps the lock through both runtimes. It begins with the PG199.
Any detected GPU fault stops the run. A stalled Docker command is reported in
the card log while the qualifier holds the lock. Leave the lock and processes
in place and report the card and last logged check.

```sh
tools/flip-nvproxy/qualify.py \
  --include-off-lane \
  --cuda-smoke .baton-validation/cuda-smoke \
  --blender /opt/blender/blender-5.2.2-linux-x64 \
  --logs ".baton-validation/qualification-$(date -u +%Y%m%dT%H%M%SZ)"
```

A passing run reports 4/4 cards and each card log lists its GPU UUID in NVML
and CUDA, the verified memory round trip, and the Cycles mean-luminance smoke
comparison under both runtimes. Full Flip workload parity also requires
Riff audio, production rendering and model inference canaries. If a card
fails, retain its log and the driver verification journal. For a proxy
rejection, capture the matching runsc debug log so the denied command and
parameter layout can be checked against NVIDIA's driver ABI.

After a clean finish, restore admission if you paused it for this run.

```sh
python3 "$farm/runtime_launch.py" -- farm.py admission resume \
  --reason "Finished Flip nvproxy qualification"
```
