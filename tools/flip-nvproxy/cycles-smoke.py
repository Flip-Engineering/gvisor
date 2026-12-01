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

"""Render a small Blender Cycles scene on the sole CUDA device."""

import bpy

scene = bpy.context.scene
scene.render.engine = "CYCLES"
preferences = bpy.context.preferences.addons["cycles"].preferences
preferences.compute_device_type = "CUDA"
preferences.refresh_devices()
devices = [device for device in preferences.devices if device.type == "CUDA"]
if len(devices) != 1:
    raise RuntimeError(f"Expected one Cycles CUDA device, found {len(devices)}")
for device in preferences.devices:
    device.use = device.type == "CUDA"
print(f"Cycles CUDA device: {devices[0].name}", flush=True)

scene.cycles.device = "GPU"
scene.cycles.samples = 4
scene.cycles.seed = 1
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = False
scene.render.resolution_x = 64
scene.render.resolution_y = 64
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = "/scratch/cycles.png"
if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
    raise RuntimeError("Cycles render did not finish")

image = bpy.data.images.load(scene.render.filepath)
if tuple(image.size) != (64, 64):
    raise RuntimeError(f"Unexpected render dimensions: {tuple(image.size)}")
pixels = list(image.pixels)
luminance = [sum(pixels[i:i + 3]) / 3 for i in range(0, len(pixels), 4)]
if max(luminance) - min(luminance) < 0.05:
    raise RuntimeError("Cycles render has no visible scene")
print(f"Cycles render mean: {sum(luminance) / len(luminance):.8f}", flush=True)
