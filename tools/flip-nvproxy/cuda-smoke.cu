// Copyright 2026 The gVisor Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void Check(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", action, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

__global__ void Square(int* data) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  data[i] *= data[i];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s GPU-UUID\n", argv[0]);
    return EXIT_FAILURE;
  }
  int count;
  Check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (count != 1) {
    std::fprintf(stderr, "Expected one CUDA device, found %d\n", count);
    return EXIT_FAILURE;
  }
  cudaDeviceProp properties;
  Check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  constexpr char kHex[] = "0123456789abcdef";
  char uuid[sizeof("GPU-00000000-0000-0000-0000-000000000000")] = "GPU-";
  std::size_t pos = 4;
  for (std::size_t i = 0; i < sizeof(properties.uuid.bytes); ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) {
      uuid[pos++] = '-';
    }
    const auto byte = static_cast<unsigned char>(properties.uuid.bytes[i]);
    uuid[pos++] = kHex[byte >> 4];
    uuid[pos++] = kHex[byte & 0xf];
  }
  if (std::strcmp(uuid, argv[1]) != 0) {
    std::fprintf(stderr, "Expected CUDA device %s, found %s\n", argv[1], uuid);
    return EXIT_FAILURE;
  }
  std::printf("CUDA device %s (%s), compute capability %d.%d, %zu bytes global memory\n",
              properties.name, uuid, properties.major, properties.minor,
              properties.totalGlobalMem);

  constexpr int kBlocks = 16;
  constexpr int kThreads = 128;
  constexpr int kElements = kBlocks * kThreads;
  int host[kElements];
  for (int i = 0; i < kElements; ++i) {
    host[i] = i + 1;
  }

  int* device;
  Check(cudaMalloc(&device, sizeof(host)), "cudaMalloc");
  Check(cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice),
        "host-to-device copy");
  Square<<<kBlocks, kThreads>>>(device);
  Check(cudaGetLastError(), "kernel launch");
  Check(cudaDeviceSynchronize(), "kernel completion");
  Check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost),
        "device-to-host copy");
  Check(cudaFree(device), "cudaFree");

  for (int i = 0; i < kElements; ++i) {
    if (host[i] != (i + 1) * (i + 1)) {
      std::fprintf(stderr, "Incorrect result at %d: %d\n", i, host[i]);
      return EXIT_FAILURE;
    }
  }
  std::printf("CUDA compute and memory passed (%d elements)\n", kElements);
  return EXIT_SUCCESS;
}
