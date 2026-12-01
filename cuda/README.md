# CUDA C++ Kernels

Low-level SIMT CUDA C++ boilerplate for learning GPU architecture, memory hierarchy, synchronization, and ML kernel optimization.

## Prerequisites

- NVIDIA GPU + NVIDIA Driver
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc` on `PATH`)
- **Make** (for quick single-command builds) or **CMake >= 3.24** (recommended for IDE/`compile_commands.json` support)
- Optional: `nsys` (Nsight Systems) and `ncu` (Nsight Compute) for profiling

## Layout

```text
cuda/
├── README.md
├── CMakeLists.txt           # CMake build (auto-discovers or registers kernels)
├── Makefile                 # Fast nvcc build without CMake
├── include/
│   └── cuda_utils.cuh       # CUDA_CHECK, CudaTimer, cdiv, verify_close
└── kernels/
    ├── 01_vector_add.cu     # 1D elementwise vector add (memory-bound baseline)
    └── 02_matmul_tiled.cu   # Shared-memory tiled GEMM (compute/reuse starter)
```

## Build & Run

### Option A: Makefile (Fastest)

```bash
cd cuda

# Build all kernels in kernels/*.cu (auto-detects local GPU arch via -arch=native)
make

# Or target a specific GPU architecture (e.g. Ampere sm_80, Ada sm_89, Hopper sm_90, Blackwell sm_100)
make ARCH=sm_89

# Run individual kernels
./bin/01_vector_add
./bin/02_matmul_tiled

# Build and run all kernels
make run

# Clean artifacts
make clean
```

### Option B: CMake

```bash
cd cuda

# Configure (exports compile_commands.json for clangd)
cmake -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
# Optional: specify arch explicitly: -DCMAKE_CUDA_ARCHITECTURES=89

# Build all targets
cmake --build build -j

# Run
./build/01_vector_add
./build/02_matmul_tiled
```

## Adding a New Kernel

1. Create `kernels/03_my_kernel.cu` and `#include "cuda_utils.cuh"`.
2. **With Make**: It is picked up automatically by `make` (outputs to `bin/03_my_kernel`).
3. **With CMake**: Register one line in `CMakeLists.txt`:
   ```cmake
   add_cuda_kernel(03_my_kernel kernels/03_my_kernel.cu)
   ```

## Profiling Cheat Sheet

Before optimizing a kernel, measure whether it is **memory-bandwidth bound** or **compute bound**:

```bash
# 1. Inspect register usage and shared memory at compile time
nvcc -O3 -Iinclude --ptxas-options=-v -arch=native kernels/02_matmul_tiled.cu -o bin/02_matmul_tiled

# 2. Timeline trace (kernel launch overhead, CPU/GPU overlap, memcpy)
nsys profile --stats=true ./bin/02_matmul_tiled

# 3. Kernel-level roofline & hardware counters (may require sudo / profiling permissions)
ncu --set full ./bin/02_matmul_tiled
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed ./bin/01_vector_add
```

## Quick SIMT Reference

- **Thread index (1D)**: `int idx = blockIdx.x * blockDim.x + threadIdx.x;`
- **Grid sizing**: `int grid = cdiv(n, block_size);`
- **Warp size**: `32` threads execute in lockstep; keep contiguous threads accessing contiguous addresses for **coalesced** HBM loads.
- **Shared memory**: Fast on-chip scratchpad shared per thread block (`__shared__ float tile[BM][BN];`), synchronized with `__syncthreads()`.
- **Error checking**: Always wrap runtime calls in `CUDA_CHECK(...)` and check kernel launches with `CUDA_CHECK_LAST()`.
