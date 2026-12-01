# Kernels

A hands-on workspace for learning GPU programming and ML kernels across two NVIDIA programming models side-by-side:

- **[`cuda/`](./cuda/README.md)** — Low-level **SIMT CUDA C++** (`nvcc`), where you manage threads, warps, blocks, shared memory, synchronization, and memory coalescing explicitly.
- **[`cutile/`](./cutile/README.md)** — High-level **tile-based Python** (`cuda.tile` / cuTile, CUDA 13.1+), where you express computations on multi-dimensional tiles and let the compiler map loads, stores, and matrix multiply-accumulate (`ct.mma`) to TMA and Tensor Cores.

## Repository Layout

```text
kernels/
├── README.md                  # You are here
├── .gitignore
├── cuda/                      # SIMT CUDA C++ kernels
│   ├── README.md              # Build, run, and profiling guide
│   ├── CMakeLists.txt         # Modern CMake build (add new kernels in 1 line)
│   ├── Makefile               # Quick nvcc build without CMake
│   ├── include/
│   │   └── cuda_utils.cuh     # Error checking, cudaEvent timer, verification
│   └── kernels/
│       ├── 01_vector_add.cu   # Bandwidth-bound elementwise starter
│       └── 02_matmul_tiled.cu # Shared-memory tiled GEMM starter
└── cutile/                    # Tile-based Python kernels (cuda.tile)
    ├── README.md              # Setup, API cheat sheet, and run guide
    ├── pyproject.toml         # Python 3.12+ project config (uv / pip)
    ├── utils.py               # CUDA event benchmarking & correctness checks
    └── kernels/
        ├── 01_vector_add.py   # 1D tile vector addition
        └── 02_matmul.py       # 2D tiled GEMM with ct.mma (Tensor Cores)
```

## SIMT (`cuda/`) vs. Tile (`cutile/`) Mental Model

Implementing the same kernel in both directories is a great way to build intuition for what modern GPU compilers automate and what hardware bottlenecks remain:

| Concept | CUDA C++ (`cuda/`) | cuTile Python (`cutile/`) |
| :--- | :--- | :--- |
| Programming granularity | Per-thread (SIMT) | Per-tile / per-block |
| Coordinates | `blockIdx`, `threadIdx`, `blockDim` | `ct.bid(axis)` |
| Global <-> on-chip data movement | Manual loads + `__shared__` + `__syncthreads()` | `ct.load(...)` / `ct.store(...)` (compiler lowers to TMA/async copy) |
| Boundary handling | Manual `if (idx < n)` guards | `padding_mode=ct.PaddingMode.ZERO` |
| Matrix multiply-accumulate | Manual tiling or WMMA/MMA PTX | `ct.mma(a_tile, b_tile, acc)` |
| Launch | `kernel<<<grid, block, smem, stream>>>(...)` | `ct.launch(stream, grid, kernel, args)` |

## Suggested ML Kernel Learning Progression

Try implementing each kernel in both `cuda/` and `cutile/`, verifying against a reference (CPU or PyTorch), and measuring **effective bandwidth (GB/s)** or **throughput (TFLOP/s)**:

1. **Vector Add** *(included)* — Grid/block math, memory bandwidth baseline.
2. **Fused Elementwise Ops** (e.g., SiLU / GeLU / ReLU + bias) — Arithmetic intensity and why kernel fusion saves HBM reads/writes.
3. **Parallel Reduction & Online Softmax** — Warp shuffles (`__shfl_down_sync`), shared-memory reductions, numerical stability.
4. **LayerNorm / RMSNorm** — Multi-pass vs. Welford single-pass reductions, vectorized `float4` loads.
5. **Tiled GEMM** *(included)* — Shared memory tiling, bank conflicts, double buffering, Tensor Cores (`ct.mma` / WMMA).
6. **FlashAttention (Forward)** — Tiling Q/K/V, online softmax rescaling, avoiding $O(N^2)$ HBM materialization.

## Quick Start

- **CUDA C++**: See [`cuda/README.md`](./cuda/README.md) for `make` / `cmake` build commands and `nsys` / `ncu` profiling tips.
- **cuTile Python**: See [`cutile/README.md`](./cutile/README.md) for `uv` / `pip` setup (CUDA 13.1+ & NVIDIA Driver r580+) and running starter kernels.

> **Developing on macOS / non-NVIDIA machines?**
> You can edit and lint locally, then sync to a Linux machine with an NVIDIA GPU (via SSH / VS Code Remote / `rsync`) to compile and benchmark.

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA cuTile Python Documentation](https://docs.nvidia.com/cuda/cutile-python/)
- [NVIDIA/cutile-python on GitHub](https://github.com/NVIDIA/cutile-python)
- [Nsight Compute CLI (`ncu`) Docs](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)
