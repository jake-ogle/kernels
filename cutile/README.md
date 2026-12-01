# cuTile Python Kernels (`cuda.tile`)

Tile-based GPU kernel boilerplate using NVIDIA's **cuTile Python** (`cuda.tile`) programming model alongside PyTorch tensors and streams.

Instead of indexing individual threads (SIMT), cuTile kernels operate on multi-dimensional **tiles**. The compiler (`tileiras`) lowers tile loads/stores and matrix operations (`ct.mma`) directly onto hardware features like TMA and Tensor Cores.

## Prerequisites

- **Hardware**: NVIDIA GPU supported by CUDA Tile IR
- **Driver**: NVIDIA Driver **r580+**
- **CUDA**: CUDA Toolkit **13.1+** (or install `cuda-tile[tileiras]` which bundles the Tile IR assembler)
- **Python**: **3.12+**

## Setup

### Using `uv` (Recommended)

```bash
cd cutile

# On a GPU machine (installs cuda-tile[tileiras], torch, and numpy):
uv sync --extra gpu

# On a non-GPU machine (e.g. macOS) for editing/linting only:
uv sync --extra dev
```

### Using `pip`

```bash
cd cutile
python3 -m venv .venv
source .venv/bin/activate

# Installs the package in editable mode + GPU dependencies
pip install -e ".[gpu]"

# If you already have system CUDA 13.1+ (with tileiras on PATH), you can use:
# pip install cuda-tile torch numpy
```

> **PyTorch vs. CuPy**: These starters use **PyTorch** tensors (`torch.cuda.current_stream()`) since most ML kernel learning benchmarks against PyTorch/cuBLAS. `cuda.tile` works identically with CuPy arrays via `cupy.cuda.get_current_stream()` or any object implementing DLPack / CUDA Array Interface.

## Layout

```text
cutile/
├── README.md
├── pyproject.toml           # Python 3.12+ config (uv / pip)
├── utils.py                 # CUDA event timer, correctness helper, env checks
└── kernels/
    ├── __init__.py
    ├── 01_vector_add.py     # 1D tiled vector addition + bandwidth benchmark
    └── 02_matmul.py         # 2D tiled GEMM with ct.mma vs. torch.matmul
```

## Running Kernels

```bash
cd cutile

# With uv:
uv run python -m kernels.01_vector_add
uv run python -m kernels.02_matmul

# Or with an activated virtualenv:
python kernels/01_vector_add.py
python kernels/02_matmul.py
```

## Adding a New Kernel

1. Create `kernels/03_my_kernel.py`.
2. Write a `@ct.kernel` function using `ct.Constant[int]` for compile-time tile sizes.
3. Launch with `ct.launch(torch.cuda.current_stream(), grid, my_kernel, args)`.
4. Verify against a PyTorch reference using `check_close(...)` and time with `benchmark_ms(...)` from `utils.py`.

## Core cuTile Primitives Cheat Sheet

| API | Role |
| :--- | :--- |
| `@ct.kernel` | Decorates a Python function as a cuTile GPU kernel entry point. |
| `ct.Constant[int]` | Marks a kernel argument (e.g. tile shape) as a compile-time constant. |
| `ct.bid(axis)` | Returns the block/tile ID along grid dimension `0`, `1`, or `2`. |
| `ct.cdiv(a, b)` | Ceiling division $\lceil a / b \rceil$ for computing grid or loop bounds. |
| `ct.num_tiles(arr, axis, shape)` | Number of tiles along `axis` when partitioning `arr` by `shape`. |
| `ct.load(arr, index=..., shape=..., padding_mode=ct.PaddingMode.ZERO)` | Loads a tile from global memory; zero-pads out-of-bounds edges. |
| `ct.store(arr, index=..., tile=...)` | Writes a tile back to global memory. |
| `ct.zeros(shape, dtype=ct.float32)` | Allocates an on-chip zero-initialized tile (e.g. FP32 accumulator). |
| `ct.mma(a, b, acc)` | Matrix multiply-accumulate (`a @ b + acc`), mapped to Tensor Cores. |
| `ct.astype(tile, dtype)` | Casts a tile to another dtype (e.g. FP32 accumulator -> FP16 output). |
| `ct.launch(stream, grid, kernel, args)` | Enqueues the kernel asynchronously on a CUDA stream. |

## References

- [NVIDIA cuTile Python Documentation](https://docs.nvidia.com/cuda/cutile-python/)
- [NVIDIA/cutile-python Examples](https://github.com/NVIDIA/cutile-python)
