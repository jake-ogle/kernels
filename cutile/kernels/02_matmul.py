"""02_matmul.py — 2D tiled matrix multiplication (C = A @ B) with NVIDIA cuTile.

Key concepts demonstrated:
- Compile-time tile sizes with ct.Constant[int]
- FP32 accumulation (ct.zeros(..., dtype=ct.float32)) for FP16/BF16 inputs
- Hardware Tensor Core lowering via ct.mma(a_tile, b_tile, acc)
- Direct throughput comparison (TFLOP/s) against PyTorch / cuBLAS

Things to explore next:
- Sweep (tm, tn, tk) tile sizes (e.g. 64x64x32, 128x128x32, 128x128x64)
- Add L2 cache swizzling (grouped block ordering across a 1D launch grid)
- Compare FP16 vs. BF16 vs. TF32/FP32 performance and accuracy
"""

from pathlib import Path
import sys

# Allow running either `python kernels/02_matmul.py` or `python -m kernels.02_matmul`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cuda.tile as ct
import torch

from utils import benchmark_ms, check_close, print_device_info

ConstInt = ct.Constant[int]


@ct.kernel
def matmul_kernel(A, B, C, tm: ConstInt, tn: ConstInt, tk: ConstInt):
    bid_m = ct.bid(0)
    bid_n = ct.bid(1)

    acc = ct.zeros((tm, tn), dtype=ct.float32)
    num_k_tiles = ct.num_tiles(A, axis=1, shape=(tm, tk))

    for k in range(num_k_tiles):
        a_tile = ct.load(A, index=(bid_m, k), shape=(tm, tk), padding_mode=ct.PaddingMode.ZERO)
        b_tile = ct.load(B, index=(k, bid_n), shape=(tk, tn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(a_tile, b_tile, acc)

    out = ct.astype(acc, C.dtype)
    ct.store(C, index=(bid_m, bid_n), tile=out)


def matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    tm: int = 128,
    tn: int = 128,
    tk: int = 32,
) -> torch.Tensor:
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[0]
    M, _ = A.shape
    _, N = B.shape
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    grid = (ct.cdiv(M, tm), ct.cdiv(N, tn), 1)
    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, (A, B, C, tm, tn, tk))
    return C


def main() -> None:
    print_device_info()

    M, N, K = 1024, 1024, 1024
    tm, tn, tk = 128, 128, 32
    dtype = torch.float16

    A = torch.randn((M, K), device="cuda", dtype=dtype)
    B = torch.randn((K, N), device="cuda", dtype=dtype)
    C = torch.empty((M, N), device="cuda", dtype=dtype)

    grid = (ct.cdiv(M, tm), ct.cdiv(N, tn), 1)

    def run_cutile():
        ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, (A, B, C, tm, tn, tk))

    # Correctness check against cuBLAS via PyTorch
    run_cutile()
    ref = torch.matmul(A, B)
    check_close(C, ref, atol=1e-2, rtol=1e-2, label="cutile matmul (fp16)")

    # Throughput benchmark
    flops = 2.0 * M * N * K
    cutile_ms = benchmark_ms(run_cutile)
    torch_ms = benchmark_ms(lambda: torch.matmul(A, B, out=C))

    cutile_tflops = flops / (cutile_ms * 1e9)
    torch_tflops = flops / (torch_ms * 1e9)

    print(
        f"cuTile matmul ({M}x{N}x{K}, tile={tm}x{tn}x{tk}): "
        f"{cutile_ms:.4f} ms | {cutile_tflops:.2f} TFLOP/s"
    )
    print(f"PyTorch matmul ({M}x{N}x{K}):                  {torch_ms:.4f} ms | {torch_tflops:.2f} TFLOP/s")


if __name__ == "__main__":
    main()
