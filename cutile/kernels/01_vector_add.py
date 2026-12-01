"""01_vector_add.py — 1D elementwise vector addition with NVIDIA cuTile.

Things to explore next:
- Sweep tile_size (128, 256, 512, 1024, 2048) and compare effective GB/s.
- Try non-multiple N to observe PaddingMode.ZERO boundary handling.
- Fuse an activation (e.g., c = relu(a + b)) and compare against unfused PyTorch ops.
"""

from pathlib import Path
import sys

# Allow running either `python kernels/01_vector_add.py` or `python -m kernels.01_vector_add`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cuda.tile as ct
import torch

from utils import benchmark_ms, check_close, print_device_info

ConstInt = ct.Constant[int]


@ct.kernel
def vector_add_kernel(a, b, c, tile_size: ConstInt):
    pid = ct.bid(0)

    a_tile = ct.load(a, index=(pid,), shape=(tile_size,), padding_mode=ct.PaddingMode.ZERO)
    b_tile = ct.load(b, index=(pid,), shape=(tile_size,), padding_mode=ct.PaddingMode.ZERO)

    c_tile = a_tile + b_tile
    ct.store(c, index=(pid,), tile=c_tile)


def vector_add(a: torch.Tensor, b: torch.Tensor, tile_size: int = 1024) -> torch.Tensor:
    assert a.shape == b.shape and a.ndim == 1
    c = torch.empty_like(a)
    grid = (ct.cdiv(a.shape[0], tile_size), 1, 1)
    ct.launch(torch.cuda.current_stream(), grid, vector_add_kernel, (a, b, c, tile_size))
    return c


def main() -> None:
    print_device_info()

    n = 1 << 22  # 4,194,304 elements (~16 MB per fp32 tensor)
    tile_size = 1024

    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)

    grid = (ct.cdiv(n, tile_size), 1, 1)

    def run_cutile():
        ct.launch(torch.cuda.current_stream(), grid, vector_add_kernel, (a, b, c, tile_size))

    # Correctness check
    run_cutile()
    ref = a + b
    check_close(c, ref, atol=1e-5, rtol=1e-5, label="cutile vector_add")

    # Benchmark: 2 reads (a, b) + 1 write (c) = 3 * nbytes
    total_bytes = 3 * a.numel() * a.element_size()
    cutile_ms = benchmark_ms(run_cutile)
    torch_ms = benchmark_ms(lambda: torch.add(a, b, out=c))

    cutile_gb_s = total_bytes / (cutile_ms * 1e6)
    torch_gb_s = total_bytes / (torch_ms * 1e6)

    print(f"cuTile vector_add (N={n}, tile={tile_size}): {cutile_ms:.4f} ms | {cutile_gb_s:.2f} GB/s")
    print(f"PyTorch torch.add (N={n}):              {torch_ms:.4f} ms | {torch_gb_s:.2f} GB/s")


if __name__ == "__main__":
    main()
