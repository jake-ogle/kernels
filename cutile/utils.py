"""Shared benchmarking, verification, and device helpers for cuTile kernels."""

from collections.abc import Callable
import sys
import torch


def print_device_info() -> None:
    """Verify CUDA is available and print basic GPU info."""
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU detected. Run cuTile kernels on a machine with an NVIDIA GPU.")

    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    mem_gb = props.total_memory / (1024**3)
    print(
        f"Device {dev}: {props.name} "
        f"(SM {props.major}.{props.minor}, {props.multi_processor_count} SMs, {mem_gb:.1f} GB)"
    )


def benchmark_ms(fn: Callable[[], object], warmup: int = 10, iters: int = 50) -> float:
    """Measure average GPU execution time in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iters


def check_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    label: str = "kernel",
) -> None:
    """Verify tensor closeness against a reference and print max absolute error."""
    max_abs_err = (actual - expected).abs().max().item()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    print(f"PASS [{label}] (max abs err = {max_abs_err:.6g})")
