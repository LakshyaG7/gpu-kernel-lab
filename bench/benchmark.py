"""Benchmarks every kernel against PyTorch / cuBLAS and writes results.

    python bench/benchmark.py            # full run (~5-10 min on a T4)
    python bench/benchmark.py --quick    # fewer sizes

Writes results/<gpu>/results.json, results.csv, summary.md and one plot per op.
Memory-bound ops are reported in GB/s (minimum bytes moved / time); matmuls in TFLOP/s.
"""
import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
from triton.testing import do_bench  # noqa: E402

from kernel_lab import layernorm as ln  # noqa: E402
from kernel_lab import matmul as mm  # noqa: E402
from kernel_lab import softmax as sm  # noqa: E402

# Published peak DRAM bandwidth (GB/s), used only for the "% of peak" column.
PEAK_GBPS = {"T4": 320, "L4": 300, "P100": 732, "V100": 900, "A10": 600,
             "A100": 1555, "H100": 3350}


def spec_bandwidth(gpu_name):
    for key in sorted(PEAK_GBPS, key=len, reverse=True):
        if key in gpu_name:
            return PEAK_GBPS[key]
    return None


def time_ms(fn):
    """Median, 20th and 80th percentile runtime in ms (CUDA-event timed, L2 flushed)."""
    med, lo, hi = do_bench(fn, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8])
    return med, lo, hi


def record(rows, op, provider, size, dtype, ms, metric, value, extra=None):
    row = {"op": op, "provider": provider, "size": size, "dtype": str(dtype).replace("torch.", ""),
           "ms": round(ms[0], 5), "ms_p20": round(ms[1], 5), "ms_p80": round(ms[2], 5),
           "metric": metric, "value": round(value, 2)}
    if extra:
        row.update(extra)
    rows.append(row)
    print("{:<10} {:<20} {:<16} {:>9.4f} ms  {:>9.2f} {}".format(op, provider, str(size), ms[0], value, metric))


def bench_copy(rows):
    """Device-to-device copy: a practical ceiling for memory-bound kernels."""
    n = 64 * 1024 * 1024
    x = torch.empty(n, device="cuda", dtype=torch.float16)
    y = torch.empty_like(x)
    ms = time_ms(lambda: y.copy_(x))
    gbps = 2 * x.numel() * x.element_size() / (ms[0] * 1e-3) / 1e9
    record(rows, "copy", "torch_copy", n, x.dtype, ms, "GB/s", gbps)
    return gbps


def bench_softmax(rows, sizes, dtype=torch.float16, n_rows=4096):
    providers = {
        "torch_unfused": sm.softmax_unfused,
        "torch_softmax": lambda x: torch.softmax(x, dim=-1),
        "triton_fused": sm.softmax_fused,
        "triton_online": sm.softmax_online,
    }
    for n in sizes:
        x = torch.randn(n_rows, n, device="cuda", dtype=dtype)
        bytes_moved = 2 * x.numel() * x.element_size()  # read x once, write y once
        for name, fn in providers.items():
            if name == "triton_fused" and n > sm.MAX_FUSED_COLS:
                continue
            ms = time_ms(lambda: fn(x))
            record(rows, "softmax", name, n, dtype, ms, "GB/s", bytes_moved / (ms[0] * 1e-3) / 1e9)


def bench_layernorm(rows, sizes, dtype=torch.float16, n_rows=4096):
    for n in sizes:
        x = torch.randn(n_rows, n, device="cuda", dtype=dtype)
        w = torch.randn(n, device="cuda", dtype=dtype)
        b = torch.randn(n, device="cuda", dtype=dtype)
        bytes_moved = 2 * x.numel() * x.element_size() + 2 * w.numel() * w.element_size()
        providers = {
            "torch_unfused": lambda: ln.layernorm_unfused(x, w, b),
            "torch_layer_norm": lambda: F.layer_norm(x, (n,), w, b),
            "triton_fused": lambda: ln.layernorm(x, w, b),
        }
        for name, fn in providers.items():
            ms = time_ms(fn)
            record(rows, "layernorm", name, n, dtype, ms, "GB/s", bytes_moved / (ms[0] * 1e-3) / 1e9)


def bench_matmul_fp16(rows, sizes):
    for n in sizes:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        flops = 2 * n * n * n
        providers = {
            "cublas": lambda: torch.matmul(a, b),
            "triton_row_order": lambda: mm.matmul(a, b, group_m=1),
            "triton_grouped": lambda: mm.matmul(a, b, group_m=8),
            "triton_autotuned": lambda: mm.matmul_autotuned(a, b),
        }
        for name, fn in providers.items():
            ms = time_ms(fn)
            extra = {"config": mm.best_config(n, n, n)} if name == "triton_autotuned" else None
            record(rows, "matmul_fp16", name, n, torch.float16, ms, "TFLOP/s",
                   flops / (ms[0] * 1e-3) / 1e12, extra)


def bench_matmul_cuda_fp32(rows, sizes):
    from kernel_lab.cuda_matmul import kernels
    torch.backends.cuda.matmul.allow_tf32 = False
    ladder = kernels()
    for n in sizes:
        a = torch.randn(n, n, device="cuda")
        b = torch.randn(n, n, device="cuda")
        flops = 2 * n * n * n
        providers = dict(ladder)
        providers["cublas"] = torch.matmul
        for name, fn in providers.items():
            ms = time_ms(lambda: fn(a, b))
            record(rows, "matmul_fp32_cuda", name, n, torch.float32, ms, "TFLOP/s",
                   flops / (ms[0] * 1e-3) / 1e12)


def write_summary(rows, info, out_dir):
    lines = ["# Results on {}".format(info["gpu"]), "",
             "torch {} | triton {} | CUDA {}".format(info["torch"], info["triton"], info["cuda"]), "",
             "Measured copy bandwidth: {:.0f} GB/s{}".format(
                 info["copy_gbps"],
                 " (spec peak {} GB/s)".format(info["spec_gbps"]) if info["spec_gbps"] else ""), ""]
    for op in [r["op"] for r in rows if r["op"] != "copy"]:
        if "## " + op in lines:
            continue
        op_rows = [r for r in rows if r["op"] == op]
        providers = list(dict.fromkeys(r["provider"] for r in op_rows))
        sizes = list(dict.fromkeys(r["size"] for r in op_rows))
        metric = op_rows[0]["metric"]
        lines += ["## " + op, "", "{} ({}, higher is better)".format(metric, op_rows[0]["dtype"]), "",
                  "| size | " + " | ".join(providers) + " |",
                  "|---" * (len(providers) + 1) + "|"]
        for s in sizes:
            cells = []
            for p in providers:
                match = [r for r in op_rows if r["size"] == s and r["provider"] == p]
                cells.append("{:.1f}".format(match[0]["value"]) if match else "-")
            lines.append("| {} | ".format(s) + " | ".join(cells) + " |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines))


def plot(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    for op in dict.fromkeys(r["op"] for r in rows if r["op"] != "copy"):
        op_rows = [r for r in rows if r["op"] == op]
        fig, ax = plt.subplots(figsize=(7, 4))
        for p in dict.fromkeys(r["provider"] for r in op_rows):
            pts = [(r["size"], r["value"]) for r in op_rows if r["provider"] == p]
            ax.plot([s for s, _ in pts], [v for _, v in pts], marker="o", label=p)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N (columns)" if "matmul" not in op else "N (square matrices)")
        ax.set_ylabel(op_rows[0]["metric"])
        ax.set_title(op)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "{}.png".format(op), dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-cuda", action="store_true", help="skip the CUDA C++ extension")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "needs an NVIDIA GPU"

    gpu = torch.cuda.get_device_name()
    out_dir = ROOT / "results" / gpu.lower().replace(" ", "-")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        row_sizes, mm_sizes, cuda_sizes = [1024, 4096], [1024, 2048], [512, 1024]
    else:
        row_sizes = [256, 512, 1024, 2048, 4096, 8192, 16384]
        mm_sizes = [512, 1024, 2048, 4096]
        cuda_sizes = [256, 512, 1024, 2048]

    rows = []
    copy_gbps = bench_copy(rows)
    bench_softmax(rows, row_sizes + ([] if args.quick else [32768]))
    bench_layernorm(rows, [n for n in row_sizes if n >= 512])
    bench_matmul_fp16(rows, mm_sizes)
    errors = []
    if not args.skip_cuda:
        try:
            bench_matmul_cuda_fp32(rows, cuda_sizes)
        except Exception:  # keep the other results if nvcc is missing
            errors.append(traceback.format_exc())
            print(errors[-1])

    info = {"gpu": gpu, "torch": torch.__version__, "triton": triton.__version__,
            "cuda": torch.version.cuda, "copy_gbps": copy_gbps, "spec_gbps": spec_bandwidth(gpu),
            "errors": errors}
    (out_dir / "results.json").write_text(json.dumps({"info": info, "rows": rows}, indent=2))
    keys = sorted({k for r in rows for k in r})
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, info, out_dir)
    plot(rows, out_dir)
    print("\nWrote results to", out_dir)


if __name__ == "__main__":
    main()
