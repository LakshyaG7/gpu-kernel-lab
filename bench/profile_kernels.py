"""Profiles each softmax and LayerNorm variant with the PyTorch profiler (CUPTI).

For every variant it records how many GPU kernels one call launches and how
much GPU time they take, then writes results/<gpu>/profile.md plus a Chrome
trace (open in chrome://tracing or https://ui.perfetto.dev).

    python bench/profile_kernels.py
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from kernel_lab import layernorm as ln  # noqa: E402
from kernel_lab import softmax as sm  # noqa: E402

ITERS = 20


def is_gpu_kernel(event):
    return str(getattr(event, "device_type", "")).endswith("CUDA") and "Memcpy" not in event.name


def profile_variant(fn):
    fn()  # compile / warm up outside the profiled region
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(ITERS):
            fn()
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if is_gpu_kernel(e)]
    gpu_us = sum(e.time_range.elapsed_us() for e in kernels) / ITERS
    names = Counter(e.name for e in kernels)
    return prof, len(kernels) / ITERS, gpu_us, names


def main():
    assert torch.cuda.is_available(), "needs an NVIDIA GPU"
    gpu = torch.cuda.get_device_name()
    out_dir = ROOT / "results" / gpu.lower().replace(" ", "-")
    out_dir.mkdir(parents=True, exist_ok=True)

    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    w = torch.randn(4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, device="cuda", dtype=torch.float16)
    variants = {
        "softmax / torch_unfused": lambda: sm.softmax_unfused(x),
        "softmax / torch_softmax": lambda: torch.softmax(x, dim=-1),
        "softmax / triton_fused": lambda: sm.softmax_fused(x),
        "softmax / triton_online": lambda: sm.softmax_online(x),
        "layernorm / torch_unfused": lambda: ln.layernorm_unfused(x, w, b),
        "layernorm / torch_layer_norm": lambda: F.layer_norm(x, (4096,), w, b),
        "layernorm / triton_fused": lambda: ln.layernorm(x, w, b),
    }

    lines = ["# Kernel profile on {} (input 4096 x 4096 fp16, {} calls each)".format(gpu, ITERS), "",
             "| variant | kernels per call | GPU time per call (us) |", "|---|---|---|"]
    details = []
    for label, fn in variants.items():
        prof, per_call, gpu_us, names = profile_variant(fn)
        lines.append("| {} | {:.0f} | {:.1f} |".format(label, per_call, gpu_us))
        details += ["### " + label, ""] + [
            "- `{}` x{}".format(name[:90], count // ITERS) for name, count in names.most_common()] + [""]
        print("{:<32} {:>3.0f} kernels/call {:>9.1f} us/call".format(label, per_call, gpu_us))
        if label.endswith("torch_unfused") or label.endswith("triton_fused"):
            safe = label.replace(" / ", "_")
            prof.export_chrome_trace(str(out_dir / "trace_{}.json".format(safe)))

    (out_dir / "profile.md").write_text("\n".join(lines + ["", "## Kernels launched", ""] + details))
    print("\nWrote", out_dir / "profile.md")


if __name__ == "__main__":
    main()
