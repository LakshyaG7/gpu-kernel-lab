"""Builds the CUDA C++ matmul kernels in csrc/matmul.cu as a PyTorch extension.

The first call compiles with nvcc (about a minute); later calls reuse the build.
"""
from pathlib import Path

from torch.utils.cpp_extension import load_inline

_SRC = Path(__file__).resolve().parent / "csrc" / "matmul.cu"
_FUNCTIONS = [
    "matmul_naive_uncoalesced",
    "matmul_naive_coalesced",
    "matmul_smem_tiled",
    "matmul_blocktiled_1d",
]
_module = None


def load(verbose=False):
    global _module
    if _module is None:
        decls = "\n".join("torch::Tensor {}(torch::Tensor a, torch::Tensor b);".format(f)
                          for f in _FUNCTIONS)
        _module = load_inline(
            name="kernel_lab_cuda_matmul",
            cpp_sources=decls,
            cuda_sources=_SRC.read_text(),
            functions=_FUNCTIONS,
            extra_cuda_cflags=["-O3"],
            verbose=verbose,
        )
    return _module


def kernels():
    """Name -> callable for every CUDA kernel, in ladder order."""
    mod = load()
    return {
        "naive_uncoalesced": mod.matmul_naive_uncoalesced,
        "naive_coalesced": mod.matmul_naive_coalesced,
        "smem_tiled": mod.matmul_smem_tiled,
        "blocktiled_1d": mod.matmul_blocktiled_1d,
    }
