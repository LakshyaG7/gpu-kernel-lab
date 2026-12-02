import pytest
import torch

from conftest import requires_cuda

pytestmark = requires_cuda

SHAPES = [(1, 1, 1), (17, 33, 65), (128, 128, 128), (300, 200, 100), (512, 1024, 256), (1024, 1024, 1024)]


def _inputs(M, N, K, dtype):
    a = torch.randn(M, K, device="cuda", dtype=dtype) * 0.1
    b = torch.randn(K, N, device="cuda", dtype=dtype) * 0.1
    return a, b


@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("group_m", [1, 8])
def test_triton_fixed(M, N, K, group_m):
    from kernel_lab.matmul import matmul
    a, b = _inputs(M, N, K, torch.float16)
    ref = (a.float() @ b.float()).half()
    torch.testing.assert_close(matmul(a, b, group_m=group_m), ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("M,N,K", SHAPES)
def test_triton_autotuned(M, N, K):
    from kernel_lab.matmul import matmul_autotuned
    a, b = _inputs(M, N, K, torch.float16)
    ref = (a.float() @ b.float()).half()
    torch.testing.assert_close(matmul_autotuned(a, b), ref, atol=1e-2, rtol=1e-2)


def test_triton_non_contiguous_b():
    from kernel_lab.matmul import matmul
    a, bt = _inputs(256, 192, 128, torch.float16)
    b = bt.t().contiguous().t()  # same values, column-major strides
    torch.testing.assert_close(matmul(a, b), (a.float() @ b.float()).half(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("name", ["naive_uncoalesced", "naive_coalesced", "smem_tiled", "blocktiled_1d"])
def test_cuda_kernels(M, N, K, name):
    from kernel_lab.cuda_matmul import kernels
    a, b = _inputs(M, N, K, torch.float32)
    torch.testing.assert_close(kernels()[name](a, b), a @ b, atol=1e-4, rtol=1e-4)
