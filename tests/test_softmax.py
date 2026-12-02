import pytest
import torch

from conftest import requires_cuda

pytestmark = requires_cuda

SHAPES = [(1, 1), (3, 7), (128, 1000), (64, 1823), (256, 4096), (8, 16384)]


def _ref(x):
    return torch.softmax(x.float(), dim=-1).to(x.dtype)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fused_matches_torch(shape, dtype):
    from kernel_lab.softmax import softmax_fused
    x = torch.randn(shape, device="cuda", dtype=dtype) * 4
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(softmax_fused(x), _ref(x), atol=tol, rtol=tol)


@pytest.mark.parametrize("shape", SHAPES + [(4, 50000), (2, 131072)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_online_matches_torch(shape, dtype):
    from kernel_lab.softmax import softmax_online
    x = torch.randn(shape, device="cuda", dtype=dtype) * 4
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(softmax_online(x), _ref(x), atol=tol, rtol=tol)


def test_unfused_matches_torch():
    from kernel_lab.softmax import softmax_unfused
    x = torch.randn(64, 777, device="cuda")
    torch.testing.assert_close(softmax_unfused(x), torch.softmax(x, -1), atol=1e-6, rtol=1e-5)


def test_large_values_do_not_overflow():
    from kernel_lab.softmax import softmax_fused, softmax_online
    x = torch.full((4, 1000), 1000.0, device="cuda")
    x[:, 0] = 1010.0
    for fn in (softmax_fused, softmax_online):
        y = fn(x)
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y, torch.softmax(x, -1))


def test_rows_sum_to_one_with_strided_rows():
    from kernel_lab.softmax import softmax_fused, softmax_online
    big = torch.randn(32, 2048, device="cuda")
    x = big[:, :1500]  # rows are contiguous but the row stride is 2048
    for fn in (softmax_fused, softmax_online):
        torch.testing.assert_close(fn(x).sum(-1), torch.ones(32, device="cuda"))
