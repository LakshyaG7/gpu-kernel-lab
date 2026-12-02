import pytest
import torch
import torch.nn.functional as F

from conftest import requires_cuda

pytestmark = requires_cuda


@pytest.mark.parametrize("shape", [(1, 1), (5, 33), (128, 768), (64, 1000), (32, 4096), (4, 16384)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_layernorm_matches_torch(shape, dtype):
    from kernel_lab.layernorm import layernorm
    n = shape[1]
    x = torch.randn(shape, device="cuda", dtype=dtype) * 3 + 1
    w = torch.randn(n, device="cuda", dtype=dtype)
    b = torch.randn(n, device="cuda", dtype=dtype)
    ref = F.layer_norm(x.float(), (n,), w.float(), b.float(), eps=1e-5).to(dtype)
    tol = 1e-4 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(layernorm(x, w, b), ref, atol=tol, rtol=tol)


def test_unfused_matches_torch():
    from kernel_lab.layernorm import layernorm_unfused
    x = torch.randn(64, 512, device="cuda")
    w = torch.randn(512, device="cuda")
    b = torch.randn(512, device="cuda")
    torch.testing.assert_close(layernorm_unfused(x, w, b), F.layer_norm(x, (512,), w, b),
                               atol=1e-4, rtol=1e-4)
