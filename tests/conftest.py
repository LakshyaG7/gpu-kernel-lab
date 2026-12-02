import pytest
import torch

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


@pytest.fixture(autouse=True)
def _seed_and_no_tf32():
    torch.manual_seed(0)
    # Compare fp32 results against true fp32 cuBLAS, not TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
