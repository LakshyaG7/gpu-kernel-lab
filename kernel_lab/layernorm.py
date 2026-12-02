"""LayerNorm forward: an unfused PyTorch baseline and a fused Triton kernel.

The fused kernel handles one row per program: it loads the row once, computes
mean and variance in fp32 registers, applies the affine transform and writes
the result once. The unfused version makes several passes over memory.
"""
import torch
import triton
import triton.language as tl

MAX_FUSED_COLS = 16384


def layernorm_unfused(x, weight, bias, eps=1e-5):
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mean) / torch.sqrt(var + eps)
    return (y * weight.float() + bias.float()).to(x.dtype)


@triton.jit
def _layernorm_fwd_kernel(x_ptr, y_ptr, w_ptr, b_ptr, x_row_stride, y_row_stride,
                          n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    # Zero the padding lanes so they do not add to the variance.
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = diff * rstd * w + b
    tl.store(y_ptr + row * y_row_stride + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def layernorm(x, weight, bias, eps=1e-5):
    assert x.is_cuda and x.dim() == 2 and x.stride(1) == 1
    n_rows, n_cols = x.shape
    assert n_cols <= MAX_FUSED_COLS
    assert weight.shape == (n_cols,) and bias.shape == (n_cols,)
    block = triton.next_power_of_2(n_cols)
    num_warps = 16 if block >= 8192 else 8 if block >= 2048 else 4
    y = torch.empty_like(x)
    _layernorm_fwd_kernel[(n_rows,)](x, y, weight, bias, x.stride(0), y.stride(0),
                                     n_cols, eps, BLOCK_SIZE=block, num_warps=num_warps)
    return y
