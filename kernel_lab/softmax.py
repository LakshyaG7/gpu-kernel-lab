"""Row-wise softmax: an unfused PyTorch baseline and two Triton kernels.

softmax_unfused  - five separate PyTorch ops, each one a kernel launch and a
                   full pass over global memory.
softmax_fused    - one Triton program per row; the whole row stays in
                   registers, so the input is read once and the output written once.
softmax_online   - one Triton program per row that walks the row in tiles with a
                   running max and running sum (online softmax), so it works for
                   rows too long to fit in registers. Reads the input twice.
"""
import torch
import triton
import triton.language as tl

# Above this row length the fused kernel needs too many registers per program.
MAX_FUSED_COLS = 16384


def softmax_unfused(x):
    x_max = x.max(dim=-1, keepdim=True).values
    z = x - x_max
    num = torch.exp(z)
    den = num.sum(dim=-1, keepdim=True)
    return num / den


@triton.jit
def _softmax_fused_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    # Padding lanes load -inf so they do not affect the max and exp() to 0.
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=float("-inf"))
    x = x.to(tl.float32)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    y = num / den
    tl.store(out_ptr + row * out_row_stride + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_online_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    in_row = in_ptr + row * in_row_stride
    out_row = out_ptr + row * out_row_stride
    offs = tl.arange(0, BLOCK_SIZE)

    # Pass 1: per-lane running max m and running sum s of exp(x - m).
    m = tl.full([BLOCK_SIZE], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK_SIZE], tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offs
        x = tl.load(in_row + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, x)
        # A lane that has only seen padding still has m_new = -inf. Use 0 there so
        # we never compute exp(-inf - -inf) = NaN; both exp() terms are then 0.
        safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        s = s * tl.exp(m - safe) + tl.exp(x - safe)
        m = m_new

    # Combine the lanes into one max and one sum for the row.
    row_max = tl.max(m, axis=0)
    row_sum = tl.sum(s * tl.exp(m - row_max), axis=0)

    # Pass 2: normalise and write.
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(in_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - row_max) / row_sum
        tl.store(out_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _num_warps(block_size):
    if block_size >= 8192:
        return 16
    if block_size >= 2048:
        return 8
    return 4


def _check(x):
    assert x.is_cuda and x.dim() == 2, "expects a 2-D CUDA tensor"
    assert x.stride(1) == 1, "rows must be contiguous"


def softmax_fused(x):
    _check(x)
    n_rows, n_cols = x.shape
    assert n_cols <= MAX_FUSED_COLS, "row too long for the fused kernel; use softmax_online"
    block = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    _softmax_fused_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols,
                                     BLOCK_SIZE=block, num_warps=_num_warps(block))
    return out


def softmax_online(x, block_size=1024):
    _check(x)
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    _softmax_online_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols,
                                      BLOCK_SIZE=block_size, num_warps=_num_warps(block_size))
    return out
