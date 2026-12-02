"""Tiled fp16 matrix multiply in Triton.

Each program computes one BLOCK_M x BLOCK_N tile of C, stepping along K in
BLOCK_K chunks and accumulating in fp32 (tl.dot uses tensor cores).

Program order: with GROUP_M = 1, programs walk C row by row, so consecutive
programs share a row of A but each needs a different column block of B. With
GROUP_M > 1, programs walk GROUP_M rows of tiles column by column, so the A and
B tiles that neighbouring programs need are more likely to still be in L2.

matmul            - one fixed tile config (used for the ablation in the benchmark).
matmul_autotuned  - picks the fastest config per (M, N, K) on the current GPU.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                   stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# Candidate configs. Ones that need more shared memory than the GPU has fail to
# compile and the autotuner skips them.
_CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=2, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=5, num_warps=2),
]

_matmul_kernel_tuned = triton.autotune(configs=_CONFIGS, key=["M", "N", "K"])(_matmul_kernel)


def _launch(kernel, a, b, **meta):
    assert a.is_cuda and b.is_cuda and a.dim() == 2 and b.dim() == 2
    assert a.shape[1] == b.shape[0], "inner dimensions must match"
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    def grid(META):
        return (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)

    kernel[grid](a, b, c, M, N, K,
                 a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                 **meta)
    return c


def matmul(a, b, block_m=64, block_n=64, block_k=32, group_m=8, num_warps=4, num_stages=3):
    return _launch(_matmul_kernel, a, b, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                   GROUP_M=group_m, num_warps=num_warps, num_stages=num_stages)


def matmul_autotuned(a, b):
    return _launch(_matmul_kernel_tuned, a, b)


def best_config(M, N, K):
    """Config the autotuner chose for this shape (after it has run once)."""
    cfg = _matmul_kernel_tuned.cache.get((M, N, K))
    if cfg is None:
        for key, value in _matmul_kernel_tuned.cache.items():
            if tuple(key[:3]) == (M, N, K):
                cfg = value
                break
    return None if cfg is None else str(cfg)
