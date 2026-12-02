// FP32 matrix multiply in CUDA C++, written as a ladder of optimizations.
// C[M,N] = A[M,K] * B[K,N], all row-major.
//
//   1. naive_uncoalesced : one thread per output; threadIdx.x walks rows, so a warp
//                          reads 32 different rows of A and writes 32 different
//                          rows of C (strided, uncoalesced accesses).
//   2. naive_coalesced   : same work, but threadIdx.x walks columns, so a warp reads
//                          32 consecutive floats of B and writes 32 consecutive
//                          floats of C (one coalesced transaction).
//   3. smem_tiled        : 32x32 tiles of A and B are staged in shared memory, so each
//                          value loaded from global memory is reused 32 times.
//   4. blocktiled_1d     : 64x64 output tile per block, each thread computes 8 outputs
//                          in a column, keeping partial sums in registers. Fewer
//                          shared-memory loads per FMA than (3).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int TILE = 32;

__global__ void naive_uncoalesced_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                         float* __restrict__ C, int M, int N, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

__global__ void naive_coalesced_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                       float* __restrict__ C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

__global__ void smem_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Each thread loads one element of each tile; out-of-range elements are 0.
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

// BM x BN output tile per block, BK-wide slices of K, TM outputs per thread.
// Requires BM*BK == BN*BK == number of threads == BM*BN/TM (here 512).
template <int BM, int BN, int BK, int TM>
__global__ void blocktiled_1d_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int tid = threadIdx.x;
    const int t_col = tid % BN;        // output column inside the tile
    const int t_row = tid / BN;        // which group of TM rows
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int a_r = tid / BK, a_c = tid % BK;
    const int b_r = tid / BN, b_c = tid % BN;

    float acc[TM] = {0.f};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int ar = block_row + a_r, ac = k0 + a_c;
        As[a_r * BK + a_c] = (ar < M && ac < K) ? A[ar * K + ac] : 0.f;
        const int br = k0 + b_r, bc = block_col + b_c;
        Bs[b_r * BN + b_c] = (br < K && bc < N) ? B[br * N + bc] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float b = Bs[k * BN + t_col];  // reused for TM FMAs from a register
            #pragma unroll
            for (int i = 0; i < TM; ++i) acc[i] += As[(t_row * TM + i) * BK + k] * b;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = block_row + t_row * TM + i;
        const int c = block_col + t_col;
        if (r < M && c < N) C[r * N + c] = acc[i];
    }
}

void check_inputs(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "shape mismatch");
}

int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

torch::Tensor matmul_naive_uncoalesced(torch::Tensor a, torch::Tensor b) {
    check_inputs(a, b);
    a = a.contiguous(); b = b.contiguous();
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    auto c = torch::empty({M, N}, a.options());
    dim3 block(TILE, TILE);
    dim3 grid(cdiv(M, TILE), cdiv(N, TILE));
    naive_uncoalesced_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor matmul_naive_coalesced(torch::Tensor a, torch::Tensor b) {
    check_inputs(a, b);
    a = a.contiguous(); b = b.contiguous();
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    auto c = torch::empty({M, N}, a.options());
    dim3 block(TILE, TILE);
    dim3 grid(cdiv(N, TILE), cdiv(M, TILE));
    naive_coalesced_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor matmul_smem_tiled(torch::Tensor a, torch::Tensor b) {
    check_inputs(a, b);
    a = a.contiguous(); b = b.contiguous();
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    auto c = torch::empty({M, N}, a.options());
    dim3 block(TILE, TILE);
    dim3 grid(cdiv(N, TILE), cdiv(M, TILE));
    smem_tiled_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor matmul_blocktiled_1d(torch::Tensor a, torch::Tensor b) {
    check_inputs(a, b);
    a = a.contiguous(); b = b.contiguous();
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    auto c = torch::empty({M, N}, a.options());
    constexpr int BM = 64, BN = 64, BK = 8, TM = 8;
    dim3 block(BM * BN / TM);
    dim3 grid(cdiv(N, BN), cdiv(M, BM));
    blocktiled_1d_kernel<BM, BN, BK, TM><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}
