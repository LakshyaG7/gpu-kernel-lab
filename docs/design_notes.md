# Design notes

Why each kernel is written the way it is, and what the measurements should show.
Hardware numbers below are for the NVIDIA T4 (Turing, sm_75) that Colab provides:
40 SMs, 320 GB/s GDDR6, 4 MB L2, 64 KB shared memory per SM,
~8 TFLOP/s fp32 and ~65 TFLOP/s fp16 on tensor cores.

## 1. Memory-bound or compute-bound? (the roofline)

Arithmetic intensity = FLOPs / bytes moved to and from DRAM. The T4's "ridge point"
is about 8.1 TFLOP/s / 320 GB/s ≈ 25 FLOP/byte for fp32 (≈ 200 for fp16 tensor cores).
Below the ridge point, a kernel is limited by memory bandwidth. Above it, it is limited by compute.

| Op | FLOPs per element | Bytes per element (fp16) | Intensity | Bound by |
|---|---|---|---|---|
| Softmax | ~5 | 4 (read + write) | ~1 | memory |
| LayerNorm | ~8 | 4 | ~2 | memory |
| Matmul n×n×n | 2n³ total | 6n² total | n/3 (1365 at n=4096) | compute |

So softmax and LayerNorm are judged in **GB/s compared with peak bandwidth**, and
matmul is judged in **TFLOP/s compared with cuBLAS**. The benchmark also measures a
plain device-to-device copy, which gives the bandwidth a memory-bound kernel can
realistically reach on this GPU (usually 80–90% of the spec sheet).

## 2. Softmax: fusion

`softmax_unfused` is `max → subtract → exp → sum → divide`, which is five kernels.
Each one reads its input from DRAM and writes its output back:

| step | reads | writes |
|---|---|---|
| max | x | (row max, small) |
| x - max | x | z |
| exp | z | num |
| sum | num | (row sum, small) |
| num / sum | num | y |

That is about 8 full passes over the data, while the minimum is 2 (read x once, write y
once). Because the op is memory-bound, runtime scales with traffic, so the unfused
version should be roughly 3–4× slower. The profiler confirms this by showing 5 kernel
launches per call versus 1.

`softmax_fused` gives each row to one Triton program. The row is loaded into
registers once, and max, exp, sum and divide all happen on-chip.
Details:
- Subtracting the row max before `exp` keeps it from overflowing (tested with values around 1000).
- Padding lanes load `-inf`, so they do not change the max and `exp` turns them into 0.
- Math is done in fp32 even for fp16 inputs.
- `num_warps` grows with row length so each thread holds a reasonable number of values.

**Limit:** the whole row has to fit in registers. Past about 16K columns, registers spill to
local memory and performance drops.

`softmax_online` fixes that. It walks the row in tiles, keeping a running max `m`
and a running sum `s`. When a larger value appears, the old sum is rescaled:
`s = s * exp(m_old - m_new) + exp(x - m_new)`. This takes one pass for the statistics
and one to write the output, so 3 passes in total instead of 2. It is a bit slower than the fused
kernel, but it works for any row length. The same rescaling trick lets FlashAttention
compute attention without building the full N×N score matrix in memory.

## 3. LayerNorm: fusion and fp32 statistics

Unfused: mean, subtract, square, mean, sqrt, divide, scale, shift are each separate
kernels. Fused: one program per row loads the row once, computes the mean and the
variance in fp32 registers (two reductions over data that is already on-chip), and writes once.
Padding lanes are set to zero before the variance sum so they do not change it.

## 4. Triton matmul: tiles, tensor cores, and program order

- Each program computes a `BLOCK_M × BLOCK_N` tile of C, looping over K in
  `BLOCK_K` steps. `tl.dot` maps onto tensor-core MMA instructions and accumulates in fp32.
- **Reuse:** a 128×128 tile reads (128 + 128) × K values and does 2 × 128 × 128 × K FLOPs,
  so intensity grows with tile size. Bigger tiles need more registers and shared memory,
  which means fewer programs fit on each SM (lower occupancy).
- **Program order (`GROUP_M`):** with row-major order (`GROUP_M=1`), programs launched
  close together cover one row of C tiles. They share one A row-panel but need *every*
  B column-panel, which does not fit in L2. Grouped order covers a `GROUP_M`-tall block
  of tiles column by column, so neighbouring programs share both A and B panels and
  more loads hit in L2.
- **Autotuning:** tile shapes, `num_warps` and `num_stages` (software pipelining depth,
  which overlaps the loads for step k+1 with the math for step k) are tried per shape,
  and the fastest config is cached. Configs that need more shared memory than the
  T4 has fail to compile and are skipped.

## 5. CUDA C++ matmul ladder (fp32)

1. **naive_uncoalesced.** `threadIdx.x` indexes *rows*. In a warp, the 32 threads read
   `A[row*K + k]` for 32 different rows (addresses K floats apart) and write C at addresses
   N floats apart, so every access becomes its own memory transaction.
2. **naive_coalesced.** `threadIdx.x` indexes *columns*. A warp reads 32 consecutive
   floats of B (one 128-byte transaction), and A is the same address for all 32 threads (a broadcast).
   The FLOPs are identical, but memory transactions drop by up to 32×.
3. **smem_tiled.** A 32×32 block cooperatively loads a 32×32 tile of A and of B into
   shared memory, then each thread does 32 FMAs from shared memory. Each global load is
   reused 32 times. `__syncthreads()` makes sure the tiles are fully loaded before use,
   and that no thread overwrites them while others are still reading.
4. **blocktiled_1d.** A 64×64 output tile per block with 512 threads. Each thread
   computes 8 outputs in one column. The B value is loaded from shared memory once into a
   register and reused for 8 FMAs, so there are fewer shared-memory loads per FMA and
   more independent FMAs per thread (instruction-level parallelism).

**Next steps up the ladder:** 2-D register tiling (each thread computes an 8×8
sub-tile), vectorized `float4` loads, transposing A in shared memory to avoid bank
conflicts, double buffering, and finally tensor cores via WMMA/MMA. Together these
take hand-written kernels most of the way to cuBLAS.

## 6. How to read the profile

`bench/profile_kernels.py` reports, for each variant, how many kernels one call
launches and the total GPU time. The Chrome traces show the launches on a timeline.
With Nsight Compute (`ncu`), check the **Speed Of Light** section first:
- A memory-bound kernel that is well optimized shows DRAM throughput close to peak and low compute.
- If both memory and compute are low, the kernel is latency-bound: there are too few warps
  in flight, or it is stalled on synchronization.
- For matmul, look at tensor-core utilization and shared-memory bank conflicts.

## 7. Questions to be ready for

- *Why is the fused softmax faster?* Fewer bytes moved. Softmax is memory-bound, so runtime ≈ bytes / bandwidth.
- *Why subtract the max?* `exp(x)` overflows fp32 for x > ~88 and fp16 for x > ~11. Softmax is shift-invariant, so subtracting the max gives the same answer.
- *What is coalescing?* When the 32 threads of a warp access consecutive addresses, the hardware serves them in as few 32/128-byte transactions as possible.
- *Why do tiles in shared memory help?* Shared memory is on-chip and roughly 100× lower latency than DRAM. Each value loaded once is reused by a whole tile of threads.
- *What limits tile size?* Registers and shared memory per SM. Bigger tiles mean fewer resident blocks (lower occupancy), which leaves less latency to hide.
- *Why does the online softmax match the exact result?* The rescaling keeps `s = Σ exp(x_i − m)` exact for the current max `m`. It only changes the order of operations.
- *Why fp32 accumulation for fp16 matmul?* Summing thousands of products in fp16 loses precision (it has 11 bits of mantissa). Tensor cores accumulate in fp32 at no extra cost.
