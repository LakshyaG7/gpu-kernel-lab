# gpu-kernel-lab

GPU kernels for three operations that dominate transformer workloads (softmax, LayerNorm and matrix multiply), written in **Triton** and **CUDA C++**. Each one is tested against PyTorch, benchmarked against PyTorch and cuBLAS, and profiled to explain where the time goes.

The goal is the workflow used to speed up slow ML kernels:

1. **Find the bottleneck.** Is the kernel memory-bound or compute-bound? How many kernel launches and passes over memory does it make?
2. **Optimize.** Fusion, tiling into shared memory and registers, coalesced access, L2-aware program ordering, autotuning.
3. **Validate.** Correctness tests against a reference, then benchmarks with a stated metric (GB/s for memory-bound ops, TFLOP/s for matmul).

## What's inside

| Op | Variants | Idea |
|---|---|---|
| Softmax | PyTorch unfused (5 ops) → Triton fused → Triton online | Fusion: read the row once, keep it in registers. The online version uses a running max/sum to handle rows of any length. |
| LayerNorm (forward) | PyTorch unfused → `F.layer_norm` → Triton fused | One pass computes mean and variance in fp32, then applies the affine transform. |
| Matmul fp16 (Triton) | row-major program order → grouped order → autotuned, vs cuBLAS | Tensor-core tiles, fp32 accumulation, grouped ordering for L2 reuse, per-shape autotuning. |
| Matmul fp32 (CUDA C++) | uncoalesced → coalesced → shared-memory tiled → 1-D block-tiled, vs cuBLAS | The classic optimization ladder: coalescing, shared-memory reuse, register tiling. |

```
kernel_lab/
  softmax.py        Triton fused and online softmax + unfused baseline
  layernorm.py      Triton fused LayerNorm + unfused baseline
  matmul.py         Triton tiled matmul (fixed config and autotuned)
  csrc/matmul.cu    CUDA C++ matmul ladder
  cuda_matmul.py    builds csrc/matmul.cu as a PyTorch extension
tests/              pytest correctness tests (odd shapes, strided rows, large values)
bench/benchmark.py  benchmarks, writes results/<gpu>/summary.md, CSV/JSON and plots
bench/profile_kernels.py  PyTorch profiler: kernels per call and GPU time per call
docs/design_notes.md      why each optimization helps
notebooks/run_on_colab.ipynb  runs everything on a free Colab T4
```

## Results

<!-- RESULTS -->
Measured on a **Tesla T4** (Google Colab, torch 2.14, Triton 3.8, CUDA 13.0). Full tables: [`results/tesla-t4/summary.md`](results/tesla-t4/summary.md); profile: [`profile.md`](results/tesla-t4/profile.md); Nsight Compute: [`ncu_softmax_fused.txt`](results/tesla-t4/ncu_softmax_fused.txt).

**Memory-bound ops** (4096 rows, fp16; a device-to-device copy reaches 241 GB/s on this GPU, spec peak 320 GB/s):

| Op (4096 x N) | PyTorch unfused | PyTorch built-in | Triton fused | Speedup vs built-in |
|---|---|---|---|---|
| Softmax, N = 4096 | 1.245 ms | 0.405 ms | **0.292 ms** (230 GB/s) | 1.39x |
| Softmax, N = 8192 | 2.549 ms | 0.704 ms | **0.577 ms** (233 GB/s) | 1.22x |
| LayerNorm, N = 4096 | 4.794 ms | 0.383 ms | **0.293 ms** (229 GB/s) | 1.31x |
| LayerNorm, N = 16384 | 18.920 ms | 1.660 ms | **1.126 ms** (238 GB/s) | 1.47x |

- The fused softmax launches **1 kernel instead of 5** and LayerNorm **1 instead of 14** (PyTorch profiler), giving 4.3x and 16x speedups over the unfused PyTorch code.
- Nsight Compute shows the fused softmax kernel at **86% of peak DRAM throughput** with no register spilling, so it is limited by memory bandwidth, as expected for this op.
- The fused kernels run at 89-99% of the measured copy bandwidth from N = 512 upwards. `torch.softmax` is faster for very short rows (N = 256) and on par at N = 16384.
- The online softmax handles any row length (tested up to 131,072 columns) at 160-230 GB/s for N >= 512; it reads the input twice, so it is slower than the fused kernel where both apply.

**CUDA C++ matmul ladder** (fp32, square matrices, time per call):

| N | uncoalesced | coalesced | shared-memory tiled | 1-D block-tiled | cuBLAS |
|---|---|---|---|---|---|
| 1024 | 35.39 ms | 3.95 ms | 2.57 ms | **1.15 ms** | 0.45 ms |
| 2048 | 279.85 ms | 33.78 ms | 21.83 ms | **10.10 ms** | 5.23 ms |

Coalescing alone gives ~9x; shared-memory tiling and register blocking bring the total to **31x** at N = 1024, reaching 39-52% of cuBLAS.

![softmax](results/tesla-t4/softmax.png)
![layernorm](results/tesla-t4/layernorm.png)
![cuda matmul](results/tesla-t4/matmul_fp32_cuda.png)

**Known issue: Triton fp16 matmul on the T4.** The Triton matmul passes its correctness tests but reaches only ~1 TFLOP/s against 24-37 TFLOP/s for cuBLAS, and every tile config performs about the same. Triton officially targets GPUs with compute capability 8.0+ (the T4 is 7.5), so `tl.dot` is most likely not lowering to tensor-core MMA instructions here. Next steps: check the generated PTX for `mma.sync`, and rerun on an Ampere or newer GPU.
<!-- /RESULTS -->

## Running it

You need an NVIDIA GPU, PyTorch 2.x, and Triton (bundled with PyTorch on Linux). The CUDA C++ kernels also need `nvcc` and `ninja`.

```bash
pip install -e .
python -m pytest            # correctness
python bench/benchmark.py   # add --quick for a short run
python bench/profile_kernels.py
```

No local GPU? Open `notebooks/run_on_colab.ipynb` in Google Colab, choose a T4 GPU runtime, and run all cells.

## Notes

- Timings use `triton.testing.do_bench`: median of repeated runs, CUDA-event timed, with the L2 cache flushed between runs.
- GB/s counts the minimum bytes an op must move (read the input once, write the output once), so it is comparable to the GPU's peak memory bandwidth.
- fp32 comparisons disable TF32 so cuBLAS is measured in true fp32.
