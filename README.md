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
Results will appear here after running on a GPU (see `results/<gpu>/summary.md`).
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
