# Results on Tesla T4

torch 2.14.1+cu130 | triton 3.8.0 | CUDA 13.0

Measured copy bandwidth: 241 GB/s (spec peak 320 GB/s)

## softmax

GB/s (float16, higher is better)

| size | torch_unfused | torch_softmax | triton_fused | triton_online |
|---|---|---|---|---|
| 256 | 30.1 | 146.3 | 90.9 | 47.5 |
| 512 | 46.5 | 192.2 | 219.0 | 214.0 |
| 1024 | 50.3 | 205.8 | 220.4 | 230.8 |
| 2048 | 52.7 | 197.4 | 229.8 | 224.4 |
| 4096 | 53.9 | 165.9 | 230.1 | 177.2 |
| 8192 | 52.6 | 190.5 | 232.6 | 163.4 |
| 16384 | 53.6 | 238.4 | 231.2 | 162.4 |
| 32768 | 54.1 | 168.3 | - | 163.0 |

## layernorm

GB/s (float16, higher is better)

| size | torch_unfused | torch_layer_norm | triton_fused |
|---|---|---|---|
| 512 | 13.1 | 189.2 | 215.6 |
| 1024 | 13.5 | 220.6 | 220.9 |
| 2048 | 13.8 | 227.3 | 227.6 |
| 4096 | 14.0 | 175.4 | 229.2 |
| 8192 | 14.1 | 163.5 | 236.0 |
| 16384 | 14.2 | 161.7 | 238.4 |

## matmul_fp16

TFLOP/s (float16, higher is better)

| size | cublas | triton_row_order | triton_grouped | triton_autotuned |
|---|---|---|---|---|
| 512 | 14.6 | 1.8 | 1.7 | 1.7 |
| 1024 | 37.3 | 1.2 | 1.2 | 1.2 |
| 2048 | 33.6 | 1.1 | 1.0 | 1.0 |
| 4096 | 23.7 | 1.1 | 1.0 | 1.0 |

## matmul_fp32_cuda

TFLOP/s (float32, higher is better)

| size | naive_uncoalesced | naive_coalesced | smem_tiled | blocktiled_1d | cublas |
|---|---|---|---|---|---|
| 256 | 0.1 | 0.6 | 0.7 | 0.8 | 1.3 |
| 512 | 0.1 | 0.7 | 0.9 | 1.8 | 4.5 |
| 1024 | 0.1 | 0.5 | 0.8 | 1.9 | 4.8 |
| 2048 | 0.1 | 0.5 | 0.8 | 1.7 | 3.3 |
