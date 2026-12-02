# Kernel profile on Tesla T4 (input 4096 x 4096 fp16, 20 calls each)

| variant | kernels per call | GPU time per call (us) |
|---|---|---|
| softmax / torch_unfused | 5 | 1728.1 |
| softmax / torch_softmax | 1 | 938.5 |
| softmax / triton_fused | 1 | 279.1 |
| softmax / triton_online | 1 | 376.6 |
| layernorm / torch_unfused | 14 | 5247.1 |
| layernorm / torch_layer_norm | 1 | 384.1 |
| layernorm / triton_fused | 1 | 281.1 |

## Kernels launched

### softmax / torch_unfused

- `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::MaxOps<` x1
- `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native:` x1
- `void at::native::vectorized_elementwise_kernel<4, at::native::exp_kernel_cuda(at::TensorIt` x1
- `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::func_wr` x1
- `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native:` x1

### softmax / torch_softmax

- `void at::native::(anonymous namespace)::cunn_SoftMaxForwardReg<c10::Half, float, c10::Half` x1

### softmax / triton_fused

- `_softmax_fused_kernel` x1

### softmax / triton_online

- `_softmax_online_kernel` x1

### layernorm / torch_unfused

- `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso` x3
- `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` x3
- `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<flo` x2
- `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_t` x1
- `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>` x1
- `void at::native::vectorized_elementwise_kernel<4, at::native::sqrt_kernel_cuda(at::TensorI` x1
- `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` x1
- `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` x1
- `void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kernel_cuda(at:` x1

### layernorm / torch_layer_norm

- `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::Half, float, fal` x1

### layernorm / triton_fused

- `_layernorm_fwd_kernel` x1
