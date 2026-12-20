# Upstream 2048 AdaLN defaults

The additional control used the baseline checkout, the same two devices and `control.py default`. An empty cache configuration selected a 256 MiB exact cache and host staging. The first request failed during warmup before completing the first denoising step. There are zero measured requests and no output image for this configuration. All timings in the A/B comparison use resident weights.

This is a test-environment observation. The stack shows a CPU copy during memory pinning. It does not establish the cause or show that other environments would fail. This stack excerpt omits worker paths and unrelated stack frames.

```text
LOADED 0 Ascend910_9362 MiniMaxH3ImagePipeline MiniMaxH3DiTModel False 268435456 True False 20.959476470947266
START 1797772627.0391328 C-2048-warmup 2048
  0%|          | 0/6 [00:00<?, ?it/s]!!!!!!! Segfault encountered !!!!!!!
  File "<unknown>", line 0, in at::native::SVE256::direct_copy_kernel(at::TensorIteratorBase&)
  File "<unknown>", line 0, in at::native::copy_impl(at::Tensor&, at::Tensor const&, bool) [clone .isra.0]
  File "<unknown>", line 0, in at::native::copy_(at::Tensor&, at::Tensor const&, bool)
  File "<unknown>", line 0, in at::_ops::_pin_memory::call(at::Tensor const&, std::optional<c10::Device>)
  File "<unknown>", line 0, in at::native::pin_memory(at::Tensor const&, std::optional<c10::Device>)
  File "<unknown>", line 0, in torch::autograd::THPVariable_pin_memory(_object*, _object*, _object*)
```
