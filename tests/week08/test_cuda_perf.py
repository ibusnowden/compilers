"""Week 8: competitive CUDA.  Targets are fractions of PyTorch on the same GPU (v1 hand-written goals;
H100 stretch numbers in comments).  pytest tests/week08 -m perf -s"""
from uc import Tensor
from helpers import bench, perf, needs_cuda, skip_if_shim, cuda_sync

pytestmark = [perf, needs_cuda, skip_if_shim]

def run(name, ours, theirs, need, flops=None, nbytes=None):
  to, tt = bench(ours, sync=cuda_sync), bench(theirs, sync=cuda_sync)
  extra = (f", {flops/to/1e12:.1f} TFLOP/s" if flops else "") + (f", {nbytes/to/1e9:.0f} GB/s" if nbytes else "")
  print(f"\n{name}: uc {to*1e6:.0f} us vs torch {tt*1e6:.0f} us = {tt/to:.0%} (need {need:.0%}){extra}")
  assert tt / to >= need

def test_add_bandwidth():
  import torch
  n = 1 << 26     # 64M f32 = 256 MB/tensor (fits comfortably on 8 GB+ GPUs)
  a, b = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
  A, B = Tensor(a.cpu().numpy(), device="CUDA").realize(), Tensor(b.cpu().numpy(), device="CUDA").realize()
  run("add 64M f32", lambda: (A + B).realize(), lambda: a + b, need=0.6, nbytes=3 * 4 * n)   # stretch: 80%

def test_sum_bandwidth():
  import torch
  n = 1 << 26
  a = torch.randn(n, device="cuda"); A = Tensor(a.cpu().numpy(), device="CUDA").realize()
  run("sum 64M f32", lambda: A.sum().realize(), lambda: a.sum(), need=0.5, nbytes=4 * n)     # stretch: 70%

def test_softmax():
  import torch
  a = torch.randn(4096, 4096, device="cuda"); A = Tensor(a.cpu().numpy(), device="CUDA").realize()
  run("softmax 4096x4096", lambda: A.softmax().realize(), lambda: a.softmax(-1), need=0.4, nbytes=2 * 4 * a.numel())  # stretch: 60%

def test_sgemm():
  import torch
  torch.backends.cuda.matmul.allow_tf32 = False      # compare FP32 SIMT against FP32 SIMT
  n = 2048
  a, b = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
  A, B = Tensor(a.cpu().numpy(), device="CUDA").realize(), Tensor(b.cpu().numpy(), device="CUDA").realize()
  run("sgemm 2048 (no tensor cores)", lambda: (A @ B).realize(), lambda: a @ b, need=0.25, flops=2 * n ** 3)  # stretch: 50%
