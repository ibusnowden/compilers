"""uc, implemented with PyTorch.  For checking TESTS and MODEL CODE, never a substitute for your compiler."""
import torch
from uc.dtype import dtypes                 # noqa: F401
from uc.tensor import Tensor                # noqa: F401
from uc import nn, optim, stats             # noqa: F401
SHIM = True

def sync(device: str | None = None) -> None:
  if torch.cuda.is_available() and (device is None or str(device).upper().startswith("CUDA")):
    torch.cuda.synchronize()
