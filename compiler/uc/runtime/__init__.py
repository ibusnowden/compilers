"""Weeks 3+: devices.  cpu.py (week 3: compile C to a .so, call it with ctypes) and cuda.py (week 8: NVRTC + the
CUDA driver API through ctypes).  Not PyTorch, not CuPy: from scratch."""

def sync(device: str | None = None) -> None:
  """Block until all queued work on `device` (or the active CUDA device) has finished.
  No-op on CPU; in week 8 call `cuCtxSynchronize` on your CUDA context."""
  return None
