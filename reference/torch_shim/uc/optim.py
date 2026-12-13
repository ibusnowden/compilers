import torch

class Optimizer:
  def __init__(self, params, lr):
    self.params = [p for p in params if p.requires_grad]
    self._lr = lr
    self.o = None
  @property
  def lr(self): return self._lr
  @lr.setter
  def lr(self, v):
    self._lr = v
    if self.o is not None:
      for g in self.o.param_groups: g["lr"] = v
  def zero_grad(self):
    for p in self.params: p.t.grad = None
  def step(self):
    if self.o is not None: self.o.step()

class SGD(Optimizer):
  def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
    super().__init__(params, lr)
    if self.params:
      self.o = torch.optim.SGD([p.t for p in self.params], lr=lr, momentum=momentum, weight_decay=weight_decay)

class AdamW(Optimizer):
  def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
    super().__init__(params, lr)
    if self.params:
      self.o = torch.optim.AdamW([p.t for p in self.params], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
