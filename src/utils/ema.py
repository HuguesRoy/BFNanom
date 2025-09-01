from __future__ import annotations

import copy
import torch as t
import torch.nn as nn
from typing import Any, Callable, Dict, Optional, TypeVar, Union

T = TypeVar("T")


def copy_mod(mod: nn.Module) -> nn.Module:
    new_mod = copy.copy(mod)
    new_mod._parameters = copy.copy(mod._parameters)
    new_mod._buffers = copy.copy(mod._buffers)
    new_mod._modules = {name: copy_mod(child) for (name, child) in mod._modules.items()}
    return new_mod


class EMA(object):
    """
    Maintains an exponential moving average of the registered module's
    parameters.
    """

    def __init__(self, mu: float = 0.999):
        self.mu = mu
        self.shadow: Dict[str, t.Tensor] = {}

    def register(self, module: nn.Module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module: nn.Module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (
                    1.0 - self.mu
                ) * param.data + self.mu * self.shadow[name].data

    def ema(self, module: nn.Module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def x(self, module: nn.Module) -> nn.Module:
        module_copy = copy_mod(module)
        self.ema(module_copy)
        return module_copy

    def state_dict(self) -> Dict[str, t.Tensor]:
        return self.shadow

    def load_state_dict(self, state_dict: Dict[str, t.Tensor]):
        self.shadow = state_dict


def exists(x: Optional[Any]) -> bool:
    return x is not None


def default(val: Optional[T], d: Union[T, Callable[[], T]]) -> T:
    if val is not None:
        return val
    return d() if callable(d) else d
