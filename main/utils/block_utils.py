from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, Tuple

import torch
from torch.nn import Module


@dataclass(frozen=True)
class BlockSpec:
    """Metadata describing how to partition a parameter tensor into blocks."""

    axis: int
    num_blocks: int
    block_size: int
    param_shape: Tuple[int, ...]

    def to_dict(self) -> Dict[str, int]:
        return {
            "axis": self.axis,
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "param_shape": tuple(self.param_shape),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, int]) -> "BlockSpec":
        return cls(
            axis=int(payload["axis"]),
            num_blocks=int(payload["num_blocks"]),
            block_size=int(payload["block_size"]),
            param_shape=tuple(payload["param_shape"]),
        )


def infer_block_spec(param: torch.Tensor) -> BlockSpec:
    """Infer the structured pruning specification for a tensor."""
    if param.ndim == 4:  # Conv2d weight: (out_channel, in_channel, kh, kw)
        axis = 0
        num_blocks = int(param.shape[0])
        block_size = int(param[0].numel())
    elif param.ndim == 2:  # Linear weight: (out_features, in_features)
        axis = 1
        num_blocks = int(param.shape[1])
        block_size = int(param[:, 0].numel())
    else:
        raise ValueError("Only 2D (Linear) and 4D (Conv2d) weights are supported")
    return BlockSpec(axis=axis, num_blocks=num_blocks, block_size=block_size, param_shape=tuple(param.shape))


def is_prunable_parameter(name: str, param: torch.Tensor) -> bool:
    """Return True if the parameter should be considered for structured masking."""
    if not param.requires_grad:
        return False
    return param.ndim in (2, 4) and not name.endswith("bias")


def blockwise_l1_norm(param: torch.Tensor, spec: BlockSpec) -> torch.Tensor:
    view = param.abs()
    if spec.axis == 0:
        return view.view(spec.num_blocks, -1).sum(dim=1)
    return view.view(-1, spec.num_blocks).sum(dim=0)


def blockwise_l2_norm(param: torch.Tensor, spec: BlockSpec) -> torch.Tensor:
    view = param.pow(2)
    if spec.axis == 0:
        return view.view(spec.num_blocks, -1).sum(dim=1).sqrt()
    return view.view(-1, spec.num_blocks).sum(dim=0).sqrt()


def indicator_to_mask(indicator: torch.Tensor, spec: BlockSpec) -> torch.Tensor:
    if indicator.numel() != spec.num_blocks:
        raise ValueError("Indicator length does not match block specification")
    if spec.axis == 0:
        mask = indicator.view(spec.num_blocks, *([1] * (len(spec.param_shape) - 1)))
        return mask.expand(spec.param_shape).clone()
    # axis == 1 (Linear columns)
    outer = indicator.view(1, spec.num_blocks, *([1] * (len(spec.param_shape) - 2)))
    expanded = outer.expand(spec.param_shape[0], spec.num_blocks, *spec.param_shape[2:])
    return expanded.clone()


def mask_to_indicator(mask: torch.Tensor, spec: BlockSpec) -> torch.Tensor:
    if spec.axis == 0:
        reduced = mask.view(spec.num_blocks, -1).sum(dim=1)
    else:
        reduced = mask.view(-1, spec.num_blocks).sum(dim=0)
    return (reduced > 0).to(mask.dtype)


def apply_mask_(param: torch.Tensor, mask: torch.Tensor) -> None:
    param.mul_(mask)


def masked_fedavg_average(updates: Iterable[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    stacked = torch.stack([u * mask for u in updates], dim=0)
    return stacked.mean(dim=0)


def iter_named_block_specs(model: Module) -> Iterator[Tuple[str, BlockSpec]]:
    for name, param in model.named_parameters():
        if is_prunable_parameter(name, param):
            yield name, infer_block_spec(param)
