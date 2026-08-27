import os
import sys
import copy
import logging
from collections import OrderedDict
from time import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.optim.lr_scheduler import ExponentialLR

path = os.getcwd()
sys.path.append(os.path.abspath(os.path.join(path, os.pardir)))

from model import quantization  # noqa: F401
from utils.block_utils import BlockSpec, apply_mask_, mask_to_indicator
from utils.utils import topk_sparsify


LOGGER = logging.getLogger(__name__)


class Client():
    def __init__(self, args, model, loss, client_id, tr_loader, te_loader, device, scheduler=None):
        self.args = args
        self.model = model
        self.loss = loss
        self.scheduler = scheduler
        self.client_id = client_id
        self.tr_loader = tr_loader
        self.te_loader = te_loader
        self.device = device
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.args.learning_rate,
            momentum=self.args.momentum,
            weight_decay=self.args.weight_decay,
        )
        if self.scheduler is not None and callable(self.scheduler):
            self.scheduler = self.scheduler(self.optimizer)
        if self.scheduler is None:
            decay = getattr(self.args, "lr_decay", None)
            if decay is not None:
                try:
                    decay_value = float(decay)
                except (TypeError, ValueError):
                    decay_value = None
                if decay_value is not None and 0.0 < decay_value < 1.0:
                    self.scheduler = ExponentialLR(self.optimizer, gamma=decay_value)
        self.model_difference = OrderedDict()
        self.error_feedback_memory = OrderedDict()

        self.training_stage = "fedavg"
        self.block_specs: Dict[str, BlockSpec] = {}
        self.block_masks: Dict[str, torch.Tensor] = {}
        self.comm_cost: Dict[str, torch.Tensor] = {}
        self.admm_Z: Dict[str, torch.Tensor] = {}
        self.admm_U: Dict[str, torch.Tensor] = {}
        self.layer_alpha_targets: Dict[str, float] = {}
        self.layer_rhos: Dict[str, float] = {}
        self._debug_last_comm_indicators: Dict[str, torch.Tensor] = {}
        self._debug_last_comm_penalties: Dict[str, float] = {}

    # --- Synchronisation ---------------------------------------------------------
    def sync_structured_state(
        self,
        stage,
        masks,
        Z_dict,
        U_dict,
        block_specs,
        comm_cost,
        layer_alphas,
        layer_rhos: Optional[Dict[str, float]] = None,
    ):
        self.training_stage = stage
        self.block_specs = {name: BlockSpec.from_dict(spec) for name, spec in block_specs.items()}
        self.block_masks = {name: tensor.to(self.device) for name, tensor in masks.items()}
        self.comm_cost = {name: tensor.to(self.device) for name, tensor in comm_cost.items()}
        self.admm_Z = {name: tensor.to(self.device) for name, tensor in Z_dict.items()}
        self.admm_U = {name: tensor.to(self.device) for name, tensor in U_dict.items()}
        self.layer_alpha_targets = dict(layer_alphas or {})
        overrides = layer_rhos or {}
        default_rho = float(getattr(self.args, "admm_rho", 0.0))
        resolved: Dict[str, float] = {}
        for name in self.block_specs:
            value = overrides.get(name, default_rho)
            try:
                resolved[name] = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"Invalid rho value for layer '{name}': {value}") from exc
        for name, value in overrides.items():
            if name not in resolved:
                try:
                    resolved[name] = float(value)
                except (TypeError, ValueError) as exc:
                    raise TypeError(f"Invalid rho value for layer '{name}': {value}") from exc
        self.layer_rhos = resolved
        self._verify_mask_budget()

    def _apply_current_mask(self):
        if self.training_stage == "warmup":
            return
        for name, param in self.model.named_parameters():
            mask = self.block_masks.get(name, None)
            if mask is not None:
                apply_mask_(param.data, mask.to(param.device))

    def _verify_mask_budget(self) -> None:
        if self.training_stage == "warmup":
            return
        if not self.block_specs or not self.layer_alpha_targets:
            return
        for name, spec in self.block_specs.items():
            alpha = self.layer_alpha_targets.get(name, None)
            if alpha is None or spec.num_blocks == 0:
                continue
            mask = self.block_masks.get(name)
            if mask is None:
                continue
            indicator = mask_to_indicator(mask.to(self.device), spec)
            ce = self.comm_cost.get(name)
            if ce is None:
                continue
            total_cost = float(torch.sum(ce).item())
            if total_cost <= 0.0:
                continue
            kept_cost = float(torch.dot(indicator, ce.to(self.device)).item())
            pruned_cost = total_cost - kept_cost
            budget = float(alpha) * total_cost
            tol = max(1e-6, 1e-4 * total_cost)
            assert (
                pruned_cost <= budget + tol
            ), (
                f"Mask budget mismatch for {name}: pruned cost {pruned_cost:.6f}"
                f" exceeds allowed {budget:.6f}"
            )

    # --- Local routines ----------------------------------------------------------
    def _resolve_comm_indicator(
        self,
        name: str,
        spec: BlockSpec,
        *,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Return the structured communication indicator for a layer.

        Preference order:
        1. Current binary mask provided by the server.
        2. Indicator inferred from the projected variable ``self.admm_Z``.
        3. Dense fallback if neither are available (e.g. warmup stage).

        The returned tensor is detached from autograd so that it only controls
        the communication regulariser and does not interfere with gradient
        computation through the model parameters.
        """

        if dtype is None:
            dtype = torch.float32
        if device is None:
            device = self.device

        indicator_from_mask: Optional[torch.Tensor] = None
        mask = self.block_masks.get(name)
        if mask is not None:
            indicator_from_mask = mask_to_indicator(mask.to(device), spec).to(dtype)

        indicator_from_proj: Optional[torch.Tensor] = None
        Z_tensor = self.admm_Z.get(name)
        if Z_tensor is not None:
            projected_mask = (Z_tensor.to(device).abs() > 1e-12).to(dtype)
            indicator_from_proj = mask_to_indicator(projected_mask, spec).to(dtype)

        if indicator_from_mask is not None and indicator_from_proj is not None:
            if not torch.allclose(indicator_from_mask, indicator_from_proj, atol=1e-6):
                '''LOGGER.warning(
                    "Mask and projection indicator mismatch for layer '%s'; using mask to"
                    " determine communication cost.",
                    name,
                )'''
            indicator = indicator_from_mask
        elif indicator_from_mask is not None:
            indicator = indicator_from_mask
        elif indicator_from_proj is not None:
            indicator = indicator_from_proj
        else:
            indicator = torch.ones(spec.num_blocks, dtype=dtype, device=device)

        return indicator.detach()

    def _simulate_uplink_bits(self) -> float:
        """Estimate uplink cost at the baseline bit-width ``m_bit_up``."""

        bitwidth = float(getattr(self.args, "m_bit_up", 32))
        if self._use_complement_sparsification():
            sim_bits = 0.0
            for name, tensor in self.model.state_dict().items():
                mask = self.block_masks.get(name)
                if mask is not None and self._is_cs_prunable_tensor(tensor):
                    count = int(torch.count_nonzero(1.0 - mask).item())
                else:
                    count = tensor.numel()
                sim_bits += float(count) * bitwidth
            return sim_bits

        sim_bits = 0.0
        for name, spec in self.block_specs.items():
            mask = self.block_masks.get(name)
            indicator = None
            if mask is not None:
                indicator = mask_to_indicator(mask.to(self.device), spec)

            if indicator is None:
                kept_blocks = spec.num_blocks
            else:
                kept_blocks = int(torch.count_nonzero(indicator).item())
            sim_bits += kept_blocks * spec.block_size * bitwidth
        return sim_bits

    def _use_error_feedback(self) -> bool:
        strategy = str(getattr(self.args, "bitwidth_strategy", "")).lower().strip()
        return strategy in {"efsgd", "error_feedback_sgd", "error-feedback-sgd"}

    def _use_complement_sparsification(self) -> bool:
        strategy = str(getattr(self.args, "bitwidth_strategy", "")).lower().strip()
        return strategy in {
            "cs",
            "complement_sparsification",
            "complement-sparsification",
        }

    @staticmethod
    def _is_cs_prunable_tensor(tensor: torch.Tensor) -> bool:
        return torch.is_floating_point(tensor) and tensor.dim() >= 2

    def _communication_mask_for_difference(self, name: str, diff: torch.Tensor) -> Optional[torch.Tensor]:
        mask = self.block_masks.get(name, None)
        if mask is None:
            return None
        if self._use_complement_sparsification():
            if self._is_cs_prunable_tensor(diff):
                return 1.0 - mask.to(diff.device)
            return None
        return mask.to(diff.device)

    def _compress_model_difference(self, name, diff, bitwidth=None):
        """Compress one model delta, optionally with EF-SGD residual memory.

        EF-SGD keeps a per-client, per-parameter residual ``e_t``.  Before
        communication it compresses ``diff + e_t`` and stores the new residual
        ``e_{t+1} = diff + e_t - compressed`` so compression errors are fed back
        into the next local update transmission.
        """

        if self._use_error_feedback():
            memory = self.error_feedback_memory.get(name)
            if memory is None or memory.shape != diff.shape:
                memory = torch.zeros_like(diff)
            corrected = diff + memory.to(diff.device)
            compressed = corrected
            if getattr(self.args, "enable_topk_sparsification", False):
                ratio = getattr(self.args, "topk_ratio", 1.0)
                compressed = topk_sparsify(compressed, ratio)
            compressed = self.uniform_quantize(compressed, bitwidth=bitwidth)
            self.error_feedback_memory[name] = (corrected - compressed).detach().clone()
            return compressed

        compressed = diff
        if getattr(self.args, "enable_topk_sparsification", False):
            ratio = getattr(self.args, "topk_ratio", 1.0)
            compressed = topk_sparsify(compressed, ratio)
        return self.uniform_quantize(compressed, bitwidth=bitwidth)

    def local_training(self, comm_rounds, uplink_bitwidth=None):
        start = time()
        initial = copy.deepcopy(self.model)
        self._apply_current_mask()
        params = dict(self.model.named_parameters())
        self._debug_last_comm_indicators = {}
        self._debug_last_comm_penalties = {}

        for epoch in range(1, self.args.local_epoch + 1):
            for data, label in self.tr_loader:
                data = data.to(self.device)
                label = label.to(self.device)
                self.model.train()
                output = self.model(data)
                loss_val = self.loss(output, label)

                if self.training_stage == "admm" and self.block_specs:
                    l1_term = torch.tensor(0.0, device=self.device)
                    quad_term = torch.tensor(0.0, device=self.device)
                    for name, spec in self.block_specs.items():
                        param = params[name]
                        ce = self.comm_cost[name].to(self.device)
                        indicator = self._resolve_comm_indicator(
                            name,
                            spec,
                            dtype=ce.dtype,
                            device=ce.device,
                        )
                        if indicator.numel() != ce.numel():
                            raise ValueError(
                                f"Communication cost size mismatch for layer '{name}'"
                            )
                        penalty = torch.dot(ce, indicator)
                        l1_term = l1_term + penalty
                        self._debug_last_comm_indicators[name] = (
                            indicator.detach().clone().cpu()
                        )
                        self._debug_last_comm_penalties[name] = float(
                            penalty.detach().cpu().item()
                        )
                        mask = self.block_masks.get(name)
                        if mask is not None:
                            mask_indicator = mask_to_indicator(
                                mask.to(indicator.device), spec
                            )
                            pruned = mask_indicator < 0.5
                            if pruned.any():
                                pruned_penalty = ce * indicator
                                assert torch.allclose(
                                    pruned_penalty[pruned],
                                    torch.zeros_like(pruned_penalty[pruned]),
                                    atol=1e-6,
                                ), (
                                    f"Pruned blocks of '{name}' still incur communication cost"
                                )
                        target = (self.admm_Z[name] - self.admm_U[name]).to(self.device)
                        rho = float(self.layer_rhos.get(name, self.args.admm_rho))
                        quad_term = quad_term + rho * torch.sum((param - target) ** 2)
                    loss_val = (
                        loss_val
                        + self.args.admm_lambda * l1_term
                        + 0.5 * quad_term
                    )

                self.optimizer.zero_grad()
                loss_val.backward()
                self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

        for name in self.model.state_dict():
            diff = self.model.state_dict()[name] - initial.state_dict()[name]
            comm_mask = self._communication_mask_for_difference(name, diff)
            if comm_mask is not None:
                diff = diff * comm_mask.to(diff.device)
            compressed_diff = self._compress_model_difference(
                name,
                diff,
                bitwidth=uplink_bitwidth,
            )
            self.model_difference[name] = compressed_diff

        if getattr(self.args, "enable_topk_sparsification", False):
            bitwidth = float(getattr(self.args, "m_bit_up", 32))
            sim_uplink_bits = 0.0
            for tensor in self.model_difference.values():
                sim_uplink_bits += float(torch.count_nonzero(tensor).item()) * bitwidth
        else:
            sim_uplink_bits = self._simulate_uplink_bits()
        return {
            "train_time": time() - start,
            "simulated_uplink_bits": sim_uplink_bits,
        }

    def local_test(self):
        start = time()
        total_acc = 0.0
        num = 0
        self.model.eval()
        std_loss = 0.0
        iteration = 0.0
        with torch.no_grad():
            for data, label in self.te_loader:
                data = data.to(self.device)
                label = label.to(self.device)
                output = self.model(data)
                pred = torch.max(output, dim=1)[1]
                te_acc = (pred.cpu().numpy() == label.cpu().numpy()).astype(np.float32).sum()

                total_acc += te_acc
                num += output.shape[0]

                std_loss += self.loss(output, label)
                iteration += 1
        std_acc = total_acc / num * 100.0
        std_loss /= iteration

        return std_acc, std_loss, time() - start

    def uniform_quantize(self, x, bitwidth=None):
        q_bit = int(self.args.m_bit if bitwidth is None else bitwidth)
        if q_bit == 32:
            return x
        elif q_bit == 1:
            return torch.sign(x)
        else:
            m = float(2 ** (q_bit - 1))
            out = torch.round(x * m) / m
            return out

    def requantize_model_difference(self, bitwidth):
        for name, diff in self.model_difference.items():
            self.model_difference[name] = self.uniform_quantize(diff, bitwidth=bitwidth)
