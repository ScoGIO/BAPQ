import copy
from collections import OrderedDict
from typing import Dict, Tuple

import torch
import numpy as np
from torch.nn import Parameter

from utils.block_utils import (
    BlockSpec,
    apply_mask_,
    indicator_to_mask,
    iter_named_block_specs,
)


class Server():

    def __init__(self, args, model):
        self.clients_list = np.arange(args.num_clients)
        self.args = args
        self.global_model = copy.deepcopy(model)
        self.strategy = str(getattr(self.args, "bitwidth_strategy", "")).lower().strip()
        self.use_complement_sparsification = self.strategy in {
            "cs",
            "complement_sparsification",
            "complement-sparsification",
        }
        self.enable_admm_pruning = bool(getattr(self.args, "enable_admm_pruning", True))
        if self.use_complement_sparsification:
            # Complement Sparsification owns the sparse-mask lifecycle and does
            # not use server-side ADMM or raw-data fine-tuning.
            self.enable_admm_pruning = False
        start_round = int(getattr(self.args, "admm_start_round", 0) or 0)
        self.admm_start_round = max(0, start_round)
        if self.use_complement_sparsification:
            self.stage = "cs"
        elif not self.enable_admm_pruning:
            self.stage = "fedavg"
        elif self.admm_start_round <= 0:
            self.stage = "admm"
        else:
            self.stage = "warmup"
        self.current_round = 0
        self.block_specs: Dict[str, BlockSpec] = {}
        self.Z: Dict[str, torch.Tensor] = {}
        self.U: Dict[str, torch.Tensor] = {}
        self.masks: Dict[str, torch.Tensor] = {}
        self.mask_indicators: Dict[str, torch.Tensor] = {}
        self.comm_cost: Dict[str, torch.Tensor] = {}
        self._latest_comm_stats: Dict[int, Dict[str, float]] = {}
        self._latest_comm_summary: Dict[str, object] = {}
        self._sim_down_bits: float = 0.0
        self.mask_stable_counter = 0
        self.frozen_round: int | None = None
        overrides = getattr(self.args, "layer_alphas", {}) or {}
        self.layer_alpha_overrides: Dict[str, float] = {
            str(name): float(value) for name, value in overrides.items()
        }
        self.layer_alpha_targets: Dict[str, float] = {}
        self.layer_budget_snapshots: Dict[str, Dict[str, float]] = {}
        rho_overrides = getattr(self.args, "layer_rhos", {}) or {}
        self.layer_rho_overrides: Dict[str, float] = {
            str(name): float(value) for name, value in rho_overrides.items()
        }
        self.layer_rhos: Dict[str, float] = {}

        self.cs_warmup_rounds = max(
            0, int(getattr(self.args, "cs_warmup_rounds", 1) or 0)
        )
        self.cs_initialized = False

        if self.use_complement_sparsification:
            if self.cs_warmup_rounds <= 0:
                self._init_complement_sparsification_state()
            else:
                # Start CS with dense FedAvg warmup instead of pruning a random
                # initialization. Masks remain empty until the warmup aggregate
                # is available, so clients upload full deltas during warmup.
                self.stage = "cs_warmup"
                self.compute_comm_cost()
        else:
            self._init_structured_state()


    # --- Complement Sparsification helpers ---------------------------------------
    def _cs_sparsity(self) -> float:
        value = getattr(self.args, "cs_sparsity", None)
        if value is None:
            value = getattr(self.args, "cap_alpha", 0.0)
        return float(np.clip(float(value), 0.0, 1.0))

    @staticmethod
    def _is_cs_prunable_tensor(tensor: torch.Tensor) -> bool:
        # Match the paper implementation's low-magnitude weight pruning spirit:
        # prune trainable weight tensors, while keeping biases/batch-norm stats dense.
        return torch.is_floating_point(tensor) and tensor.dim() >= 2

    def _make_cs_mask_for_tensor(self, tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
        mask = torch.ones_like(tensor, dtype=torch.float32, device=tensor.device)
        if not self._is_cs_prunable_tensor(tensor):
            return mask
        numel = tensor.numel()
        prune_count = int(round(float(sparsity) * numel))
        prune_count = max(0, min(prune_count, numel))
        if prune_count <= 0:
            return mask
        if prune_count >= numel:
            return torch.zeros_like(mask)
        flat_abs = tensor.detach().abs().reshape(-1)
        prune_indices = torch.topk(flat_abs, k=prune_count, largest=False).indices
        flat_mask = mask.reshape(-1)
        flat_mask[prune_indices] = 0.0
        return mask

    def _build_cs_masks(self, state_dict: OrderedDict) -> Dict[str, torch.Tensor]:
        sparsity = self._cs_sparsity()
        return {
            name: self._make_cs_mask_for_tensor(tensor, sparsity).detach().clone().cpu()
            for name, tensor in state_dict.items()
        }

    def _apply_cs_masks_to_state_dict(self, state_dict: OrderedDict) -> OrderedDict:
        for name, mask in self.masks.items():
            if name in state_dict and self._is_cs_prunable_tensor(state_dict[name]):
                state_dict[name] = state_dict[name] * mask.to(state_dict[name].device)
        return state_dict

    def _init_complement_sparsification_state(self) -> None:
        state_dict = copy.deepcopy(self.global_model.state_dict())
        self.masks = self._build_cs_masks(state_dict)
        sparse_state = self._apply_cs_masks_to_state_dict(state_dict)
        self.global_model.load_state_dict(sparse_state)
        self.mask_indicators = {}
        self.Z = {}
        self.U = {}
        self.block_specs = {}
        self.comm_cost = {}
        self.cs_initialized = True
        self.stage = "cs"
        self.compute_comm_cost()

    def _cs_complement_mask(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        mask = self.masks.get(name)
        if mask is None:
            return torch.ones_like(tensor, dtype=torch.float32, device=tensor.device)
        if not self._is_cs_prunable_tensor(tensor):
            return torch.ones_like(tensor, dtype=torch.float32, device=tensor.device)
        return 1.0 - mask.to(tensor.device, dtype=torch.float32)

    def _count_cs_bits(self, masks: Dict[str, torch.Tensor] | None = None, *, complement: bool = False) -> float:
        if masks is None:
            masks = self.masks
        bitwidth = float(getattr(self.args, "m_bit_up", 32))
        bits = 0.0
        for name, tensor in self.global_model.state_dict().items():
            mask = masks.get(name)
            if mask is None or not self._is_cs_prunable_tensor(tensor):
                count = tensor.numel()
            elif complement:
                count = int(torch.count_nonzero(1.0 - mask).item())
            else:
                count = int(torch.count_nonzero(mask).item())
            bits += float(count) * bitwidth
        return bits

    def _aggregation_complement_sparsification(self, Clients_list, sampling_set):
        dense_state = copy.deepcopy(self.global_model.state_dict())
        avg_complement_delta = OrderedDict()
        divisor = float(max(len(sampling_set), 1))
        for i, client_idx in enumerate(sampling_set):
            local_difference = Clients_list[client_idx].model_difference
            for name, diff in local_difference.items():
                if i == 0:
                    avg_complement_delta[name] = diff.detach().clone() / divisor
                else:
                    avg_complement_delta[name] += diff.detach().clone() / divisor

        eta_prime = float(getattr(self.args, "cs_eta_prime", 1.0))
        for name, delta in avg_complement_delta.items():
            if name in dense_state:
                dense_state[name] = (
                    dense_state[name] + eta_prime * delta.to(dense_state[name].device)
                )

        # Server-side low-magnitude pruning: aggregate sparse global + complement
        # uploads into a dense model, then prune again without server raw data.
        self.masks = self._build_cs_masks(dense_state)
        sparse_state = self._apply_cs_masks_to_state_dict(dense_state)
        self.global_model.load_state_dict(sparse_state)
        self.compute_comm_cost()

    # --- structured state helpers -------------------------------------------------
    def _init_structured_state(self) -> None:
        params = dict(self.global_model.named_parameters())
        for name, spec in iter_named_block_specs(self.global_model):
            param = params[name].data
            self.block_specs[name] = spec
            self.Z[name] = param.clone()
            self.U[name] = torch.zeros_like(param)
            indicator = torch.ones(spec.num_blocks, dtype=torch.float32, device=param.device)
            self.mask_indicators[name] = indicator.detach().clone().cpu()
            mask = indicator_to_mask(indicator, spec).to(param.device)
            self.masks[name] = mask.detach().clone().cpu()
        self.compute_comm_cost()
        self._refresh_layer_alpha_targets()
        self._refresh_layer_rho_targets()
        if self.stage != "warmup":
            self._align_masks_with_budget(params)

    def _align_masks_with_budget(self, params: Dict[str, Parameter] | None = None) -> None:
        if params is None:
            params = dict(self.global_model.named_parameters())
        for name, spec in self.block_specs.items():
            param = params.get(name, None)
            if param is None:
                continue
            if spec.num_blocks == 0:
                continue
            projected, mask, indicator = self.proj_structured(name, param.data)
            apply_mask_(param.data, mask)
            self.Z[name] = projected.detach().clone().to(param.device)
            self.U[name].zero_()
            self.mask_indicators[name] = indicator.detach().clone().cpu()
            self.masks[name] = mask.detach().clone().cpu()

    def _refresh_layer_alpha_targets(self) -> None:
        for name in self.block_specs:
            self.layer_alpha_targets[name] = self._resolve_layer_alpha(name)

    def _resolve_layer_alpha(self, name: str) -> float:
        if not self.enable_admm_pruning:
            return 0.0

        alpha = self.layer_alpha_overrides.get(
            name, getattr(self.args, "cap_alpha", 0.0)
        )
        return float(np.clip(alpha, 0.0, 1.0))

    def _refresh_layer_rho_targets(self) -> None:
        for name in self.block_specs:
            self.layer_rhos[name] = self._resolve_layer_rho(name)

    def _resolve_layer_rho(self, name: str) -> float:
        base = float(getattr(self.args, "admm_rho", 0.0))
        rho = self.layer_rho_overrides.get(name, base)
        return float(max(rho, 0.0))

    @staticmethod
    def _blockwise_l1_norm(tensor: torch.Tensor, spec: BlockSpec) -> torch.Tensor:
        """Return the L1 norm per structured block.

        The reshaping rules follow ``BlockSpec`` conventions:

        * Conv2d weights ``(out, in, kh, kw)`` split along ``axis`` 0 (output
          channels) or 1 (input channels).
        * Linear weights ``(out, in)`` split along ``axis`` 0 (output features)
          or 1 (input features).
        """

        if len(spec.param_shape) == 4:
            if spec.axis == 0:
                W = tensor.view(spec.num_blocks, spec.block_size)
            elif spec.axis == 1:
                W = (
                    tensor.permute(1, 0, 2, 3)
                    .contiguous()
                    .view(spec.num_blocks, spec.block_size)
                )
            else:
                raise ValueError("Unsupported axis for Conv2d")
        elif len(spec.param_shape) == 2:
            if spec.axis == 0:
                W = tensor.view(spec.num_blocks, spec.block_size)
            elif spec.axis == 1:
                W = tensor.t().contiguous().view(spec.num_blocks, spec.block_size)
            else:
                raise ValueError("Unsupported axis for Linear")
        else:
            raise ValueError("Only 2D/4D params are supported")

        return W.abs().sum(dim=1)

    def record_comm_stats(self, stats: Dict[int, Dict[str, float]]) -> None:
        self._latest_comm_stats = stats

    def compute_comm_cost(self) -> Dict[str, torch.Tensor]:
        if getattr(self, "use_complement_sparsification", False):
            sim_bits = self._count_cs_bits(complement=False)
            self._sim_down_bits = sim_bits
            self._latest_comm_summary = {
                "mode": "complement_sparsification",
                "bandwidths": [],
                "weights": [],
                "factor": 1.0,
                "bitwidth": float(getattr(self.args, "m_bit_up", 32)),
                "simulated_downlink_bits": sim_bits,
                "simulated_uplink_bits": self._count_cs_bits(complement=True),
            }
            self.comm_cost = {}
            return self.comm_cost

        bitwidth = float(getattr(self.args, "m_bit_up", 32))
        mode = str(getattr(self.args, "comm_cost_reduction", "max")).lower()
        stats = getattr(self, "_latest_comm_stats", None) or {}

        bandwidths = []
        weights = []
        eps = 1e-8
        for payload in stats.values():
            bw = payload.get("effective_uplink_mbps") or payload.get("configured_uplink_mbps")
            if bw is None or bw <= 0:
                continue
            bandwidths.append(float(bw))
            weights.append(max(float(payload.get("train_time", 0.0) + payload.get("test_time", 0.0)), eps))

        factor = 1.0
        if bandwidths:
            inv = [1.0 / max(bw, eps) for bw in bandwidths]
            if mode == "weighted":
                total_w = sum(weights)
                if total_w <= eps:
                    factor = float(sum(inv) / len(inv))
                else:
                    norm = [w / total_w for w in weights]
                    factor = float(sum(w * v for w, v in zip(norm, inv)))
            else:  # default to max
                factor = float(max(inv))

        costs: Dict[str, torch.Tensor] = {}
        sim_bits = 0.0
        for name, spec in self.block_specs.items():
            base_cost = float(spec.block_size * bitwidth)
            ce_vec = torch.full(
                (spec.num_blocks,), base_cost * factor, dtype=torch.float32
            )
            costs[name] = ce_vec

            indicator = self.mask_indicators.get(name)
            if indicator is None:
                kept_blocks = spec.num_blocks
            else:
                kept_blocks = int(torch.count_nonzero(indicator).item())
            sim_bits += kept_blocks * spec.block_size * bitwidth

        self._sim_down_bits = sim_bits
        self.comm_cost = costs
        self._latest_comm_summary = {
            "mode": mode,
            "bandwidths": bandwidths,
            "weights": weights,
            "factor": factor,
            "bitwidth": bitwidth,
            "simulated_downlink_bits": sim_bits,
        }
        return costs

    def get_latest_comm_summary(self) -> Dict[str, object]:
        return getattr(self, "_latest_comm_summary", {})

    def proj_structured(self, name: str, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spec = self.block_specs[name]
        ce = self.comm_cost[name].to(tensor.device)
        norms = self._blockwise_l1_norm(tensor, spec)
        phi = ce * norms
        alpha = self._resolve_layer_alpha(name)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        self.layer_alpha_targets[name] = alpha

        total_cost = float(torch.sum(ce).item())
        indicator = torch.zeros_like(phi)

        if spec.num_blocks == 0:
            kept_cost = 0.0
        elif total_cost <= 0.0:
            # Zero-cost blocks can be kept without affecting the budget.
            indicator.fill_(1.0 if alpha < 1.0 else 0.0)
            kept_cost = float(torch.dot(indicator, ce).item())
        else:
            keep_cost = (1.0 - alpha) * total_cost
            keep_cost = float(np.clip(keep_cost, 0.0, total_cost))
            if keep_cost <= 0.0:
                kept_cost = 0.0
            elif keep_cost >= total_cost:
                indicator.fill_(1.0)
                kept_cost = total_cost
            else:
                _, indices = torch.sort(phi, descending=True)
                sorted_ce = ce[indices]
                cumulative_cost = torch.cumsum(sorted_ce, dim=0)
                threshold = torch.tensor(
                    keep_cost, dtype=cumulative_cost.dtype, device=cumulative_cost.device
                )
                # Ensure the kept blocks meet or exceed the required communication budget.
                keep_index = torch.searchsorted(cumulative_cost, threshold, right=False).item()
                keep_count = int(keep_index + 1)
                keep_count = max(0, min(keep_count, spec.num_blocks))
                if keep_count > 0:
                    indicator[indices[:keep_count]] = 1.0
                kept_cost = float(torch.dot(indicator, ce).item())

        pruned_cost = total_cost - kept_cost
        if total_cost > 0.0:
            budget = alpha * total_cost
            tol = max(1e-6, 1e-4 * total_cost)
            assert (
                pruned_cost <= budget + tol
            ), f"Layer {name} prunes cost {pruned_cost} exceeding budget {budget}"

        self.layer_budget_snapshots[name] = {
            "alpha": alpha,
            "total_cost": total_cost,
            "kept_cost": kept_cost,
            "pruned_cost": pruned_cost,
            "kept_blocks": int(torch.count_nonzero(indicator).item()),
        }

        mask = indicator_to_mask(indicator, spec).to(tensor.device)
        projected = tensor * mask
        return projected, mask, indicator

    def apply_mask_to_state_dict(self, state_dict: OrderedDict) -> OrderedDict:
        if getattr(self, "use_complement_sparsification", False):
            return self._apply_cs_masks_to_state_dict(state_dict)
        if self.stage == "warmup":
            return state_dict
        for name, mask in self.masks.items():
            if name in state_dict:
                state_dict[name] = state_dict[name] * mask.to(state_dict[name].device)
        return state_dict

    def start_round(self, round_idx: int) -> None:
        self.current_round = round_idx
        if (
            self.enable_admm_pruning
            and self.stage == "warmup"
            and self.frozen_round is None
            and round_idx >= self.admm_start_round
        ):
            self._align_masks_with_budget()
            self.stage = "admm"
            self.mask_stable_counter = 0

    def freeze_structure(self) -> None:
        if self.stage == "fedavg":
            return
        self.stage = "fedavg"
        self.frozen_round = self.current_round
        self.mask_stable_counter = 0
        for name in self.U:
            self.U[name].zero_()
            self.Z[name] = dict(self.global_model.named_parameters())[name].data.clone()

    # --- federated operations -----------------------------------------------------
    def sample_clients(self):
        sampling_set = np.random.choice(self.args.num_clients, self.args.schedulingsize, replace=False)
        return sampling_set

    def _clone_payload(self, payload: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {name: tensor.detach().clone() for name, tensor in payload.items()}

    def broadcast(self, Clients_list, Clients_list_idx=None, payload_sd=None):
        if Clients_list_idx is None:
            Clients_list_idx = self.clients_list
        self._refresh_layer_rho_targets()
        for client_idx in Clients_list_idx:
            with torch.no_grad():
                if payload_sd is None:
                    state_dict = copy.deepcopy(self.global_model.state_dict())
                else:
                    state_dict = self._clone_payload(payload_sd)
                Clients_list[client_idx].model.load_state_dict(state_dict)
                Clients_list[client_idx].sync_structured_state(
                    stage=self.stage,
                    masks=self._clone_payload(self.masks),
                    Z_dict=self._clone_payload(self.Z),
                    U_dict=self._clone_payload(self.U),
                    block_specs={} if self.use_complement_sparsification else {name: spec.to_dict() for name, spec in self.block_specs.items()},
                    comm_cost={} if self.use_complement_sparsification else {name: tensor.detach().clone() for name, tensor in self.comm_cost.items()},
                    layer_alphas=self.layer_alpha_targets.copy(),
                    layer_rhos=self.layer_rhos.copy(),
                )

    def _aggregation_fedavg_dense(self, Clients_list, sampling_set):
        weight_dict = OrderedDict()
        weight_difference_dict = OrderedDict()
        divisor = float(max(len(sampling_set), 1))
        for i, client in enumerate(sampling_set):
            local_difference = Clients_list[client].model_difference
            if i == 0:
                for key in local_difference.keys():
                    weight_difference_dict[key] = local_difference[key] / divisor
            else:
                for key in local_difference.keys():
                    weight_difference_dict[key] += local_difference[key] / divisor

        for key in weight_difference_dict.keys():
            weight_dict[key] = self.global_model.state_dict()[key] + weight_difference_dict[key]
        weight_dict = self.apply_mask_to_state_dict(weight_dict)
        self.global_model.load_state_dict(weight_dict)

    def aggregation(self, Clients_list, sampling_set):
        if getattr(self, "use_complement_sparsification", False):
            if not getattr(self, "cs_initialized", False):
                self._aggregation_fedavg_dense(Clients_list, sampling_set)
                if self.current_round + 1 >= self.cs_warmup_rounds:
                    self._init_complement_sparsification_state()
                return
            return self._aggregation_complement_sparsification(Clients_list, sampling_set)

        self._aggregation_fedavg_dense(Clients_list, sampling_set)

    def admm_update(self) -> Tuple[bool, bool]:
        if not self.enable_admm_pruning:
            return False, False

        if self.stage != "admm":
            return False, False

        mask_changed = False
        for name, spec in self.block_specs.items():
            param = dict(self.global_model.named_parameters())[name]
            U = self.U[name].to(param.device)
            V = param.data + U
            projected, mask, indicator = self.proj_structured(name, V)
            self.Z[name] = projected.detach().clone().to(param.device)
            self.U[name] = (U + param.data - projected).detach().clone().to(param.device)
            apply_mask_(param.data, mask)
            prev_indicator = self.mask_indicators[name].to(indicator.device)
            if not torch.equal(prev_indicator, indicator):
                mask_changed = True
            self.mask_indicators[name] = indicator.detach().clone().cpu()
            self.masks[name] = mask.detach().clone().cpu()

        if mask_changed:
            self.mask_stable_counter = 0
        else:
            self.mask_stable_counter += 1

        froze = False
        if self.mask_stable_counter >= getattr(self.args, "mask_stable_rounds", 3):
            self.freeze_structure()
            froze = True

        return mask_changed, froze
