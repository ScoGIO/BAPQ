"""FAIR quality-aware selection and aggregation utilities."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


def estimate_quality(history: Sequence[Tuple[int, float]], current_round: int, fallback: float, rho: float) -> float:
    """Estimate quality with exponential forgetting; fallback is used before any history exists."""
    if not history:
        return float(max(fallback, 1e-12))
    rho = float(np.clip(rho, 1e-12, 1.0))
    last_round = max(int(round_idx) for round_idx, _ in history)
    numerator = 0.0
    denominator = 0.0
    for round_idx, quality in history:
        weight = rho ** max(0, last_round - int(round_idx))
        numerator += weight * float(quality)
        denominator += weight
    if denominator <= 0.0:
        return float(max(fallback, 1e-12))
    return float(max(numerator / denominator, 1e-12))


def fallback_quality_proxy(client, min_quality: float = 0.0) -> float:
    """First-round FAIR quality proxy; data size is always available in this codebase."""
    dataset = getattr(getattr(client, "tr_loader", None), "dataset", None)
    size = len(dataset) if dataset is not None else 1
    return float(max(size, min_quality, 1e-12))


def client_bid(client, mode: str, runtime: float | None = None) -> float:
    dataset = getattr(getattr(client, "tr_loader", None), "dataset", None)
    size = float(len(dataset) if dataset is not None else 1)
    mode = str(mode or "constant").lower()
    if mode == "data_size":
        return max(size, 1e-12)
    if mode == "runtime" and runtime is not None and runtime > 0:
        return max(float(runtime), 1e-12)
    return 1.0


def select_winners(q_hat: Dict[int, float], bids: Dict[int, float], budget: float | None) -> Tuple[List[int], Dict[int, float]]:
    ordered = sorted(q_hat, key=lambda cid: (-(q_hat[cid] / max(bids[cid], 1e-12)), cid))
    if budget is None:
        return ordered, {cid: bids[cid] for cid in ordered}
    budget = max(float(budget), 0.0)
    winners: List[int] = []
    spent = 0.0
    loser = None
    for cid in ordered:
        bid = max(float(bids[cid]), 1e-12)
        if spent + bid <= budget + 1e-12:
            winners.append(cid)
            spent += bid
        else:
            loser = cid
            break
    if not winners and ordered and bids[ordered[0]] <= budget + 1e-12:
        winners = [ordered[0]]
    payments: Dict[int, float] = {}
    if loser is not None and q_hat.get(loser, 0.0) > 0:
        ratio = bids[loser] / q_hat[loser]
        remaining = budget
        for cid in winners:
            pay = min(max(ratio * q_hat[cid], bids[cid]), remaining)
            payments[cid] = pay
            remaining -= pay
            if remaining <= 1e-12:
                break
    for cid in winners:
        payments.setdefault(cid, min(bids[cid], max(budget - sum(payments.values()), 0.0)))
    return winners, payments


def _client_data_size(client) -> float:
    dataset = getattr(getattr(client, "tr_loader", None), "dataset", None)
    return float(len(dataset) if dataset is not None else 1)


def effective_aggregation_weights(Clients_list, client_ids: Sequence[int], weights: Dict[int, float]) -> Dict[int, float]:
    """Return the non-negative weights FAIR will use for aggregation.

    FAIR quality can legitimately be zero when a selected client has no local loss
    improvement.  If every selected client has zero quality, aggregating with the
    raw quality scores would produce an all-zero delta and silently freeze the
    global model.  In that degenerate case, fall back to FedAvg-style data-size
    weights so the round still aggregates the selected client updates.
    """
    selected = list(client_ids)
    sanitized = {cid: max(float(weights.get(cid, 0.0)), 0.0) for cid in selected}
    if sum(sanitized.values()) > 0.0:
        return sanitized
    return {cid: max(_client_data_size(Clients_list[cid]), 1e-12) for cid in selected}


def _weighted_delta(Clients_list, client_ids: Sequence[int], weights: Dict[int, float], global_state=None) -> OrderedDict:
    effective_weights = effective_aggregation_weights(Clients_list, client_ids, weights)
    total = sum(effective_weights.values()) or float(max(len(client_ids), 1))
    agg = OrderedDict()
    for cid in client_ids:
        coeff = float(effective_weights.get(cid, 0.0)) / total
        for name, diff in Clients_list[cid].model_difference.items():
            if not torch.is_floating_point(diff):
                continue
            term = diff.detach().clone() * coeff
            agg[name] = term if name not in agg else agg[name] + term
    return agg


def _flatten_update(update: Dict[str, torch.Tensor]) -> torch.Tensor:
    parts = [tensor.detach().float().reshape(-1).cpu() for tensor in update.values() if torch.is_floating_point(tensor)]
    return torch.cat(parts) if parts else torch.zeros(1)


def fair_aggregate(server, Clients_list, client_ids: Sequence[int], quality_weights: Dict[int, float], eta: float = 1.0, enable_filter: bool = True):
    selected = list(client_ids)
    if not selected:
        return {"kept": [], "filtered": []}
    global_state = server.global_model.state_dict()
    provisional_delta = _weighted_delta(Clients_list, selected, quality_weights, global_state)
    kept = selected
    filtered: List[int] = []
    if enable_filter and len(selected) > 1:
        prov_vec = _flatten_update(provisional_delta)
        prov_norm = prov_vec.norm().item()
        sims = {}
        for cid in selected:
            vec = _flatten_update(Clients_list[cid].model_difference)
            denom = max(vec.norm().item() * prov_norm, 1e-12)
            sims[cid] = float(torch.dot(vec, prov_vec).item() / denom)
        values = np.array(list(sims.values()), dtype=float)
        mean, median, std = float(values.mean()), float(np.median(values)), float(values.std())
        if mean > median:
            kept = [cid for cid in selected if sims[cid] <= median + eta * std]
        else:
            kept = [cid for cid in selected if sims[cid] >= median - eta * std]
        if not kept:
            kept = selected
        filtered = [cid for cid in selected if cid not in kept]
    effective_weights = effective_aggregation_weights(Clients_list, kept, quality_weights)
    final_delta = _weighted_delta(Clients_list, kept, effective_weights, global_state)
    new_state = OrderedDict((name, tensor.detach().clone()) for name, tensor in global_state.items())
    for name, delta in final_delta.items():
        if name in new_state:
            new_state[name] = new_state[name] + delta.to(new_state[name].device)
    server.global_model.load_state_dict(server.apply_mask_to_state_dict(new_state))
    return {"kept": kept, "filtered": filtered, "effective_weights": effective_weights}
