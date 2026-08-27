from collections import OrderedDict

import pytest
import types


torch = pytest.importorskip("torch")

from main.server.Server_Class import Server
from main.utils.block_utils import mask_to_indicator


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(8, 4, bias=False)


def _make_server(admm_start_round=0, cap_alpha=0.5):
    args = types.SimpleNamespace(
        num_clients=1,
        schedulingsize=1,
        cap_alpha=cap_alpha,
        layer_alphas={},
        m_bit_up=32,
        comm_cost_reduction="max",
        mask_stable_rounds=3,
        admm_start_round=admm_start_round,
        enable_admm_pruning=True,
    )
    model = TinyModel()
    return Server(args, model)


def test_admm_is_delayed_until_configured_round():
    server = _make_server(admm_start_round=3, cap_alpha=0.5)

    assert server.stage == "warmup"

    warmup_mask = server.masks["fc1.weight"]
    assert torch.allclose(warmup_mask, torch.ones_like(warmup_mask))

    dummy = OrderedDict({"fc1.weight": torch.ones_like(warmup_mask)})
    warmup_applied = server.apply_mask_to_state_dict(OrderedDict((k, v.clone()) for k, v in dummy.items()))
    assert torch.allclose(warmup_applied["fc1.weight"], dummy["fc1.weight"])

    server.start_round(0)
    assert server.stage == "warmup"
    server.start_round(1)
    assert server.stage == "warmup"
    server.start_round(3)
    assert server.stage == "admm"

    admm_mask = server.masks["fc1.weight"]
    indicator = mask_to_indicator(admm_mask, server.block_specs["fc1.weight"])
    ce = server.comm_cost["fc1.weight"]
    total_cost = float(torch.sum(ce).item())
    kept_cost = float(torch.dot(indicator.to(ce.device), ce).item())
    pruned_cost = total_cost - kept_cost
    assert pruned_cost > 0.0
    assert pruned_cost <= pytest.approx(0.5 * total_cost, abs=1e-6)

    masked = server.apply_mask_to_state_dict(OrderedDict((k, v.clone()) for k, v in dummy.items()))
    assert torch.count_nonzero(masked["fc1.weight"]) < masked["fc1.weight"].numel()
