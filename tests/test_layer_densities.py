import types

import pytest

torch = pytest.importorskip("torch")

from main.server.Server_Class import Server
from main.client.Client_Class import Client
from main.utils.block_utils import indicator_to_mask, infer_block_spec


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(8, 4, bias=False)
        self.fc2 = torch.nn.Linear(4, 2, bias=False)


def _make_server(layer_alphas=None, cap_alpha=0.4):
    args = types.SimpleNamespace(
        num_clients=1,
        schedulingsize=1,
        cap_alpha=cap_alpha,
        layer_alphas=layer_alphas or {},
        m_bit_up=32,
        comm_cost_reduction="max",
        mask_stable_rounds=3,
        enable_admm_pruning=True,
    )
    model = TinyModel()
    return Server(args, model)


def _make_client():
    args = types.SimpleNamespace(
        learning_rate=0.1,
        momentum=0.0,
        weight_decay=0.0,
        local_epoch=1,
        m_bit=32,
        admm_lambda=0.0,
        admm_rho=0.0,
    )
    model = TinyModel()
    loss = torch.nn.CrossEntropyLoss()
    device = torch.device("cpu")
    return Client(args, model, loss, client_id=0, tr_loader=[], te_loader=[], device=device, scheduler=None)


def test_proj_structured_respects_layer_overrides():
    server = _make_server(layer_alphas={"fc1.weight": 0.75}, cap_alpha=0.4)
    params = dict(server.global_model.named_parameters())

    fc1_name = "fc1.weight"
    _, _, indicator = server.proj_structured(fc1_name, params[fc1_name].detach().clone())
    ce1 = server.comm_cost[fc1_name].to(indicator.device)
    total_cost1 = float(torch.sum(ce1).item())
    kept_cost1 = float(torch.dot(indicator, ce1).item())
    pruned_cost1 = total_cost1 - kept_cost1
    assert pruned_cost1 <= pytest.approx(0.75 * total_cost1, abs=1e-6)
    assert server.layer_alpha_targets[fc1_name] == pytest.approx(0.75)
    snapshot1 = server.layer_budget_snapshots[fc1_name]
    assert snapshot1["pruned_cost"] == pytest.approx(pruned_cost1)

    fc2_name = "fc2.weight"
    _, _, indicator2 = server.proj_structured(fc2_name, params[fc2_name].detach().clone())
    ce2 = server.comm_cost[fc2_name].to(indicator2.device)
    total_cost2 = float(torch.sum(ce2).item())
    kept_cost2 = float(torch.dot(indicator2, ce2).item())
    pruned_cost2 = total_cost2 - kept_cost2
    assert pruned_cost2 <= pytest.approx(0.4 * total_cost2, abs=1e-6)
    assert server.layer_alpha_targets[fc2_name] == pytest.approx(0.4)
    snapshot2 = server.layer_budget_snapshots[fc2_name]
    assert snapshot2["pruned_cost"] == pytest.approx(pruned_cost2)


def test_proj_structured_keeps_enough_cost():
    server = _make_server(cap_alpha=0.4)
    fc1_name = "fc1.weight"
    spec = server.block_specs[fc1_name]
    column_values = torch.arange(1, spec.num_blocks + 1, dtype=torch.float32)
    tensor = column_values.unsqueeze(0).repeat(spec.block_size, 1)

    _, _, indicator = server.proj_structured(fc1_name, tensor.clone())

    ce = server.comm_cost[fc1_name].to(indicator.device)
    snapshot = server.layer_budget_snapshots[fc1_name]
    target_keep_cost = (1.0 - server.layer_alpha_targets[fc1_name]) * snapshot["total_cost"]
    kept_cost = snapshot["kept_cost"]
    min_block_cost = float(torch.min(ce).item())

    kept_blocks = int(torch.count_nonzero(indicator).item())
    assert kept_blocks == 5
    assert kept_cost + 1e-6 >= target_keep_cost
    assert kept_cost - target_keep_cost < min_block_cost + 1e-6


def test_client_verifies_mask_budget():
    client = _make_client()
    fc1 = client.model.fc1.weight.data
    spec = infer_block_spec(fc1)
    indicator = torch.tensor([1, 0, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
    mask = indicator_to_mask(indicator, spec)
    zeros = torch.zeros_like(fc1)
    comm = torch.ones(spec.num_blocks, dtype=torch.float32)

    client.sync_structured_state(
        stage="admm",
        masks={"fc1.weight": mask},
        Z_dict={"fc1.weight": zeros.clone()},
        U_dict={"fc1.weight": zeros.clone()},
        block_specs={"fc1.weight": spec.to_dict()},
        comm_cost={"fc1.weight": comm},
        layer_alphas={"fc1.weight": 0.75},
    )

    with pytest.raises(AssertionError):
        client.sync_structured_state(
            stage="admm",
            masks={"fc1.weight": mask},
            Z_dict={"fc1.weight": zeros.clone()},
            U_dict={"fc1.weight": zeros.clone()},
            block_specs={"fc1.weight": spec.to_dict()},
            comm_cost={"fc1.weight": comm},
            layer_alphas={"fc1.weight": 0.5},
        )


def test_client_sync_structured_state_layer_rhos_defaults():
    client = _make_client()
    client.args.admm_rho = 0.25
    fc1 = client.model.fc1.weight.data
    fc2 = client.model.fc2.weight.data
    spec1 = infer_block_spec(fc1)
    spec2 = infer_block_spec(fc2)
    indicator1 = torch.ones(spec1.num_blocks, dtype=torch.float32)
    indicator2 = torch.ones(spec2.num_blocks, dtype=torch.float32)
    mask1 = indicator_to_mask(indicator1, spec1)
    mask2 = indicator_to_mask(indicator2, spec2)
    zeros1 = torch.zeros_like(fc1)
    zeros2 = torch.zeros_like(fc2)
    comm1 = torch.ones(spec1.num_blocks, dtype=torch.float32)
    comm2 = torch.ones(spec2.num_blocks, dtype=torch.float32)

    client.sync_structured_state(
        stage="admm",
        masks={"fc1.weight": mask1, "fc2.weight": mask2},
        Z_dict={"fc1.weight": zeros1.clone(), "fc2.weight": zeros2.clone()},
        U_dict={"fc1.weight": zeros1.clone(), "fc2.weight": zeros2.clone()},
        block_specs={"fc1.weight": spec1.to_dict(), "fc2.weight": spec2.to_dict()},
        comm_cost={"fc1.weight": comm1, "fc2.weight": comm2},
        layer_alphas={"fc1.weight": 1.0, "fc2.weight": 1.0},
        layer_rhos={"fc1.weight": 0.75},
    )

    assert client.layer_rhos["fc1.weight"] == pytest.approx(0.75)
    assert client.layer_rhos["fc2.weight"] == pytest.approx(0.25)


class DummyOptim:
    def zero_grad(self):
        return None

    def step(self):
        return None


def test_local_training_uses_layer_specific_rho():
    client = _make_client()
    fc1_weight = client.model.fc1.weight
    fc1_weight.data.fill_(0.5)
    spec = infer_block_spec(fc1_weight.data)
    indicator = torch.ones(spec.num_blocks, dtype=torch.float32)
    mask = indicator_to_mask(indicator, spec)
    zeros = torch.zeros_like(fc1_weight.data)
    comm = torch.ones(spec.num_blocks, dtype=torch.float32)

    client.sync_structured_state(
        stage="admm",
        masks={"fc1.weight": mask},
        Z_dict={"fc1.weight": zeros.clone()},
        U_dict={"fc1.weight": zeros.clone()},
        block_specs={"fc1.weight": spec.to_dict()},
        comm_cost={"fc1.weight": comm},
        layer_alphas={"fc1.weight": 1.0},
        layer_rhos={"fc1.weight": 0.5},
    )

    initial = fc1_weight.data.clone()
    client.loss = lambda output, label: output.sum() * 0.0
    client.optimizer = DummyOptim()
    client.tr_loader = [(torch.zeros(1, 8), torch.zeros(1, dtype=torch.long))]
    client.model.zero_grad()

    client.local_training(comm_rounds=1)

    grad = client.model.fc1.weight.grad
    expected = client.layer_rhos["fc1.weight"] * initial
    assert torch.allclose(grad, expected, atol=1e-6)
