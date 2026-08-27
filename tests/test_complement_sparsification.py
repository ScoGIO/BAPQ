from collections import OrderedDict
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from main.client.Client_Class import Client
from main.server.Server_Class import Server


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 1, bias=False)


def _args():
    return SimpleNamespace(
        num_clients=1,
        schedulingsize=1,
        bitwidth_strategy="cs",
        cs_sparsity=0.5,
        cs_warmup_rounds=1,
        cs_eta_prime=1.0,
        cap_alpha=0.5,
        layer_alphas={},
        layer_rhos={},
        m_bit=32,
        m_bit_up=32,
        comm_cost_reduction="max",
        mask_stable_rounds=3,
        admm_start_round=0,
        enable_admm_pruning=True,
        learning_rate=0.1,
        momentum=0.0,
        weight_decay=0.0,
        local_epoch=0,
        admm_lambda=0.0,
        admm_rho=0.0,
        enable_topk_sparsification=False,
    )


def test_server_starts_cs_with_dense_warmup_before_pruning():
    model = TinyModel()
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))

    server = Server(_args(), model)

    assert server.stage == "cs_warmup"
    assert not server.enable_admm_pruning
    assert server.masks == {}
    assert torch.equal(server.global_model.fc.weight, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))


def test_server_can_initialize_sparse_global_model_without_warmup():
    args = _args()
    args.cs_warmup_rounds = 0
    model = TinyModel()
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))

    server = Server(args, model)

    assert server.stage == "cs"
    assert server.cs_initialized
    assert torch.equal(server.masks["fc.weight"], torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
    assert torch.equal(server.global_model.fc.weight, torch.tensor([[0.0, 0.0, 3.0, 4.0]]))


def test_server_runs_dense_warmup_then_enables_cs_mask():
    args = _args()
    args.cs_warmup_rounds = 1
    model = TinyModel()
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    server = Server(args, model)

    client = SimpleNamespace(
        model_difference=OrderedDict(
            {"fc.weight": torch.tensor([[1.0, 1.0, 1.0, 1.0]])}
        )
    )

    server.start_round(0)
    server.aggregation([client], [0])

    dense_after_warmup = torch.tensor([[2.0, 3.0, 4.0, 5.0]])
    expected_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    assert server.stage == "cs"
    assert server.cs_initialized
    assert torch.equal(server.masks["fc.weight"], expected_mask)
    assert torch.equal(server.global_model.fc.weight, dense_after_warmup * expected_mask)


def test_client_uploads_only_global_mask_complement_for_cs():
    args = _args()
    model = TinyModel()
    data = torch.randn(2, 4)
    targets = torch.zeros(2, dtype=torch.long)
    loader = DataLoader(TensorDataset(data, targets), batch_size=2)
    client = Client(
        args,
        model,
        torch.nn.CrossEntropyLoss(),
        client_id=0,
        tr_loader=loader,
        te_loader=loader,
        device=torch.device("cpu"),
    )
    client.block_masks = {"fc.weight": torch.tensor([[0.0, 0.0, 1.0, 1.0]])}

    diff = torch.ones_like(model.fc.weight)
    comm_mask = client._communication_mask_for_difference("fc.weight", diff)

    assert torch.equal(comm_mask, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))


def test_server_aggregates_complement_delta_then_reprunes():
    args = _args()
    args.cs_warmup_rounds = 0
    model = TinyModel()
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    server = Server(args, model)

    client = SimpleNamespace(
        model_difference=OrderedDict(
            {"fc.weight": torch.tensor([[10.0, 0.0, 0.0, 0.0]])}
        )
    )

    server.aggregation([client], [0])

    dense_before_prune = torch.tensor([[10.0, 0.0, 3.0, 4.0]])
    expected_mask = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    assert torch.equal(server.masks["fc.weight"], expected_mask)
    assert torch.equal(server.global_model.fc.weight, dense_before_prune * expected_mask)
