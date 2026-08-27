from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from main.client.Client_Class import Client


def _make_client(bitwidth=1):
    args = SimpleNamespace(
        learning_rate=0.1,
        momentum=0.0,
        weight_decay=0.0,
        local_epoch=0,
        m_bit=bitwidth,
        m_bit_up=bitwidth,
        admm_lambda=0.0,
        admm_rho=0.0,
        bitwidth_strategy="efsgd",
        enable_topk_sparsification=False,
    )
    model = torch.nn.Linear(2, 2, bias=False)
    data = torch.randn(2, 2)
    targets = torch.randint(0, 2, (2,))
    loader = DataLoader(TensorDataset(data, targets), batch_size=2)
    return Client(
        args,
        model,
        torch.nn.CrossEntropyLoss(),
        client_id=0,
        tr_loader=loader,
        te_loader=loader,
        device=torch.device("cpu"),
    )


def test_error_feedback_residual_is_added_to_next_compression():
    client = _make_client(bitwidth=1)
    diff = torch.full((2,), 0.25)

    first = client._compress_model_difference("weight", diff, bitwidth=1)
    assert torch.equal(first, torch.ones_like(diff))
    assert torch.allclose(client.error_feedback_memory["weight"], torch.full((2,), -0.75))

    second = client._compress_model_difference("weight", diff, bitwidth=1)
    assert torch.equal(second, -torch.ones_like(diff))
    assert torch.allclose(client.error_feedback_memory["weight"], torch.full((2,), 0.5))
