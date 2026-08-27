import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace

from torch.utils.data import DataLoader, TensorDataset

from main.client.Client_Class import Client
from main.utils.block_utils import infer_block_spec


def _make_args():
    return SimpleNamespace(
        learning_rate=0.1,
        momentum=0.0,
        weight_decay=0.0,
        local_epoch=1,
        m_bit=32,
        admm_lambda=0.5,
        admm_rho=0.1,
    )


def test_local_training_comm_penalty_respects_mask():
    args = _make_args()
    model = torch.nn.Linear(2, 2, bias=False)
    loss_fn = torch.nn.CrossEntropyLoss()

    data = torch.randn(4, 2)
    targets = torch.randint(0, 2, (4,))
    dataset = TensorDataset(data, targets)
    loader = DataLoader(dataset, batch_size=2)

    client = Client(
        args,
        model,
        loss_fn,
        client_id=0,
        tr_loader=loader,
        te_loader=loader,
        device=torch.device("cpu"),
    )

    weight_name = "weight"
    spec = infer_block_spec(model.weight.data)
    mask = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)

    client.training_stage = "admm"
    client.block_specs = {weight_name: spec}
    client.block_masks = {weight_name: mask}
    client.comm_cost = {weight_name: torch.tensor([0.7, 5.3], dtype=torch.float32)}
    client.admm_Z = {weight_name: mask.clone()}
    client.admm_U = {weight_name: torch.zeros_like(mask)}
    client.layer_rhos = {weight_name: 0.1}

    client.local_training(comm_rounds=0)

    indicator = client._debug_last_comm_indicators[weight_name]
    assert indicator.tolist() == pytest.approx([1.0, 0.0])

    penalty = client._debug_last_comm_penalties[weight_name]
    assert penalty == pytest.approx(0.7)
