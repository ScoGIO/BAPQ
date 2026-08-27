from collections import OrderedDict
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from main.fair import effective_aggregation_weights, fair_aggregate


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.0]))


class TinyServer:
    def __init__(self):
        self.global_model = TinyModel()

    def apply_mask_to_state_dict(self, state_dict):
        return state_dict


def _client(delta, samples):
    dataset = TensorDataset(torch.arange(samples, dtype=torch.float32).view(-1, 1), torch.zeros(samples))
    return SimpleNamespace(
        tr_loader=DataLoader(dataset, batch_size=1),
        model_difference=OrderedDict({"weight": torch.tensor([float(delta)])}),
    )


def test_effective_aggregation_weights_fall_back_to_data_size_when_all_quality_weights_are_zero():
    clients = [_client(1.0, 2), _client(3.0, 6)]

    weights = effective_aggregation_weights(clients, [0, 1], {0: 0.0, 1: 0.0})

    assert weights == {0: 2.0, 1: 6.0}


def test_fair_aggregate_uses_nonzero_fallback_weights_for_zero_quality_round():
    server = TinyServer()
    clients = [_client(1.0, 2), _client(3.0, 6)]

    result = fair_aggregate(server, clients, [0, 1], {0: 0.0, 1: 0.0}, enable_filter=False)

    assert result["effective_weights"] == {0: 2.0, 1: 6.0}
    assert server.global_model.weight.item() == pytest.approx(2.5)
