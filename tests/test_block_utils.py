import pytest

torch = pytest.importorskip("torch")

from main.utils.block_utils import (
    apply_mask_,
    indicator_to_mask,
    infer_block_spec,
    mask_to_indicator,
    masked_fedavg_average,
)


def test_indicator_roundtrip_conv():
    weight = torch.randn(4, 3, 3, 3)
    spec = infer_block_spec(weight)
    indicator = torch.tensor([1, 0, 1, 0], dtype=torch.float32)
    mask = indicator_to_mask(indicator, spec)
    roundtrip = mask_to_indicator(mask, spec)
    assert torch.equal(indicator, roundtrip)


def test_indicator_roundtrip_linear():
    weight = torch.randn(5, 6)
    spec = infer_block_spec(weight)
    indicator = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.float32)
    mask = indicator_to_mask(indicator, spec)
    roundtrip = mask_to_indicator(mask, spec)
    assert torch.equal(indicator, roundtrip)


def test_masked_average_matches_apply_late():
    mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    updates = [torch.ones_like(mask), 2 * torch.ones_like(mask)]
    avg_masked_first = masked_fedavg_average(updates, mask)
    stacked = torch.stack(updates, dim=0).mean(dim=0)
    avg_masked_late = stacked * mask
    assert torch.allclose(avg_masked_first, avg_masked_late)


def test_apply_mask_inplace():
    tensor = torch.arange(6, dtype=torch.float32).view(2, 3)
    mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    apply_mask_(tensor, mask)
    expected = torch.tensor([[0.0, 0.0, 2.0], [0.0, 4.0, 0.0]], dtype=torch.float32)
    assert torch.equal(tensor, expected)
