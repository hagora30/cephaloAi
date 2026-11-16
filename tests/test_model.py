import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from cephaloai.model import HeatmapNet, heatmap_loss  # noqa: E402


def _net(backbone: str = "resnet18") -> HeatmapNet:
    return HeatmapNet(backbone, num_landmarks=29, pretrained=False, decoder_channels=16)


def test_output_is_stride_four_heatmaps() -> None:
    net = _net().eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 1, 128, 160))
    assert net.stride == 4
    assert tuple(out.shape) == (2, 29, 32, 40)


def test_hrnet_backbone_builds_and_produces_stride_four_maps() -> None:
    net = HeatmapNet("hrnet_w32", num_landmarks=29, pretrained=False, decoder_channels=16).eval()
    with torch.no_grad():
        out = net(torch.zeros(1, 1, 128, 128))
    assert net.stride == 4
    assert tuple(out.shape) == (1, 29, 32, 32)


def test_loss_ignores_zero_weight_landmarks() -> None:
    target = torch.rand(2, 3, 8, 8)
    pred = torch.rand(2, 3, 8, 8)
    weights = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    base = heatmap_loss(pred, target, weights)
    changed = pred.clone()
    changed[0, 1] += 5.0  # a masked landmark
    changed[1, 2] += 5.0  # another masked landmark
    assert torch.allclose(heatmap_loss(changed, target, weights), base)


def test_loss_is_zero_when_everything_is_masked() -> None:
    loss = heatmap_loss(torch.rand(1, 2, 4, 4), torch.rand(1, 2, 4, 4), torch.zeros(1, 2))
    assert float(loss) == 0.0


def test_gradients_reach_the_backbone() -> None:
    net = _net()
    out = net(torch.rand(2, 1, 64, 64))
    loss = heatmap_loss(out, torch.rand_like(out), torch.ones(2, 29))
    torch.autograd.backward(loss)
    grads = [p.grad for p in net.backbone.parameters() if p.grad is not None]
    assert any(float(g.abs().sum()) > 0 for g in grads)
