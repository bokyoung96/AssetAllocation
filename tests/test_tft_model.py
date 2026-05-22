import torch

from assetallocation.model.tft_model import TFTRegressionConfig, TFTRegressor, resolve_torch_device


def test_resolve_torch_device_auto_returns_mps_or_cpu() -> None:
    device = resolve_torch_device("auto")

    assert device.type in {"mps", "cpu"}


def test_tft_regressor_forward_shape() -> None:
    cfg = TFTRegressionConfig(
        observed_size=4,
        known_size=3,
        horizon=2,
        d_model=16,
        nhead=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
    )
    model = TFTRegressor(cfg)
    out = model(
        observed=torch.randn(5, 6, 4),
        known_past=torch.randn(5, 6, 3),
        known_future=torch.randn(5, 2, 3),
    )

    assert tuple(out.prediction.shape) == (5,)
    assert tuple(out.past_weights.shape) == (5, 6, 7)
    assert tuple(out.future_weights.shape) == (5, 2, 3)
    assert tuple(out.attention.shape) == (5, 2, 6)


def test_tft_regressor_can_optimize_one_step() -> None:
    cfg = TFTRegressionConfig(
        observed_size=4,
        known_size=3,
        horizon=2,
        d_model=16,
        nhead=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
    )
    model = TFTRegressor(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    target = torch.randn(5)

    before = model(
        observed=torch.randn(5, 6, 4),
        known_past=torch.randn(5, 6, 3),
        known_future=torch.randn(5, 2, 3),
    ).prediction
    loss = torch.nn.functional.mse_loss(before, target)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
