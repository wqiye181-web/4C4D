"""Round-trip test for inference checkpoints with UA-NDF state."""

import tempfile
from pathlib import Path

import torch

from module import MotionAwareCoefficient, ReliableMotionAwareCoefficient
from scene.gaussian_model import GaussianModel
from train import (
    capture_inference_checkpoint,
    save_inference_checkpoint,
    write_coefficient_diagnostics,
)


def _build_model(device, count=17, use_uandf=True):
    if use_uandf:
        coefficient = ReliableMotionAwareCoefficient(
            use_rkd=False,
            smooth_alpha=5.0,
            uandf_residual_motion_head=True,
            uandf_fp32_velocity_stats=True,
            uandf_confidence_mode="legacy",
        )
    else:
        coefficient = MotionAwareCoefficient(use_rkd=True, smooth_alpha=5.0)
    coefficient = coefficient.to(device)
    model = GaussianModel(
        3,
        gaussian_dim=4,
        time_duration=[0.0, 10.0],
        rot_4d=True,
        coefficient=coefficient,
    )
    model.active_sh_degree = 3
    model.active_sh_degree_t = 0
    model._xyz = torch.randn(count, 3, device=device, requires_grad=True)
    model._features_dc = torch.randn(count, 1, 3, device=device)
    model._features_rest = torch.randn(count, 15, 3, device=device)
    model._scaling = torch.randn(count, 3, device=device)
    model._rotation = torch.randn(count, 4, device=device)
    model._opacity = torch.randn(count, 1, device=device)
    model._t = torch.rand(count, 1, device=device)
    model._scaling_t = torch.randn(count, 1, device=device)
    model._rotation_r = torch.randn(count, 4, device=device)
    model.max_radii2D = torch.zeros(count, device=device)
    model.xyz_gradient_accum = torch.zeros(count, 1, device=device)
    model.t_gradient_accum = torch.zeros(count, 1, device=device)
    model.denom = torch.zeros(count, 1, device=device)
    model.env_map = torch.empty(0, device=device)
    model.spatial_lr_scale = 1.0
    model.optimizer = torch.optim.SGD([model._xyz], lr=0.0)
    if use_uandf:
        model._ensure_uandf_state(count)
        with torch.no_grad():
            rows = torch.arange(count, device=device, dtype=torch.float32)
            model._uandf_velocity_ema.copy_(rows[:, None] * 0.01)
            model._uandf_velocity_var.copy_(rows[:, None] * 0.001)
            model._uandf_photo_residual_ema.copy_(
                (rows[:, None] + 1.0) * 0.002
            )
            model._uandf_visibility_support.copy_(
                0.2 + rows[:, None] * 0.01
            )
            model._uandf_initialized.copy_(
                ((torch.arange(count, device=device) % 3) == 0)[:, None]
            )
    return model


def _assert_models_equal(source, restored):
    for name in (
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_scaling",
        "_rotation",
        "_opacity",
        "_t",
        "_scaling_t",
        "_rotation_r",
    ):
        assert torch.equal(
            getattr(source, name).cpu(), getattr(restored, name).cpu()
        ), name
    for name, value in source.coefficient.state_dict().items():
        assert torch.equal(
            value.cpu(), restored.coefficient.state_dict()[name].cpu()
        ), name
    for name in (
        "_uandf_velocity_ema",
        "_uandf_velocity_var",
        "_uandf_photo_residual_ema",
        "_uandf_visibility_support",
        "_uandf_initialized",
    ):
        assert torch.equal(
            getattr(source, name).cpu(), getattr(restored, name).cpu()
        ), name


def test_legacy_shape_unchanged(device):
    model = _build_model(device, use_uandf=False)
    payload = capture_inference_checkpoint(model)
    assert len(payload) == 21
    assert payload[20] is not None
    assert all(payload[index] is None for index in range(7, 13))
    print("legacy_shape_unchanged: OK")


def test_uandf_round_trip(device):
    source = _build_model(device, use_uandf=True)
    payload = capture_inference_checkpoint(source)
    assert len(payload) == 22
    assert payload[21] is not None
    assert set(payload[21]) == {
        "velocity_ema",
        "velocity_variance",
        "photo_residual_ema",
        "visibility_support",
        "initialized",
    }
    assert payload[21]["velocity_variance"].dtype == torch.float32
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pth"
        save_inference_checkpoint(source, 2500, str(path))
        loaded, iteration = torch.load(path, map_location="cpu")
    assert iteration == 2500
    assert len(loaded) == 22
    assert loaded[21] is not None
    restored = _build_model(device, use_uandf=True)
    restored.restore(loaded, training_args=None)
    assert restored._uandf_state_initialized
    assert restored._uandf_velocity_ema.dtype == torch.float32
    assert restored._uandf_velocity_var.dtype == torch.float32
    _assert_models_equal(source, restored)
    print("uandf_state_round_trip: OK")


def test_uandf_diagnostics(device):
    model = _build_model(device, use_uandf=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "diagnostics.jsonl"
        write_coefficient_diagnostics(model, 2500, str(path))
        line = path.read_text().strip()
    assert '"uandf_branches"' in line
    assert '"tau_base"' in line
    assert '"motion_residual_logits"' in line
    print("uandf_diagnostics: OK")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_legacy_shape_unchanged(device)
    test_uandf_round_trip(device)
    test_uandf_diagnostics(device)
    print("all_uandf_lightweight_checkpoint_tests: OK")


if __name__ == "__main__":
    main()
