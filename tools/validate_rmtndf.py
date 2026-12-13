import argparse
import torch

from module import MotionAwareCoefficient, ReliableMotionAwareCoefficient
from scene.gaussian_model import GaussianModel
from utils.motion_utils import rigid_motion_descriptors


def assert_finite(name, value):
    if not torch.isfinite(value).all():
        raise AssertionError(f"{name} contains non-finite values")


def descriptor_tests(device):
    torch.manual_seed(7)
    points = torch.randn((1024, 3), device=device)

    translation = torch.tensor([0.7, -0.2, 0.1], device=device)
    velocities = translation[None].expand_as(points)
    translated = rigid_motion_descriptors(points, velocities, k=8)
    assert translated[:, 2].max() < 1e-3, translated[:, 2].max().item()
    assert translated[:, 1].max() < 1e-3, translated[:, 1].max().item()
    assert torch.allclose(
        translated[:, 0], translated[:, 0].mean().expand_as(translated[:, 0]), atol=1e-3
    )

    omega = torch.tensor([0.3, -0.4, 0.8], device=device)
    rotational_velocity = torch.cross(
        omega[None].expand_as(points), points, dim=-1
    )
    rotated = rigid_motion_descriptors(points, rotational_velocity, k=8)
    assert rotated[:, 2].max() < 2e-2, rotated[:, 2].max().item()
    assert rotated[:, 1].mean() > 0

    nonrigid_velocity = torch.randn_like(points)
    nonrigid = rigid_motion_descriptors(points, nonrigid_velocity, k=8)
    assert nonrigid[:, 2].mean() > translated[:, 2].mean()
    assert nonrigid[:, 2].max() <= 1.0

    grad_points = points.clone().requires_grad_(True)
    grad_velocity = nonrigid_velocity.clone().requires_grad_(True)
    descriptor = rigid_motion_descriptors(grad_points, grad_velocity, k=8)
    loss = descriptor[:, 0].mean() + descriptor[:, 2].mean()
    loss.backward()
    assert grad_points.grad is not None and grad_points.grad.abs().sum() > 0
    assert grad_velocity.grad is not None and grad_velocity.grad.abs().sum() > 0
    assert_finite("position gradient", grad_points.grad)
    assert_finite("velocity gradient", grad_velocity.grad)
    print("descriptor_tests: OK")


def module_switch_tests(device):
    torch.manual_seed(11)
    count = 256
    opacity = torch.full((count, 1), 0.4, device=device, requires_grad=True)
    positions = torch.randn((count, 3), device=device, requires_grad=True)
    scales = torch.rand((count, 4), device=device, requires_grad=True) + 0.1

    configs = [
        ("V1", MotionAwareCoefficient, False, False),
        ("V2", MotionAwareCoefficient, True, False),
        ("V3", ReliableMotionAwareCoefficient, False, True),
        ("V4", ReliableMotionAwareCoefficient, True, True),
    ]
    for name, cls, use_rkd, use_uandf in configs:
        kwargs = dict(use_rkd=use_rkd, smooth_dt=1.0 / 30.0)
        if use_uandf:
            kwargs.update(
                uandf_warmup_from=0,
                uandf_warmup_iters=1,
                uncertainty_ema=0.9,
            )
        coefficient = cls(**kwargs).to(device)
        motion = torch.rand(
            (count, 4 if use_rkd else 3), device=device
        ) * 0.2
        motion[:, 0] = 0.3
        confidence = (
            torch.rand((count, 1), device=device) * 0.8 + 0.2
            if use_uandf
            else None
        )
        forward_kwargs = {}
        if use_uandf:
            forward_kwargs["confidence"] = confidence
        output = coefficient(
            opacity,
            positions,
            scales,
            motion,
            motion_scale=1.0,
            **forward_kwargs,
        )
        assert output.shape == (count, 1)
        assert output.min() >= 0 and output.max() <= 1
        output.mean().backward(retain_graph=True)
        assert all(
            parameter.grad is not None for parameter in coefficient.parameters()
        ), name
        coefficient.zero_grad(set_to_none=True)

    residual = ReliableMotionAwareCoefficient(
        use_rkd=True,
        uandf_warmup_from=0,
        uandf_warmup_iters=1,
        uandf_residual_motion_head=True,
    ).to(device)
    residual_motion = torch.rand((count, 4), device=device) * 0.2
    residual_output = residual(
        opacity,
        positions,
        scales,
        residual_motion,
        confidence=torch.zeros((count, 1), device=device),
    )
    assert torch.equal(
        residual_output, residual.last_branch_stats["tau_base"]
    )
    residual_output.mean().backward()
    assert residual.base_head.weight.grad.abs().sum() > 0
    assert torch.count_nonzero(residual.motion_head.weight.grad) == 0
    print("module_switch_tests: OK")


def state_sync_tests(device):
    coefficient = ReliableMotionAwareCoefficient(
        use_rkd=True,
        uandf_warmup_from=0,
        uandf_warmup_iters=1,
    )
    coefficient.photo_residual_init = 0.01
    coefficient.visibility_support_init = 0.75
    gaussians = GaussianModel(
        3, gaussian_dim=4, time_duration=[0.0, 10.0], rot_4d=True,
        coefficient=coefficient,
    )
    gaussians._xyz = torch.nn.Parameter(
        torch.randn((8, 3), device=device, requires_grad=True)
    )
    gaussians._ensure_uandf_state(8)
    gaussians._uandf_initialized.fill_(True)
    gaussians._uandf_photo_residual_ema.fill_(0.2)

    gaussians._xyz = torch.nn.Parameter(
        torch.randn((12, 3), device=device, requires_grad=True)
    )
    parents = torch.tensor([0, 1, 2, 3], device=device)
    gaussians._extend_uandf_state(parents)
    assert gaussians._uandf_photo_residual_ema.shape[0] == 12
    assert torch.allclose(
        gaussians._uandf_photo_residual_ema[8:],
        torch.full((4, 1), 0.2, device=device, dtype=torch.float16),
    )
    keep = torch.ones(12, dtype=torch.bool, device=device)
    keep[1:4] = False
    gaussians._prune_uandf_state(keep)
    assert gaussians._uandf_photo_residual_ema.shape[0] == 9

    fake_v1 = tuple(range(21))
    assert len(gaussians._append_uandf_state(fake_v1)) == 22
    gaussians.coefficient = MotionAwareCoefficient(use_rkd=False)
    assert len(gaussians._append_uandf_state(fake_v1)) == 21
    print("state_sync_tests: OK")


def memory_test(device, points):
    torch.cuda.reset_peak_memory_stats()
    xyz = torch.randn((points, 3), device=device)
    velocity = torch.randn_like(xyz) * 0.05
    output = rigid_motion_descriptors(xyz, velocity, k=8, query_chunk=8192)
    assert_finite("memory test output", output)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"memory_test: points={points} peak_allocated_mib={peak:.1f}")
    if peak >= 4096:
        raise AssertionError("RKD descriptor test exceeded 4 GiB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-points", type=int, default=300000)
    args = parser.parse_args()
    device = torch.device(args.device)
    descriptor_tests(device)
    module_switch_tests(device)
    state_sync_tests(device)
    if device.type == "cuda":
        memory_test(device, args.memory_points)
    print("all_rmtndf_tests: OK")


if __name__ == "__main__":
    main()
