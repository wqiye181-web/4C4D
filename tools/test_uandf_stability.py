import argparse
import math

import torch

from module import ReliableMotionAwareCoefficient
from scene import GaussianModel
from utils.motion_utils import (
    separated_motion_reliability,
    stable_ema_velocity_statistics,
)


def simulate_stream(
    velocities, initial_mean, initial_variance, ema=0.9
):
    mean = initial_mean.clone()
    variance = initial_variance.clone()
    previous = velocities[0].clone()
    innovation = torch.zeros(
        (velocities.shape[1], 1), device=velocities.device
    )
    initialized = torch.zeros(
        (velocities.shape[1], 1),
        dtype=torch.bool,
        device=velocities.device,
    )
    for velocity in velocities:
        mean, variance, innovation, _ = stable_ema_velocity_statistics(
            mean,
            variance,
            previous,
            innovation,
            velocity,
            initialized,
            ema,
        )
        previous = velocity
        initialized.fill_(True)
    return mean, variance, innovation


def statistics_and_confidence_tests(device):
    generator = torch.Generator().manual_seed(41)
    count = 64
    steps = 400
    sigma = 0.01
    stationary_clean = torch.zeros(
        (steps, count, 3), device=device
    )
    stationary = torch.randn(
        (steps, count, 3), generator=generator
    ).to(device) * sigma
    low_speed = (
        torch.tensor([0.005, 0.0, 0.0], device=device)[None, None]
        + torch.randn(
            (steps, count, 3), generator=generator
        ).to(device)
        * sigma
    )
    moving = (
        torch.tensor([0.1, 0.0, 0.0], device=device)[None, None]
        + torch.randn(
            (steps, count, 3), generator=generator
        ).to(device)
        * sigma
    )
    smooth = torch.stack(
        [
            0.1
            * torch.sin(
                torch.tensor(
                    0.05 * step, device=device, dtype=torch.float32
                )
            )
            + torch.randn(
                (count, 3), generator=generator
            ).to(device)
            * 0.001
            for step in range(steps)
        ]
    )

    zero_mean = torch.zeros((count, 3), device=device)
    zero_var = torch.zeros((count, 3), device=device)
    results = {}
    for name, stream in (
        ("stationary_clean", stationary_clean),
        ("stationary_noise", stationary),
        ("low_speed_noise", low_speed),
        ("constant_motion_noise", moving),
        ("smooth_motion_noise", smooth),
    ):
        mean, variance, innovation = simulate_stream(
            stream, zero_mean, zero_var
        )
        reliability = separated_motion_reliability(
            mean,
            innovation,
            speed_floor=1e-3,
            gamma=1.0,
        )
        results[name] = {
            "mean_speed": float(
                torch.linalg.norm(mean, dim=1).mean()
            ),
            "variance": float(variance.mean()),
            "innovation": float(innovation.mean()),
            "reliability": float(reliability.mean()),
            "negative_variance": int((variance < 0).sum()),
        }

    assert results["stationary_noise"]["negative_variance"] == 0
    assert results["stationary_clean"]["reliability"] > 0.999
    assert abs(
        results["stationary_noise"]["variance"] / (sigma ** 2) - 1.0
    ) < 0.25
    assert (
        results["constant_motion_noise"]["reliability"]
        > results["stationary_noise"]["reliability"] + 0.5
    )
    assert (
        results["constant_motion_noise"]["reliability"]
        > results["low_speed_noise"]["reliability"] + 0.5
    )
    assert (
        results["smooth_motion_noise"]["reliability"]
        > results["stationary_noise"]["reliability"] + 0.5
    )
    print("statistics_and_confidence: OK", results)


def state_sync_tests(device):
    for mode, fp32 in (
        ("legacy", False),
        ("legacy", True),
        ("separated_motion", False),
    ):
        coefficient = ReliableMotionAwareCoefficient(
            use_rkd=True,
            uandf_warmup_from=0,
            uandf_warmup_iters=1,
            uandf_fp32_velocity_stats=fp32,
            uandf_confidence_mode=mode,
            uandf_residual_motion_head=True,
        )
        coefficient.photo_residual_init = 0.01
        coefficient.visibility_support_init = 0.75
        gaussians = GaussianModel(
            3,
            gaussian_dim=4,
            time_duration=[0.0, 10.0],
            rot_4d=True,
            coefficient=coefficient,
        )
        gaussians._xyz = torch.nn.Parameter(
            torch.randn((8, 3), device=device, requires_grad=True)
        )
        gaussians._ensure_uandf_state(8)
        state = gaussians._append_uandf_state(tuple(range(21)))[-1]
        assert "velocity_ema" in state
        if fp32 or mode == "separated_motion":
            assert state["velocity_ema"].dtype == torch.float32
            assert "velocity_variance" in state
        else:
            assert state["velocity_ema"].dtype == torch.float16
            assert "velocity_ema_sq" in state
        if mode == "separated_motion":
            assert "velocity_prev" in state
            assert "velocity_innovation_ema" in state

        gaussians._xyz = torch.nn.Parameter(
            torch.randn((12, 3), device=device, requires_grad=True)
        )
        gaussians._extend_uandf_state(
            torch.tensor([0, 1, 2, 3], device=device)
        )
        extended_state = gaussians._append_uandf_state(
            tuple(range(21))
        )[-1]
        for value in extended_state.values():
            if torch.is_tensor(value):
                assert value.shape[0] == 12

        keep = torch.ones(12, dtype=torch.bool, device=device)
        keep[1:4] = False
        gaussians._prune_uandf_state(keep)
        pruned_state = gaussians._append_uandf_state(
            tuple(range(21))
        )[-1]
        for value in pruned_state.values():
            if torch.is_tensor(value):
                assert value.shape[0] == 9
    print("state_sync_modes: OK")


def confidence_separation_tests(device):
    coefficient = ReliableMotionAwareCoefficient(
        use_rkd=True,
        uandf_warmup_from=0,
        uandf_warmup_iters=1,
        uandf_confidence_mode="separated_motion",
    )
    coefficient.photo_residual_init = 0.01
    coefficient.visibility_support_init = 0.75
    gaussians = GaussianModel(
        3,
        gaussian_dim=4,
        time_duration=[0.0, 10.0],
        rot_4d=True,
        coefficient=coefficient,
    )
    gaussians._xyz = torch.nn.Parameter(
        torch.randn((3, 3), device=device, requires_grad=True)
    )
    gaussians._ensure_uandf_state(3)
    indices = torch.arange(3, device=device)
    gaussians._uandf_initialized.fill_(True)

    gaussians._uandf_velocity_ema[indices] = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        device=device,
    )
    gaussians._uandf_velocity_innovation_ema[indices] = torch.tensor(
        [[0.0], [1e-4], [1e-4]],
        device=device,
    )
    gaussians._uandf_visibility_support[indices] = torch.tensor(
        [[0.0], [1.0], [0.0]],
        device=device,
        dtype=gaussians._uandf_visibility_support.dtype,
    )
    confidence, factors = gaussians.get_uandf_confidence(indices, 1)
    assert confidence[0] > 0.999
    assert confidence[1] < 0.001
    assert confidence[2] > 0.9
    assert torch.equal(confidence, factors["motion_reliability"])
    assert not torch.equal(confidence, factors["visibility"])
    print("confidence_separation: OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    statistics_and_confidence_tests(device)
    state_sync_tests(device)
    confidence_separation_tests(device)
    print("all_uandf_stability_tests: OK")


if __name__ == "__main__":
    main()
