import argparse
import json
import time

import torch

from utils.motion_utils import stable_ema_velocity_statistics


def state_memory(device, points):
    reports = {}
    specs = {
        "legacy_fp16": (
            ("mean", (points, 3), torch.float16),
            ("second_moment", (points, 3), torch.float16),
            ("photo", (points, 1), torch.float16),
            ("visibility", (points, 1), torch.float16),
            ("initialized", (points, 1), torch.bool),
        ),
        "fp32_variance": (
            ("mean", (points, 3), torch.float32),
            ("variance", (points, 3), torch.float32),
            ("photo", (points, 1), torch.float16),
            ("visibility", (points, 1), torch.float16),
            ("initialized", (points, 1), torch.bool),
        ),
        "fp32_separated": (
            ("mean", (points, 3), torch.float32),
            ("variance", (points, 3), torch.float32),
            ("previous", (points, 3), torch.float32),
            ("innovation", (points, 1), torch.float32),
            ("photo", (points, 1), torch.float16),
            ("visibility", (points, 1), torch.float16),
            ("initialized", (points, 1), torch.bool),
        ),
    }
    for name, tensors in specs.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        allocated = [
            torch.empty(shape, dtype=dtype, device=device)
            for _, shape, dtype in tensors
        ]
        reports[name] = torch.cuda.max_memory_allocated() / (1024 ** 2)
        del allocated
    torch.cuda.empty_cache()
    return reports


def update_timing(device, points, iterations):
    generator = torch.Generator().manual_seed(71)
    velocity = torch.randn(
        (points, 3), generator=generator
    ).to(device) * 0.01
    initialized = torch.ones((points, 1), dtype=torch.bool, device=device)
    reports = {}

    mean = torch.zeros((points, 3), device=device)
    second = torch.full((points, 3), 1e-4, device=device)
    started = time.perf_counter()
    for _ in range(iterations):
        mean = 0.9 * mean + 0.1 * velocity
        second = 0.9 * second + 0.1 * velocity.square()
        mean = torch.where(initialized, mean, velocity)
        second = torch.where(initialized, second, velocity.square())
    torch.cuda.synchronize()
    reports["legacy_fp32_math"] = time.perf_counter() - started

    mean = torch.zeros((points, 3), device=device)
    variance = torch.zeros((points, 3), device=device)
    previous = velocity.clone()
    innovation = torch.zeros((points, 1), device=device)
    started = time.perf_counter()
    for _ in range(iterations):
        mean, variance, innovation, _ = stable_ema_velocity_statistics(
            mean,
            variance,
            previous,
            innovation,
            velocity,
            initialized,
            0.9,
        )
        previous = velocity
    torch.cuda.synchronize()
    reports["stable_fp32"] = time.perf_counter() - started
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=300000)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    device = torch.device("cuda")
    report = {
        "points": args.points,
        "iterations": args.iterations,
        "state_peak_mib_by_isolated_allocation": state_memory(
            device, args.points
        ),
        "seconds": update_timing(
            device, args.points, args.iterations
        ),
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated()
        / (1024 ** 2),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
