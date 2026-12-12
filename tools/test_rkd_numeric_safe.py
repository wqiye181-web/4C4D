#!/usr/bin/env python3
"""Numerical tests for the opt-in RKD safety path."""
import argparse
import json
import math
import os
import tempfile

import torch

from module import MotionAwareCoefficient
from scene.gaussian_model import GaussianModel
from train import capture_inference_checkpoint, write_coefficient_diagnostics
from utils.motion_utils import rigid_motion_descriptors


def assert_finite(name, value):
    if value is None or not torch.isfinite(value).all():
        raise AssertionError(f"{name} contains non-finite values")


def run_descriptor(points, velocity, **kwargs):
    p = points.clone().requires_grad_(True)
    v = velocity.clone().requires_grad_(True)
    out = rigid_motion_descriptors(p, v, numeric_safe=True, **kwargs)
    assert_finite("descriptor output", out)
    return p, v, out


def grad_for_descriptor(points, velocity, column):
    p, v, out = run_descriptor(points, velocity)
    out[:, column].mean().backward()
    assert_finite("point gradient", p.grad)
    assert_finite("velocity gradient", v.grad)
    return float(p.grad.norm()), float(v.grad.norm())


def descriptor_tests(device):
    torch.manual_seed(7)
    points = torch.randn((768, 3), device=device)
    zero = torch.zeros_like(points)

    for column, name in ((0, "speed"), (2, "nonrigid D")):
        p, v, out = run_descriptor(points, zero)
        out[:, column].mean().backward()
        assert_finite(f"zero-velocity {name} output", out)
        assert_finite(f"zero-velocity {name} point gradient", p.grad)
        assert_finite(f"zero-velocity {name} velocity gradient", v.grad)

    for scale in (1e-8, 1e-6, 1e-4, 1e-2):
        velocity = torch.full_like(points, scale)
        for column, name in ((0, "speed"), (2, "nonrigid D")):
            point_grad, velocity_grad = grad_for_descriptor(
                points, velocity, column
            )
            if not math.isfinite(point_grad) or not math.isfinite(velocity_grad):
                raise AssertionError(f"{name} non-finite gradient at scale {scale}")

    translation = torch.tensor([0.7, -0.2, 0.1], device=device)
    translated = rigid_motion_descriptors(
        points, translation[None].expand_as(points), numeric_safe=True
    )
    if translated[:, 2].max() >= 1e-3:
        raise AssertionError(f"pure translation D too large: {translated[:, 2].max()}")

    omega = torch.tensor([0.3, -0.4, 0.8], device=device)
    rotational_velocity = torch.cross(
        omega[None].expand_as(points), points, dim=-1
    )
    rotated = rigid_motion_descriptors(
        points, rotational_velocity, numeric_safe=True
    )
    if rotated[:, 2].max() >= 2e-2:
        raise AssertionError(f"pure rotation D too large: {rotated[:, 2].max()}")

    nonrigid_velocity = torch.randn_like(points)
    nonrigid = rigid_motion_descriptors(
        points, nonrigid_velocity, numeric_safe=True
    )
    if nonrigid[:, 2].mean() <= translated[:, 2].mean() + 0.1:
        raise AssertionError("non-rigid D is not separated from translation")

    # Degenerate geometry must use the safe fallback rather than enter solve
    # with a singular or non-finite Hessian.
    degenerate = torch.zeros((256, 3), device=device)
    p, v, out = run_descriptor(degenerate, torch.zeros_like(degenerate))
    out[:, 2].mean().backward()
    assert_finite("degenerate point gradient", p.grad)
    assert_finite("degenerate velocity gradient", v.grad)


def precision_tests(device):
    # The descriptor itself uses float32 in training.  The coefficient MLP is
    # exercised through its actual autocast path on CUDA, and through a CPU
    # FP32 path for comparison.
    torch.manual_seed(11)
    count = 256
    opacity = torch.rand((count, 1), device=device) * 0.8 + 0.1
    positions = torch.randn((count, 3), device=device)
    scales = torch.rand((count, 4), device=device) + 0.1
    motion = torch.rand((count, 4), device=device) * 0.2
    motion[:, 0] = 0.3

    coefficient = MotionAwareCoefficient(
        use_rkd=True, rkd_numeric_safe=True
    ).to(device)
    coefficient.train()
    output = coefficient(opacity, positions, scales, motion)
    assert_finite("coefficient output", output)
    output.mean().backward()
    for name, parameter in coefficient.named_parameters():
        assert_finite(f"coefficient gradient {name}", parameter.grad)
    coefficient.zero_grad(set_to_none=True)

    fp32_output_coefficient = MotionAwareCoefficient(
        use_rkd=True, rkd_numeric_safe=True, rkd_output_fp32=True
    ).to(device)
    fp32_output_coefficient.eval()
    final_linear_input_dtype = {}

    def record_final_linear_dtype(module, layer_inputs):
        final_linear_input_dtype["value"] = layer_inputs[0].dtype

    hook = fp32_output_coefficient.net[-2].register_forward_pre_hook(
        record_final_linear_dtype
    )
    fp32_output = fp32_output_coefficient(opacity, positions, scales, motion)
    hook.remove()
    assert_finite("FP32 output-path coefficient output", fp32_output)
    if device.type == "cuda":
        assert final_linear_input_dtype["value"] == torch.float32
    assert fp32_output.dtype == torch.float32

    # CPU FP32 path verifies that the safety changes are not dependent on
    # autocast.
    cpu_coefficient = MotionAwareCoefficient(
        use_rkd=True, rkd_numeric_safe=True
    ).cpu()
    cpu_output = cpu_coefficient(
        opacity.cpu(), positions.cpu(), scales.cpu(), motion.cpu()
    )
    assert_finite("CPU FP32 coefficient output", cpu_output)
    cpu_output.mean().backward()
    for name, parameter in cpu_coefficient.named_parameters():
        assert_finite(f"CPU FP32 coefficient gradient {name}", parameter.grad)


def finite_state_test(device):
    model = GaussianModel(
        3,
        gaussian_dim=4,
        time_duration=[0.0, 10.0],
        rot_4d=True,
        coefficient=MotionAwareCoefficient(
            use_rkd=True, rkd_numeric_safe=True
        ).to(device),
    )
    count = 8
    model._xyz = torch.nn.Parameter(torch.zeros((count, 3), device=device))
    model._features_dc = torch.nn.Parameter(torch.zeros((count, 1, 3), device=device))
    model._features_rest = torch.nn.Parameter(torch.zeros((count, 47, 3), device=device))
    model._scaling = torch.nn.Parameter(torch.zeros((count, 3), device=device))
    model._rotation = torch.nn.Parameter(torch.zeros((count, 4), device=device))
    model._opacity = torch.nn.Parameter(torch.zeros((count, 1), device=device))
    model._t = torch.nn.Parameter(torch.zeros((count, 1), device=device))
    model._scaling_t = torch.nn.Parameter(torch.zeros((count, 1), device=device))
    model._rotation_r = torch.nn.Parameter(torch.zeros((count, 4), device=device))
    model.max_radii2D = torch.zeros((count,), device=device)
    model.xyz_gradient_accum = torch.zeros((count, 1), device=device)
    model.t_gradient_accum = torch.zeros((count, 1), device=device)
    model.denom = torch.ones((count, 1), device=device)
    model.optimizer = torch.optim.Adam([model._xyz])
    model._xyz.grad = torch.ones_like(model._xyz)
    model.optimizer.step()
    inference_state = capture_inference_checkpoint(model)
    if any(inference_state[index] is not None for index in range(7, 13)):
        raise AssertionError("inference checkpoint retained transient training state")
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as stream:
        diagnostics_path = stream.name
    try:
        write_coefficient_diagnostics(model, 2500, diagnostics_path)
        with open(diagnostics_path) as stream:
            diagnostics = json.loads(stream.readline())
        if diagnostics["nonfinite_parameter_elements"] != 0:
            raise AssertionError("diagnostics reported non-finite parameters")
        if diagnostics["nonfinite_gradient_elements"] != 0:
            raise AssertionError("diagnostics reported non-finite gradients")
    finally:
        os.unlink(diagnostics_path)
    report = model.finite_state_report(include_optimizer=True, include_gradients=True)
    if not report["ok"]:
        raise AssertionError(f"unexpected non-finite state: {report['failures']}")
    model._xyz.data[0, 0] = float("nan")
    report = model.finite_state_report(include_optimizer=False, include_gradients=False)
    if report["ok"]:
        raise AssertionError("finite_state_report failed to detect NaN")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    descriptor_tests(device)
    precision_tests(device)
    finite_state_test(device)
    print("rkd_numeric_safe_tests: OK")


if __name__ == "__main__":
    main()
