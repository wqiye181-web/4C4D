import argparse

import torch

from module import ReliableMotionAwareCoefficient


def _inputs(device, dtype=torch.float32):
    torch.manual_seed(123)
    count = 512
    opacity = torch.full((count, 1), 0.55, device=device, dtype=dtype)
    positions = torch.randn((count, 3), device=device, dtype=dtype)
    scales = torch.rand((count, 4), device=device, dtype=dtype) * 0.2 + 0.02
    motion = torch.rand((count, 4), device=device, dtype=dtype) * 0.4
    motion[:, 0] = 0.2
    return opacity, positions, scales, motion


def _grad_norm(parameter):
    if parameter.grad is None:
        return 0.0
    return float(torch.linalg.vector_norm(parameter.grad.float()))


def _module(device, residual, seed=17):
    torch.manual_seed(seed)
    model = ReliableMotionAwareCoefficient(
        hidden_dim=32,
        dropout_rate=0.1,
        use_rkd=True,
        uandf_warmup_from=0,
        uandf_warmup_iters=1,
        uandf_residual_motion_head=residual,
    ).to(device)
    model.eval()
    return model


def switch_compatibility_test(device):
    legacy = _module(device, residual=False, seed=31)
    explicit_legacy = _module(device, residual=False, seed=32)
    explicit_legacy.load_state_dict(legacy.state_dict(), strict=True)

    residual = _module(device, residual=True, seed=33)
    assert residual.base_trunk is not None
    assert "base_trunk.0.weight" in residual.state_dict()
    assert "base_trunk.0.weight" not in legacy.state_dict()
    opacity, positions, scales, motion = _inputs(device)
    confidence = torch.linspace(0.0, 1.0, 512, device=device)[:, None]

    with torch.no_grad():
        expected = legacy(opacity, positions, scales, motion, confidence=confidence)
        actual = explicit_legacy(
            opacity, positions, scales, motion, confidence=confidence
        )
    assert torch.equal(expected, actual)
    print("switch_compatibility_fp32: OK")


def residual_initialization_test(device):
    model = _module(device, residual=True)
    assert model.base_trunk is not None
    assert model.base_trunk[0].in_features == 8
    assert model.trunk[0].in_features == 12
    opacity, positions, scales, motion = _inputs(device)
    confidence = torch.linspace(0.0, 1.0, 512, device=device)[:, None]
    with torch.no_grad():
        output = model(opacity, positions, scales, motion, confidence=confidence)
        changed_motion = motion.clone()
        changed_motion[:, 1:] = torch.rand_like(changed_motion[:, 1:])
        changed_output = model(
            opacity,
            positions,
            scales,
            changed_motion,
            confidence=torch.zeros((512, 1), device=device),
        )
    base = model.last_branch_stats["tau_base"]
    residual_logits = model.last_branch_stats["motion_residual_logits"]
    assert torch.count_nonzero(residual_logits) == 0
    assert torch.allclose(output, base, rtol=0.0, atol=1e-7)
    with torch.no_grad():
        original_base = model(
            opacity,
            positions,
            scales,
            motion,
            confidence=torch.zeros((512, 1), device=device),
        )
    assert torch.equal(original_base, changed_output)
    print("residual_initialization_fp32: OK")


def gated_gradient_test(device):
    opacity, positions, scales, motion = _inputs(device)

    zero_confidence = _module(device, residual=True)
    output = zero_confidence(
        opacity,
        positions,
        scales,
        motion,
        confidence=torch.zeros((512, 1), device=device),
    )
    output.mean().backward()
    zero_stats = {
        "base": _grad_norm(zero_confidence.base_head.weight),
        "motion": _grad_norm(zero_confidence.motion_head.weight),
        "base_trunk": _grad_norm(zero_confidence.base_trunk[0].weight),
        "motion_trunk": _grad_norm(zero_confidence.trunk[0].weight),
    }
    assert zero_stats["base"] > 0
    assert zero_stats["base_trunk"] > 0
    assert zero_stats["motion_trunk"] == 0
    assert zero_stats["motion"] == 0

    full_confidence = _module(device, residual=True)
    output = full_confidence(
        opacity,
        positions,
        scales,
        motion,
        confidence=torch.ones((512, 1), device=device),
    )
    output.mean().backward()
    full_stats = {
        "base": _grad_norm(full_confidence.base_head.weight),
        "motion": _grad_norm(full_confidence.motion_head.weight),
        "base_trunk": _grad_norm(full_confidence.base_trunk[0].weight),
        "motion_trunk": _grad_norm(full_confidence.trunk[0].weight),
    }
    assert full_stats["base"] > 0
    assert full_stats["motion"] > 0
    assert full_stats["base_trunk"] > 0
    # A zero-initialized residual first learns its output matrix; the motion
    # trunk receives gradient from the next update onward.
    assert full_stats["motion_trunk"] == 0
    full_confidence.zero_grad(set_to_none=True)
    with torch.no_grad():
        full_confidence.motion_head.weight.normal_(mean=0.0, std=1e-3)
        full_confidence.motion_head.bias.fill_(1e-3)
    output = full_confidence(
        opacity,
        positions,
        scales,
        motion,
        confidence=torch.ones((512, 1), device=device),
    )
    output.mean().backward()
    assert _grad_norm(full_confidence.trunk[0].weight) > 0

    legacy = _module(device, residual=False)
    output = legacy(
        opacity,
        positions,
        scales,
        motion,
        confidence=torch.full((512, 1), 0.5, device=device),
    )
    output.mean().backward()
    assert _grad_norm(legacy.base_head.weight) > 0
    assert _grad_norm(legacy.motion_head.weight) > 0
    print(
        "gated_gradient_fp32: OK",
        "zero_confidence",
        zero_stats,
        "full_confidence",
        full_stats,
    )


def optimizer_finiteness_test(device):
    opacity, positions, scales, motion = _inputs(device)
    for weight_decay in (0.0, 1e-4):
        model = _module(device, residual=True)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=1e-5,
            eps=1e-15,
            weight_decay=weight_decay,
        )
        output = model(
            opacity,
            positions,
            scales,
            motion,
            confidence=torch.linspace(0.0, 1.0, 512, device=device)[:, None],
        )
        output.square().mean().backward()
        optimizer.step()
        for name, parameter in model.named_parameters():
            assert torch.isfinite(parameter).all(), name
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    print("optimizer_finiteness_fp32: OK")


def bfloat16_test(device):
    model = _module(device, residual=True).to(dtype=torch.bfloat16)
    opacity, positions, scales, motion = _inputs(device, dtype=torch.bfloat16)
    output = model(
        opacity,
        positions,
        scales,
        motion,
        confidence=torch.linspace(
            0.0, 1.0, 512, device=device, dtype=torch.bfloat16
        )[:, None],
    )
    output.square().mean().backward()
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all(), name
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    print("residual_head_bfloat16: OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    switch_compatibility_test(device)
    residual_initialization_test(device)
    gated_gradient_test(device)
    optimizer_finiteness_test(device)
    if device.type == "cpu" or torch.cuda.is_bf16_supported():
        bfloat16_test(device)
    print("all_uandf_residual_head_tests: OK")


if __name__ == "__main__":
    main()
