import unittest

import torch

import utils.motion_utils as motion_utils


def _rotated_spd(condition, seed):
    generator = torch.Generator().manual_seed(seed)
    random_matrix = torch.randn((3, 3), generator=generator)
    rotation, _ = torch.linalg.qr(random_matrix)
    diagonal = torch.tensor(
        [1.0, condition ** 0.5, condition], dtype=torch.float32
    )
    matrix = rotation @ torch.diag(diagonal) @ rotation.transpose(0, 1)
    return 0.5 * (matrix + matrix.transpose(0, 1))


class RkdConditionGuardTests(unittest.TestCase):
    def test_near_threshold_spd_matrices_keep_original_classification(self):
        targets = [
            5e5,
            9e5,
            1.1e6,
            1e7,
            5e7,
            9.5e7,
            9.9e7,
            1.01e8,
            5e8,
        ]
        matrices = []
        for seed in range(8):
            torch.manual_seed(seed)
            targets.extend(
                torch.exp(
                    torch.empty(8, dtype=torch.float32).uniform_(
                        torch.log(torch.tensor(1e5)),
                        torch.log(torch.tensor(5e8)),
                    )
                ).tolist()
            )
        for index, target in enumerate(targets):
            matrices.append(_rotated_spd(target, 1000 + index))
        hessian = torch.stack(matrices)

        reference = torch.linalg.cond(hessian)
        guarded = motion_utils._condition_number_with_fallback(hessian)

        torch.testing.assert_close(
            guarded > 1e8, reference > 1e8, rtol=0.0, atol=0.0
        )
        fallback_rows = torch.isfinite(guarded) & (guarded > 1e6)
        if bool(fallback_rows.any()):
            torch.testing.assert_close(
                guarded[fallback_rows],
                reference[fallback_rows],
                rtol=1e-5,
                atol=1e-3,
            )

    def test_nonfinite_matrices_fall_back_without_changing_classification(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        matrices = []
        for bad_value in (float("nan"), float("inf"), -float("inf")):
            matrix = torch.eye(3, dtype=torch.float32, device=device)
            matrix[0, 0] = bad_value
            matrices.append(matrix)
        hessian = torch.stack(matrices)

        if device.type == "cpu":
            # CPU SVD raises on non-finite input; the fast path must delegate
            # to the exact same torch.linalg.cond fallback and raise alike.
            for matrix in hessian:
                original_error = None
                guarded_error = None
                try:
                    torch.linalg.cond(matrix[None])
                except Exception as exc:
                    original_error = type(exc)
                try:
                    motion_utils._condition_number_with_fallback(matrix[None])
                except Exception as exc:
                    guarded_error = type(exc)
                self.assertEqual(guarded_error, original_error)
            return

        reference = torch.linalg.cond(hessian)
        guarded = motion_utils._condition_number_with_fallback(hessian)

        torch.testing.assert_close(
            torch.isfinite(guarded),
            torch.isfinite(reference),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            guarded > 1e8,
            reference > 1e8,
            rtol=0.0,
            atol=0.0,
        )

    def test_outputs_and_query_gradients_match_original_implementation(self):
        for seed in (0, 1, 7, 42):
            for coordinate_scale in (1.0, 1e3):
                torch.manual_seed(seed)
                base_points = torch.randn(48, 3) * coordinate_scale
                base_velocities = torch.randn(48, 3) * 0.05
                knn = motion_utils.voxel_knn_indices(
                    base_points,
                    k=8,
                    resolution=8,
                    window=8,
                    query_chunk=16,
                )

                def run(use_legacy_condition):
                    points = base_points.clone().requires_grad_(True)
                    velocities = base_velocities.clone().requires_grad_(True)
                    original_helper = (
                        motion_utils._condition_number_with_fallback
                    )
                    try:
                        if use_legacy_condition:
                            motion_utils._condition_number_with_fallback = (
                                lambda value: torch.linalg.cond(value)
                            )
                        output = motion_utils.rigid_motion_descriptors(
                            points,
                            velocities,
                            k=8,
                            resolution=8,
                            window=8,
                            query_chunk=16,
                            knn_indices=knn,
                            regularization=1e-4,
                            numeric_safe=True,
                            condition_max=1e8,
                        )
                    finally:
                        motion_utils._condition_number_with_fallback = (
                            original_helper
                        )
                    weights = torch.tensor(
                        [1.0, 0.3, 1.7], dtype=output.dtype
                    )
                    point_grad, velocity_grad = torch.autograd.grad(
                        (output * weights).sum(),
                        (points, velocities),
                    )
                    return (
                        output.detach(),
                        point_grad.detach(),
                        velocity_grad.detach(),
                    )

                reference = run(True)
                guarded = run(False)
                for expected, actual in zip(reference, guarded):
                    self.assertTrue(
                        torch.equal(expected, actual),
                        msg=(
                            f"seed={seed}, scale={coordinate_scale}, "
                            f"max diff={(expected - actual).abs().max().item()}"
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
