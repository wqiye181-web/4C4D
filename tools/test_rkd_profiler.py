import argparse
import json
import math
import tempfile

import torch

from utils.motion_utils import (
    rigid_motion_descriptors,
    robust_voxel_knn_indices,
)
from utils.rkd_profiler import RKDKNNProfiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(53)
    points = torch.randn((8192, 3), device=device)
    velocity = torch.randn_like(points) * 0.01
    query = torch.arange(points.shape[0], device=device)

    reference = robust_voxel_knn_indices(
        points,
        k=8,
        resolution=256,
        radius=1,
        query_indices=query,
    )

    with tempfile.NamedTemporaryFile(suffix=".json") as temporary:
        profiler = RKDKNNProfiler(
            max_iterations=1,
            output_path=temporary.name,
        )
        assert profiler.begin(
            iteration=1,
            n_total=points.shape[0],
            n_active=points.shape[0],
            num_queries=query.numel(),
            k=8,
            knn_mode="robust_cells",
        )
        assert not profiler.should_profile(1)
        profiler.record_start("total_knn")
        profiled = robust_voxel_knn_indices(
            points,
            k=8,
            resolution=256,
            radius=1,
            query_indices=query,
            profiler=profiler,
        )
        profiler.record_end("total_knn")
        _ = rigid_motion_descriptors(
            points,
            velocity,
            k=8,
            knn_indices=profiled,
            profiler=profiler,
        )
        profiler.finish()
        assert torch.equal(reference, profiled)
        assert not profiler.should_profile(2)
        with open(temporary.name) as stream:
            report = json.load(stream)

    assert report["completed_iterations"] == 1
    record = report["records"][0]
    assert record["N_total"] == points.shape[0]
    assert record["M"] == query.numel()
    assert record["K"] == 8
    for value in record["stage_ms"].values():
        assert math.isfinite(value) and value >= 0.0
    for value in record["stage_peak_allocated_mib"].values():
        assert math.isfinite(value) and value >= 0.0
    assert record["cache_hit_rate"] == "N/A"
    assert record["exact_fallback_queries"] >= 0
    assert 0.0 <= record["exact_fallback_fraction"] <= 1.0
    assert report["stage_summary"]["total_knn"]["p50_ms"] >= 0.0

    axis = torch.linspace(0.0, 1.0, 16, device=device)
    dense_points = torch.stack(
        torch.meshgrid(axis, axis, axis, indexing="ij"),
        dim=-1,
    ).reshape(-1, 3).contiguous()
    dense_profiler = RKDKNNProfiler(max_iterations=1)
    assert dense_profiler.begin(
        iteration=2,
        n_total=dense_points.shape[0],
        n_active=dense_points.shape[0],
        num_queries=dense_points.shape[0],
        k=8,
        knn_mode="robust_cells",
    )
    dense_profiler.record_start("total_knn")
    _ = robust_voxel_knn_indices(
        dense_points,
        k=8,
        resolution=16,
        radius=1,
        query_chunk=8192,
        candidate_block=4096,
        profiler=dense_profiler,
    )
    dense_profiler.record_end("total_knn")
    dense_profiler.finish()
    dense_record = dense_profiler.iterations[0]
    assert dense_record["counts"]["incomplete_queries"] == 0
    assert dense_record["counts"]["duplicate_queries"] == 0
    assert dense_record["exact_fallback_queries"] == 0
    print("rkd_profiler_test: OK")
    print(json.dumps(report["stage_summary"], indent=2))


if __name__ == "__main__":
    main()
