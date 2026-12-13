import argparse
import json
import math
import os
import time

import numpy as np
import torch

from utils.motion_utils import robust_voxel_knn_indices
from utils.rkd_profiler import RKDKNNProfiler


STAGES = (
    "grid_build",
    "neighbor_gather",
    "distance_topk",
    "exact_fallback",
    "total_knn",
)


def rotation_4d(left, right):
    left = left / left.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    right = right / right.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a, b, c, d = left.unbind(-1)
    p, q, r, s = right.unbind(-1)
    matrix_left = torch.stack(
        (a, -b, -c, -d, b, a, -d, c, c, d, a, -b, d, -c, b, a),
        dim=-1,
    ).reshape(-1, 4, 4)
    matrix_right = torch.stack(
        (p, q, r, s, -q, p, -s, r, -r, s, p, -q, -s, -r, q, p),
        dim=-1,
    ).reshape(-1, 4, 4)
    return (matrix_left @ matrix_right).flip(1, 2)


def load_motion_state(checkpoint, timestamp, device):
    model_args, iteration = torch.load(
        checkpoint,
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    model_args = list(model_args)
    xyz = model_args[1].detach().to(device)
    time = model_args[14].detach().to(device)
    scaling = torch.cat(
        (model_args[4], model_args[15]), dim=1
    ).detach().to(device).exp()
    rotation_left = model_args[5].detach().to(device)
    rotation_right = model_args[16].detach().to(device)
    velocity = torch.empty_like(xyz)
    covariance_time = torch.empty_like(time)
    for start in range(0, xyz.shape[0], 100000):
        end = min(start + 100000, xyz.shape[0])
        rotation = rotation_4d(
            rotation_left[start:end], rotation_right[start:end]
        )
        linear = rotation @ torch.diag_embed(scaling[start:end])
        covariance = linear @ linear.transpose(1, 2)
        covariance_time[start:end] = covariance[:, 3:4, 3]
        velocity[start:end] = covariance[:, :3, 3] / covariance[
            :, 3:4, 3
        ].clamp_min(1e-8)
    current_xyz = xyz + velocity * (timestamp - time)
    temporal_weight = torch.exp(
        -0.5 * (time - timestamp).square()
        / covariance_time.clamp_min(1e-8)
    )
    finite = (
        torch.isfinite(current_xyz).all(dim=1)
        & torch.isfinite(velocity).all(dim=1)
        & torch.isfinite(temporal_weight).all(dim=1)
    )
    active = finite & temporal_weight[:, 0].gt(0.05)
    return {
        "all_points": current_xyz[finite].contiguous(),
        "active_points": current_xyz[active].contiguous(),
        "active_indices": torch.where(active)[0],
        "n_total": int(finite.sum()),
        "n_active": int(active.sum()),
        "checkpoint_iteration": int(iteration),
    }


def percentile(values, quantile):
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * float(quantile)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize(values):
    values = [float(value) for value in values]
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": percentile(values, 0.5),
        "p90_ms": percentile(values, 0.9),
        "min_ms": min(values),
        "max_ms": max(values),
    }


@torch.no_grad()
def exact_knn(points, queries, k, query_chunk=16):
    exact_points = points.double()
    result = torch.empty(
        (queries.numel(), k),
        dtype=torch.long,
        device=points.device,
    )
    for start in range(0, queries.numel(), query_chunk):
        end = min(start + query_chunk, queries.numel())
        current = queries[start:end]
        distance = torch.cdist(
            exact_points[current], exact_points
        ).square()
        result[start:end] = torch.topk(
            distance, k=k, dim=1, largest=False, sorted=True
        ).indices
    return result


def jaccard_statistics(expected, actual):
    expected_cpu = expected.detach().cpu().tolist()
    actual_cpu = actual.detach().cpu().tolist()
    overlaps = [
        len(set(first) & set(second)) / len(first)
        for first, second in zip(expected_cpu, actual_cpu)
    ]
    return {
        "mean": float(np.mean(overlaps)),
        "p10": float(np.quantile(overlaps, 0.1)),
        "exact_match_fraction": float(
            np.mean(np.asarray(overlaps) == 1.0)
        ),
        "below_0_99_fraction": float(
            np.mean(np.asarray(overlaps) < 0.99)
        ),
    }


def run_once(
    points,
    queries,
    n_total,
    n_active,
    resolution,
    radius,
    k,
    query_chunk,
    candidate_block,
):
    profiler = RKDKNNProfiler(
        max_iterations=1,
        collect_candidate_counts=True,
    )
    profiler.begin(
        1,
        n_total,
        n_active,
        queries.numel(),
        k,
        "robust_cells",
    )
    profiler.record_start("total_knn")
    neighbors = robust_voxel_knn_indices(
        points,
        k=k,
        resolution=resolution,
        radius=radius,
        query_chunk=query_chunk,
        candidate_block=candidate_block,
        query_indices=queries,
        profiler=profiler,
    )
    profiler.record_end("total_knn")
    profiler.finish()
    if len(profiler.iterations) != 1:
        raise RuntimeError("profiler did not produce one complete record")
    return neighbors, profiler.iterations[0]


def write_json(path, payload):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as stream:
        json.dump(payload, stream, indent=2)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timestamp", type=float, default=5.0)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument(
        "--query-domain",
        choices=("global", "active"),
        default="global",
    )
    parser.add_argument("--query-count", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--query-chunk", type=int, default=8192)
    parser.add_argument("--candidate-block", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--exact-query-chunk", type=int, default=16)
    parser.add_argument("--resolutions", default="32,64,128,256")
    parser.add_argument("--radii", default="1,2,3")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    state = load_motion_state(args.checkpoint, args.timestamp, device)
    if args.query_domain == "active":
        points = state["active_points"]
        query_manifest = "first 4096 of torch.randperm(N_active, seed)"
    else:
        points = state["all_points"]
        query_manifest = "first 4096 of torch.randperm(N_finite, seed)"
    count = min(args.query_count, points.shape[0])
    generator = torch.Generator().manual_seed(args.seed)
    queries = torch.randperm(
        points.shape[0], generator=generator
    )[:count].to(device)

    with torch.no_grad():
        exact = exact_knn(
            points,
            queries,
            args.k,
            query_chunk=args.exact_query_chunk,
        )
    torch.cuda.synchronize()

    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_iteration": state["checkpoint_iteration"],
        "timestamp": args.timestamp,
        "device": str(device),
        "query_domain": args.query_domain,
        "query_manifest": query_manifest,
        "query_count": int(queries.numel()),
        "N_total": state["n_total"],
        "N_act": state["n_active"],
        "M": int(queries.numel()),
        "K": args.k,
        "knn_mode": "robust_cells",
        "search_reference_points": int(points.shape[0]),
        "fixed_parameters": {
            "query_chunk": args.query_chunk,
            "candidate_block": args.candidate_block,
            "robust_quantile": 0.001,
            "include_self": True,
        },
        "configs": [],
    }
    write_json(args.output, report)

    configurations = [
        (resolution, radius)
        for resolution in (
            int(value) for value in args.resolutions.split(",") if value
        )
        for radius in (int(value) for value in args.radii.split(",") if value)
    ]
    for resolution, radius in configurations:
        for _ in range(max(0, args.warmup)):
            _ = robust_voxel_knn_indices(
                points,
                k=args.k,
                resolution=resolution,
                radius=radius,
                query_chunk=args.query_chunk,
                candidate_block=args.candidate_block,
                query_indices=queries,
            )
        torch.cuda.synchronize()
        records = []
        neighbors = None
        wall_seconds = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            started = time.perf_counter()
            neighbors, record = run_once(
                points,
                queries,
                state["n_total"],
                state["n_active"],
                resolution,
                radius,
                args.k,
                args.query_chunk,
                args.candidate_block,
            )
            torch.cuda.synchronize()
            wall_seconds.append(time.perf_counter() - started)
            records.append(record)

        stage_statistics = {
            stage: summarize(record["stage_ms"][stage] for record in records)
            for stage in STAGES
        }
        stage_peak = {
            stage: max(
                record["stage_peak_allocated_mib"].get(stage, 0.0)
                for record in records
            )
            for stage in STAGES
        }
        candidate_values = [
            record["candidate_count"] for record in records
        ]
        fallback_fractions = [
            record["exact_fallback_fraction"] for record in records
        ]
        incomplete_fractions = [
            record["counts"].get("incomplete_queries", 0) / queries.numel()
            for record in records
        ]
        duplicate_fractions = [
            record["counts"].get("duplicate_queries", 0) / queries.numel()
            for record in records
        ]
        config = {
            "resolution": resolution,
            "radius": radius,
            "stage_ms": stage_statistics,
            "wall_ms": summarize(value * 1000 for value in wall_seconds),
            "peak_allocated_mib": stage_peak,
            "knn_peak_allocated_mib": max(
                record["knn_peak_allocated_mib"] for record in records
            ),
            "fallback_fraction_mean": float(np.mean(fallback_fractions)),
            "incomplete_fraction_mean": float(
                np.mean(incomplete_fractions)
            ),
            "duplicate_fraction_mean": float(
                np.mean(duplicate_fractions)
            ),
            "candidate_count": {
                key: float(np.mean([value[key] for value in candidate_values]))
                for key in (
                    "mean",
                    "p50",
                    "p90",
                    "p99",
                    "min",
                    "max",
                    "zero_fraction",
                    "below_k_fraction",
                )
            },
            "jaccard_at_k": jaccard_statistics(exact, neighbors),
            "search_reference_points": records[0]["counts"].get(
                "knn_reference_points", 0
            ),
            "records": records,
        }
        report["configs"].append(config)
        write_json(args.output, report)
        print(
            json.dumps(
                {
                    "resolution": resolution,
                    "radius": radius,
                    "fallback_fraction": config[
                        "fallback_fraction_mean"
                    ],
                    "jaccard": config["jaccard_at_k"]["mean"],
                    "total_knn_ms": config["stage_ms"]["total_knn"][
                        "mean_ms"
                    ],
                    "candidate_p50": config["candidate_count"]["p50"],
                    "peak_mib": config["knn_peak_allocated_mib"],
                }
            ),
            flush=True,
        )
    if not all(
        math.isfinite(value)
        for config in report["configs"]
        for stage in config["stage_ms"].values()
        for value in stage.values()
    ):
        raise RuntimeError("non-finite timing found")


if __name__ == "__main__":
    main()
