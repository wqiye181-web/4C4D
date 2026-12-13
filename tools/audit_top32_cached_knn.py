import argparse
import collections
import json
import math
import os
import random
import time

import numpy as np
import torch

from utils.motion_utils import robust_voxel_knn_indices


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


def load_motion_arrays(checkpoint, device):
    model_args, iteration = torch.load(
        checkpoint,
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    model_args = list(model_args)
    xyz = model_args[1].detach().to(device)
    center_time = model_args[14].detach().to(device)
    scaling = torch.cat(
        (model_args[4], model_args[15]), dim=1
    ).detach().to(device).exp()
    rotation_left = model_args[5].detach().to(device)
    rotation_right = model_args[16].detach().to(device)
    velocity = torch.empty_like(xyz)
    covariance_time = torch.empty_like(center_time)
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
    finite = (
        torch.isfinite(xyz).all(dim=1)
        & torch.isfinite(center_time).all(dim=1)
        & torch.isfinite(velocity).all(dim=1)
        & torch.isfinite(covariance_time).all(dim=1)
    )
    return {
        "xyz": xyz[finite].contiguous(),
        "time": center_time[finite].contiguous(),
        "velocity": velocity[finite].contiguous(),
        "covariance_time": covariance_time[finite].clamp_min(1e-8),
        "iteration": int(iteration),
    }


@torch.no_grad()
def timestamp_state(motion, timestamp):
    delta = timestamp - motion["time"]
    points_all = motion["xyz"] + motion["velocity"] * delta
    temporal_weight = torch.exp(
        -0.5 * delta.square() / motion["covariance_time"]
    )
    active_mask = temporal_weight[:, 0] > 0.05
    active_indices = torch.where(active_mask)[0]
    return {
        "timestamp": float(timestamp),
        "points": points_all[active_indices].contiguous(),
        "active_indices": active_indices,
        "active_mask": active_mask,
    }


@torch.no_grad()
def exact_topk(reference, query_positions, k, query_chunk=16):
    reference64 = reference.double()
    query64 = query_positions.double()
    result = torch.empty(
        (query64.shape[0], k),
        dtype=torch.long,
        device=reference.device,
    )
    for start in range(0, query64.shape[0], query_chunk):
        end = min(start + query_chunk, query64.shape[0])
        current = query64[start:end]
        distance = torch.cdist(current, reference64).square()
        result[start:end] = torch.topk(
            distance, k=k, dim=1, largest=False, sorted=True
        ).indices
    return result


def percentile(values, quantile):
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize(values):
    values = [float(value) for value in values]
    return {
        "mean": float(np.mean(values)),
        "p50": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "min": min(values),
        "max": max(values),
    }


def jaccard_overlap(expected, actual, k):
    expected = expected.detach().cpu().tolist()
    actual = actual.detach().cpu().tolist()
    return np.asarray(
        [
            len(set(first) & set(second)) / float(k)
            for first, second in zip(expected, actual)
        ]
    )


def timestamp_sequence(
    iterations,
    batch_size,
    frame_count,
    camera_count,
    seed,
    start_iteration,
):
    dataset_size = frame_count * camera_count
    batch_count = dataset_size // batch_size
    first_epoch = start_iteration // batch_count
    final_epoch = (start_iteration + iterations + batch_count - 1) // batch_count
    sequence = []
    current_iteration = first_epoch * batch_count
    generator = torch.Generator(device="cpu")
    for epoch in range(first_epoch, final_epoch + 1):
        generator.manual_seed(seed + epoch)
        permutation = torch.randperm(dataset_size, generator=generator).tolist()
        for start in range(0, dataset_size, batch_size):
            current_iteration += 1
            batch = permutation[start:start + batch_size]
            timestamps = [
                (item % frame_count) / ((frame_count - 1.0) / 10.0)
                for item in batch
            ]
            if current_iteration > start_iteration:
                sequence.append(timestamps)
            if len(sequence) >= iterations:
                return sequence
    return sequence


def view_key_sequence(
    iterations,
    batch_size,
    dataset_size,
    seed,
    start_iteration,
):
    batch_count = dataset_size // batch_size
    first_epoch = start_iteration // batch_count
    final_epoch = (start_iteration + iterations + batch_count - 1) // batch_count
    sequence = []
    current_iteration = first_epoch * batch_count
    generator = torch.Generator(device="cpu")
    for epoch in range(first_epoch, final_epoch + 1):
        generator.manual_seed(seed + epoch)
        permutation = torch.randperm(dataset_size, generator=generator).tolist()
        for start in range(0, dataset_size, batch_size):
            current_iteration += 1
            batch = permutation[start:start + batch_size]
            if current_iteration > start_iteration:
                sequence.append(batch)
            if len(sequence) >= iterations:
                return sequence
    return sequence


def simulate_lru(sequence, capacity, invalidate_every=None, start_iteration=0):
    cache = collections.OrderedDict()
    hits = 0
    misses = 0
    invalidations = 0
    within_batch_hits = 0
    per_step = []
    for offset, timestamps in enumerate(sequence):
        iteration = start_iteration + offset + 1
        step_hits = 0
        step_seen = set()
        for timestamp in timestamps:
            key = round(float(timestamp), 6)
            if key in step_seen:
                within_batch_hits += 1
            step_seen.add(key)
            if key in cache:
                hits += 1
                step_hits += 1
                cache.move_to_end(key)
            else:
                misses += 1
                cache[key] = True
                if len(cache) > capacity:
                    cache.popitem(last=False)
        per_step.append(step_hits / float(len(timestamps)))
        if (
            invalidate_every is not None
            and iteration % invalidate_every == 0
        ):
            cache.clear()
            invalidations += 1
    accesses = hits + misses
    return {
        "capacity": capacity,
        "accesses": accesses,
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / float(accesses),
        "miss_rate": misses / float(accesses),
        "iteration_hit_rate": float(np.mean(per_step)),
        "invalidations": invalidations,
        "within_batch_hits": within_batch_hits,
        "unique_timestamps": len(
            {round(t, 6) for batch in sequence for t in batch}
        ),
    }


def certified_top8(
    snapshot_points,
    snapshot_candidates,
    bound_radius,
    current_points,
    current_query_rows,
    current_active_mask,
    new_active_mask=None,
):
    candidate_indices = snapshot_candidates
    active_count = current_points.shape[0]
    query_current = current_points[current_query_rows]
    query_snapshot = snapshot_points[current_query_rows]
    candidate_current = current_points[candidate_indices]

    candidate_valid = current_active_mask[candidate_indices]
    current_distance = torch.linalg.vector_norm(
        candidate_current.double() - query_current.double()[:, None, :],
        dim=-1,
    )
    current_distance = current_distance.masked_fill(
        ~candidate_valid, float("inf")
    )
    top_distance, top_location = torch.topk(
        current_distance, k=8, dim=-1, largest=False, sorted=True
    )
    cached_top8 = candidate_indices.gather(1, top_location)
    d8 = top_distance[:, -1]

    displacement = torch.linalg.vector_norm(
        current_points[: snapshot_points.shape[0]].double()
        - snapshot_points.double(),
        dim=1,
    )
    delta_query = displacement[current_query_rows]
    delta_max = displacement.max()

    scale = torch.maximum(
        torch.maximum(d8.abs(), bound_radius.abs()),
        torch.maximum(delta_query.abs(), delta_max.expand_as(d8).abs()),
    )
    margin = 32.0 * torch.finfo(torch.float64).eps * scale + 1e-12
    bound = bound_radius - delta_query - delta_max - margin
    conditions = torch.isfinite(d8) & (d8 < bound)

    d_new = torch.full_like(d8, float("inf"))
    if new_active_mask is not None and bool(new_active_mask.any()):
        new_positions = current_points[new_active_mask].double()
        for start in range(0, query_current.shape[0], 1024):
            end = min(start + 1024, query_current.shape[0])
            distance = torch.cdist(
                query_current[start:end].double(), new_positions
            )
            d_new[start:end] = distance.min(dim=1).values
        conditions &= d8 < d_new

    return {
        "indices": cached_top8,
        "certified": conditions,
        "cached_d8": d8,
        "bound": bound,
        "delta_max": delta_max,
        "delta_query": delta_query,
        "new_min_distance": d_new,
    }


def robust_snapshot_cost(
    points,
    k,
    repeats,
    device,
    resolution=64,
    radius=1,
):
    times = []
    peak_mib = 0.0
    result = None
    for _ in range(max(0, repeats - 1)):
        result = robust_voxel_knn_indices(
            points,
            k=k,
            resolution=resolution,
            radius=radius,
            query_chunk=8192,
            candidate_block=4096,
        )
    torch.cuda.synchronize(device)
    baseline_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = robust_voxel_knn_indices(
            points,
            k=k,
            resolution=64,
            radius=1,
            query_chunk=8192,
            candidate_block=4096,
        )
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - started) * 1000.0)
        peak_mib = max(
            peak_mib,
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            - baseline_mib,
        )
    return result, summarize(times), peak_mib


@torch.no_grad()
def robust_query_cost(
    points,
    query_indices,
    k,
    repeats,
    device,
    resolution=64,
    radius=1,
):
    result = None
    for _ in range(max(0, repeats - 1)):
        result = robust_voxel_knn_indices(
            points,
            k=k,
            resolution=resolution,
            radius=radius,
            query_chunk=8192,
            candidate_block=4096,
            query_indices=query_indices,
        )
    torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = robust_voxel_knn_indices(
            points,
            k=k,
            resolution=resolution,
            radius=radius,
            query_chunk=8192,
            candidate_block=4096,
            query_indices=query_indices,
        )
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return result, summarize(times)


@torch.no_grad()
def benchmark_cache_hit(
    snapshot_points,
    candidates,
    bound_radius,
    query_rows,
    repeats,
    device,
):
    current_active = torch.ones(
        snapshot_points.shape[0], dtype=torch.bool, device=device
    )
    result = None
    for _ in range(max(0, repeats - 1)):
        result = certified_top8(
            snapshot_points,
            candidates,
            bound_radius,
            snapshot_points,
            query_rows,
            current_active,
        )
    torch.cuda.synchronize(device)
    baseline_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
    times = []
    peak_mib = 0.0
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = certified_top8(
            snapshot_points,
            candidates,
            bound_radius,
            snapshot_points,
            query_rows,
            current_active,
        )
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        peak_mib = max(
            peak_mib,
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            - baseline_mib,
        )
    return result, summarize(times), peak_mib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--query-count", type=int, default=64)
    parser.add_argument("--builder-query-count", type=int, default=1024)
    parser.add_argument("--perf-query-count", type=int, default=4096)
    parser.add_argument("--timestamp-count", type=int, default=8)
    parser.add_argument("--simulated-iterations", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--frame-count", type=int, default=300)
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift-sigma", type=float, default=1e-5)
    parser.add_argument("--aging-checkpoints", default="0,1,10,50,100,250,500,1000")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--builder-resolution", type=int, default=64)
    parser.add_argument("--builder-radius", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    motion = load_motion_arrays(args.checkpoint, device)
    timestamps = [
        (index * (args.frame_count - 1.0) / args.frame_count)
        / ((args.frame_count - 1.0) / 10.0)
        for index in range(args.timestamp_count)
    ]
    if args.timestamp_count > 1:
        timestamps = [
            index * 10.0 / (args.timestamp_count - 1)
            for index in range(args.timestamp_count)
        ]
        timestamps[-1] = min(
            timestamps[-1], (args.frame_count - 1.0) / 30.0
        )

    sequence = timestamp_sequence(
        args.simulated_iterations,
        args.batch_size,
        args.frame_count,
        args.camera_count,
        args.seed,
        15000,
    )
    early_sequence = timestamp_sequence(
        args.simulated_iterations,
        args.batch_size,
        args.frame_count,
        args.camera_count,
        args.seed,
        500,
    )
    lru_results = []
    capacities = (4, 8, 16, 32, 64, 128, 256, 300)
    for capacity in capacities:
        lru_results.append(
            {
                "phase": "stable_15000_plus",
                **simulate_lru(
                    sequence,
                    capacity,
                    invalidate_every=None,
                    start_iteration=15000,
                ),
            }
        )
        lru_results.append(
            {
                "phase": "densify_500_plus",
                **simulate_lru(
                    early_sequence,
                    capacity,
                    invalidate_every=100,
                    start_iteration=500,
                ),
            }
        )
    view_sequence = view_key_sequence(
        args.simulated_iterations,
        args.batch_size,
        args.frame_count * args.camera_count,
        args.seed,
        15000,
    )
    view_lru_results = []
    for capacity in (16, 32, 64, 128, 256, 512, 1024, 1200):
        view_lru_results.append(
            simulate_lru(
                view_sequence,
                capacity,
                invalidate_every=None,
                start_iteration=15000,
            )
        )

    aging_points = sorted(
        {int(value) for value in args.aging_checkpoints.split(",")}
    )
    representative = []
    cold_costs = []
    robust_builder_recall = None
    cache_hit_benchmark = None
    baseline_knn_benchmark = None
    direct_k32_query_benchmark = None
    for timestamp_index, timestamp in enumerate(timestamps):
        state = timestamp_state(motion, timestamp)
        n_active = state["points"].shape[0]
        count = min(args.query_count, n_active)
        generator = torch.Generator().manual_seed(
            args.seed + int(round(timestamp * 1e6))
        )
        query_rows = torch.randperm(
            n_active, generator=generator
        )[:count].to(device)
        query_positions = state["points"][query_rows]
        exact32 = exact_topk(state["points"], query_positions, 32)
        exact32_distance = torch.linalg.vector_norm(
            state["points"][exact32].double()
            - query_positions.double()[:, None, :],
            dim=-1,
        )
        bound_radius = exact32_distance[:, -1]

        if timestamp_index == 0:
            robust_candidates, cold_timing, cold_peak = robust_snapshot_cost(
                state["points"],
                32,
                max(1, args.warmup),
                device,
                resolution=args.builder_resolution,
                radius=args.builder_radius,
            )
            builder_count = min(args.builder_query_count, n_active)
            builder_rows = torch.randperm(
                n_active,
                generator=torch.Generator().manual_seed(args.seed + 9001),
            )[:builder_count].to(device)
            builder_exact32 = exact_topk(
                state["points"], state["points"][builder_rows], 32
            )
            robust_query32 = robust_candidates[builder_rows]
            exact_recall = jaccard_overlap(
                builder_exact32, robust_query32, 32
            )
            superset = torch.stack(
                [
                    torch.isin(builder_exact32[row], robust_query32[row])
                    .all()
                    .reshape(())
                    for row in range(builder_exact32.shape[0])
                ]
            )
            robust_builder_recall = {
                "queries": int(builder_count),
                "knn_jaccard32_mean": float(exact_recall.mean()),
                "knn_jaccard32_p10": float(np.quantile(exact_recall, 0.1)),
                "exact_top8_recall_mean": float(
                    torch.stack(
                        [
                            torch.isin(
                                builder_exact32[row, :8],
                                robust_query32[row],
                            )
                            .float()
                            .mean()
                            for row in range(builder_exact32.shape[0])
                        ]
                    ).mean()
                ),
                "exact_top32_superset_fraction": float(
                    superset.float().mean()
                ),
            }
            robust_distance = torch.linalg.vector_norm(
                state["points"][robust_query32].double()
                - state["points"][builder_rows].double()[:, None, :],
                dim=-1,
            )
            robust_bound = robust_distance[:, -1]
            robust_validation = []
            robust_drift = torch.zeros_like(state["points"])
            previous_age = 0
            for age in (0, 10, 100, 500, 1000):
                increments = max(0, age - previous_age)
                if increments:
                    robust_drift.add_(
                        torch.randn(
                            robust_drift.shape,
                            dtype=robust_drift.dtype,
                            device=device,
                        )
                        * (args.drift_sigma * math.sqrt(float(increments)))
                    )
                    previous_age = age
                robust_current = state["points"] + robust_drift
                robust_result = certified_top8(
                    state["points"],
                    robust_query32,
                    robust_bound,
                    robust_current,
                    builder_rows,
                    torch.ones(
                        robust_current.shape[0],
                        dtype=torch.bool,
                        device=device,
                    ),
                )
                exact_current = exact_topk(
                    robust_current, robust_current[builder_rows], 8
                )
                overlap = jaccard_overlap(
                    exact_current, robust_result["indices"], 8
                )
                certified = robust_result["certified"].cpu().numpy()
                false_certified = certified & (overlap < 1.0)
                robust_validation.append(
                    {
                        "age_iterations": age,
                        "certified_fraction": float(certified.mean()),
                        "certified_exact_match_fraction": (
                            float((overlap[certified] == 1.0).mean())
                            if certified.any()
                            else 1.0
                        ),
                        "false_certified_count": int(false_certified.sum()),
                        "false_certified_fraction": float(
                            false_certified.mean()
                        ),
                    }
                )
            robust_builder_recall["certification_with_builder"] = (
                robust_validation
            )
            cold_costs.append(
                {
                    "timestamp": timestamp,
                    "N_act": int(n_active),
                    "timing_ms": cold_timing,
                    "peak_allocated_mib": float(cold_peak),
                }
            )
            perf_count = min(args.perf_query_count, n_active)
            perf_rows = torch.randperm(
                n_active,
                generator=torch.Generator().manual_seed(args.seed + 9101),
            )[:perf_count].to(device)
            perf_exact32 = exact_topk(
                state["points"], state["points"][perf_rows], 32
            )
            perf_distance = torch.linalg.vector_norm(
                state["points"][perf_exact32].double()
                - state["points"][perf_rows].double()[:, None, :],
                dim=-1,
            )
            perf_result, hit_timing, hit_peak = benchmark_cache_hit(
                state["points"],
                perf_exact32,
                perf_distance[:, -1],
                perf_rows,
                max(3, args.warmup + 2),
                device,
            )
            expected_perf = perf_exact32[:, :8]
            perf_overlap = jaccard_overlap(
                expected_perf, perf_result["indices"], 8
            )
            cache_hit_benchmark = {
                "query_count": int(perf_count),
                "timing_ms": hit_timing,
                "peak_allocated_mib": float(hit_peak),
                "certified_fraction": float(
                    perf_result["certified"].double().mean()
                ),
                "exact_match_fraction": float(
                    (perf_overlap == 1.0).mean()
                ),
                "mean_jaccard": float(perf_overlap.mean()),
            }
            _, baseline_knn_timing = robust_query_cost(
                state["points"],
                perf_rows,
                8,
                max(3, args.warmup + 2),
                device,
                resolution=args.builder_resolution,
                radius=args.builder_radius,
            )
            baseline_knn_benchmark = {
                "query_count": int(perf_count),
                "timing_ms": baseline_knn_timing,
            }
            _, direct_k32_timing = robust_query_cost(
                state["points"],
                perf_rows,
                32,
                max(3, args.warmup + 2),
                device,
            )
            direct_k32_query_benchmark = {
                "query_count": int(perf_count),
                "timing_ms": direct_k32_timing,
            }
        snapshot_points = state["points"].clone()
        drift = torch.zeros_like(state["points"])
        validation = {
            "timestamp": timestamp,
            "N_act": int(n_active),
            "queries": int(count),
            "aging": [],
        }
        previous_checkpoint = 0
        for aging in aging_points:
            increments = max(0, aging - previous_checkpoint)
            if increments:
                drift.add_(
                    torch.randn(
                        drift.shape,
                        dtype=drift.dtype,
                        device=device,
                    )
                    * (args.drift_sigma * math.sqrt(float(increments)))
                )
                previous_checkpoint = aging
            current_points = state["points"] + drift
            result = certified_top8(
                snapshot_points,
                exact32,
                bound_radius,
                current_points,
                query_rows,
                torch.ones(
                    current_points.shape[0],
                    dtype=torch.bool,
                    device=device,
                ),
            )
            expected = exact_topk(current_points, current_points[query_rows], 8)
            certified = result["certified"]
            certified_rows = torch.where(certified)[0]
            if certified_rows.numel():
                overlap = jaccard_overlap(
                    expected[certified_rows],
                    result["indices"][certified_rows],
                    8,
                )
            else:
                overlap = np.empty(0, dtype=np.float64)
            validation["aging"].append(
                {
                    "age_iterations": aging,
                    "certified": int(certified.sum()),
                    "certified_fraction": float(certified.double().mean()),
                    "exact_match_fraction": (
                        float((overlap == 1.0).mean())
                        if overlap.size
                        else 1.0
                    ),
                    "mean_jaccard": (
                        float(overlap.mean()) if overlap.size else 1.0
                    ),
                    "min_jaccard": (
                        float(overlap.min()) if overlap.size else 1.0
                    ),
                }
            )
        representative.append(validation)

    stress_state = timestamp_state(motion, timestamps[0])
    stress_query_count = min(args.query_count, stress_state["points"].shape[0])
    stress_rows = torch.arange(stress_query_count, device=device)
    stress_query_positions = stress_state["points"][stress_rows]
    stress_exact32 = exact_topk(
        stress_state["points"], stress_query_positions, 32
    )
    stress_distance = torch.linalg.vector_norm(
        stress_state["points"][stress_exact32].double()
        - stress_query_positions.double()[:, None, :],
        dim=-1,
    )
    stress_bound = stress_distance[:, -1]
    inactive_indices = torch.where(~stress_state["active_mask"])[0]
    new_active_results = []
    for new_count in (1, 8, 64, 256):
        selected = torch.randperm(
            inactive_indices.numel(),
            generator=torch.Generator().manual_seed(args.seed + new_count),
        )[:new_count].to(device)
        new_global = inactive_indices[selected]
        delta = timestamps[0] - motion["time"][new_global]
        new_points = (
            motion["xyz"][new_global]
            + motion["velocity"][new_global] * delta
        )
        current_points = torch.cat(
            (stress_state["points"], new_points), dim=0
        )
        current_active = torch.ones(
            current_points.shape[0], dtype=torch.bool, device=device
        )
        new_active = torch.zeros_like(current_active)
        new_active[-new_count:] = True
        result = certified_top8(
            stress_state["points"],
            stress_exact32,
            stress_bound,
            current_points,
            stress_rows,
            current_active,
            new_active,
        )
        exact_current = exact_topk(
            current_points, current_points[stress_rows], 8
        )
        certified_rows = torch.where(result["certified"])[0]
        if certified_rows.numel():
            overlap = jaccard_overlap(
                exact_current[certified_rows],
                result["indices"][certified_rows],
                8,
            )
        else:
            overlap = np.empty(0, dtype=np.float64)
        new_active_results.append(
            {
                "new_active_count": new_count,
                "certified_fraction": float(
                    result["certified"].double().mean()
                ),
                "exact_match_fraction": (
                    float((overlap == 1.0).mean())
                    if overlap.size
                    else 1.0
                ),
                "mean_jaccard": (
                    float(overlap.mean()) if overlap.size else 1.0
                ),
            }
        )

    snapshot_state = timestamp_state(motion, timestamps[0])
    n_snap = int(snapshot_state["points"].shape[0])
    slot_bytes = (
        motion["xyz"].shape[0]
        + 4 * motion["xyz"].shape[0]
        + 8 * n_snap
        + 3 * 4 * n_snap
        + 32 * 4 * n_snap
        + 4 * n_snap
    )
    optimized_slot_bytes = (
        (motion["xyz"].shape[0] + 7) // 8
        + 4 * n_snap
        + 12 * n_snap
        + 32 * 4 * n_snap
        + 4 * n_snap
    )
    lru_memory = {
        str(capacity): capacity * slot_bytes / (1024 ** 2)
        for capacity in capacities
    }
    optimized_lru_memory = {
        str(capacity): capacity * optimized_slot_bytes / (1024 ** 2)
        for capacity in capacities
    }
    aged_certification = np.asarray(
        [
            entry["aging"][-1]["certified_fraction"]
            for entry in representative
        ],
        dtype=np.float64,
    )
    cost_model = []
    if cold_costs and cache_hit_benchmark and baseline_knn_benchmark:
        cold_ms = cold_costs[0]["timing_ms"]["mean"]
        hit_ms = cache_hit_benchmark["timing_ms"]["mean"]
        fallback_ms = baseline_knn_benchmark["timing_ms"]["mean"]
        for result in lru_results:
            if result["phase"] != "stable_15000_plus":
                continue
            accesses = result["accesses"]
            fallback_fraction = 1.0 - float(aged_certification.mean())
            estimated_ms = (
                result["misses"] * cold_ms
                + result["hits"]
                * (hit_ms + fallback_fraction * fallback_ms)
            ) / accesses
            cost_model.append(
                {
                    "capacity": result["capacity"],
                    "cache_hit_rate": result["hit_rate"],
                    "cold_build_ms": cold_ms,
                    "cache_hit_ms": hit_ms,
                    "direct_k8_ms": fallback_ms,
                    "age_1000_certified_fraction": float(
                        aged_certification.mean()
                    ),
                    "estimated_mean_ms_per_access": estimated_ms,
                    "slot_memory_mib": lru_memory[str(result["capacity"])],
                }
            )
    payload = {
        "checkpoint": args.checkpoint,
        "checkpoint_iteration": motion["iteration"],
        "N_total": int(motion["xyz"].shape[0]),
        "representative_timestamps": timestamps,
        "simulation": {
            "iterations": args.simulated_iterations,
            "batch_size": args.batch_size,
            "frame_count": args.frame_count,
            "camera_count": args.camera_count,
            "seed": args.seed,
            "sampling_emulation": (
                "shuffle=True without replacement per 300-iteration epoch; "
                "a deterministic epoch RNG replaces the consumed global RNG"
            ),
            "lru": lru_results,
            "view_key_lru": view_lru_results,
        },
        "builder_configuration": {
            "mode": "robust_cells",
            "resolution": args.builder_resolution,
            "radius": args.builder_radius,
            "K": 32,
        },
        "cold_build": cold_costs,
        "robust32_snapshot_quality": robust_builder_recall,
        "cache_hit_benchmark": cache_hit_benchmark,
        "baseline_k8_benchmark": baseline_knn_benchmark,
        "direct_k32_query_benchmark": direct_k32_query_benchmark,
        "drift_sigma_per_iteration": args.drift_sigma,
        "certification_validation": representative,
        "new_active_stress": new_active_results,
        "cost_model": cost_model,
        "estimated_slot_memory_mib": float(slot_bytes / (1024 ** 2)),
        "estimated_lru_memory_mib": lru_memory,
        "optimized_slot_memory_mib": float(
            optimized_slot_bytes / (1024 ** 2)
        ),
        "optimized_lru_memory_mib": optimized_lru_memory,
    }
    directory = os.path.dirname(args.output)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(args.output, "w") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
