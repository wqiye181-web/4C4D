import argparse
import json
import time

import numpy as np
import torch

from audit_top32_cached_knn import (
    exact_topk,
    jaccard_overlap,
    load_motion_arrays,
    summarize,
    timestamp_state,
)
from pointops2.functions.pointops import knnquery


@torch.no_grad()
def pointops_knn(points, k):
    query = points.unsqueeze(0).contiguous()
    source = points.unsqueeze(0).contiguous()
    query_offset = torch.tensor(
        [points.shape[0]], dtype=torch.int32, device=points.device
    )
    source_offset = query_offset
    indices, distances = knnquery(
        int(k), source, query, source_offset, query_offset
    )
    return indices.long().reshape(points.shape[0], k), distances.reshape(
        points.shape[0], k
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--timestamp", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--query-count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    motion = load_motion_arrays(args.checkpoint, device)
    state = timestamp_state(motion, args.timestamp)
    points = state["points"]
    _ = pointops_knn(points, args.k)
    torch.cuda.synchronize(device)
    times = []
    peak_mib = 0.0
    indices = None
    baseline_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
    for _ in range(args.repeats):
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        indices, _ = pointops_knn(points, args.k)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0)
        peak_mib = max(
            peak_mib,
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            - baseline_mib,
        )

    query_count = min(args.query_count, points.shape[0])
    query_rows = torch.randperm(
        points.shape[0],
        generator=torch.Generator().manual_seed(args.seed),
    )[:query_count].to(device)
    exact = exact_topk(points, points[query_rows], args.k)
    overlap = jaccard_overlap(exact, indices[query_rows], args.k)
    payload = {
        "checkpoint": args.checkpoint,
        "timestamp": args.timestamp,
        "N_act": int(points.shape[0]),
        "K": args.k,
        "timing_ms": summarize(times),
        "peak_allocated_mib": float(peak_mib),
        "query_count": int(query_count),
        "jaccard_mean": float(overlap.mean()),
        "jaccard_p10": float(np.quantile(overlap, 0.1)),
        "exact_match_fraction": float((overlap == 1.0).mean()),
        "include_self_fraction": float(
            (indices[query_rows, 0] == query_rows).float().mean()
        ),
    }
    with open(args.output, "w") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
