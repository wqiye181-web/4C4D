import argparse
import json
import resource
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from audit_top32_cached_knn import (
    load_motion_arrays,
    timestamp_state,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--timestamp", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=32)
    args = parser.parse_args()

    device = torch.device(args.device)
    motion = load_motion_arrays(args.checkpoint, device)
    state = timestamp_state(motion, args.timestamp)
    points = state["points"].cpu().numpy()
    baseline_peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    started = time.perf_counter()
    tree = cKDTree(points)
    tree_build_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    distance, indices = tree.query(points, k=args.k, workers=-1)
    query_ms = (time.perf_counter() - started) * 1000.0

    payload = {
        "checkpoint": args.checkpoint,
        "timestamp": args.timestamp,
        "N_act": int(points.shape[0]),
        "K": args.k,
        "tree_build_ms": tree_build_ms,
        "all_query_ms": query_ms,
        "total_ms": tree_build_ms + query_ms,
        "index_bytes": int(indices.nbytes),
        "distance_bytes": int(distance.nbytes),
        "finite": bool(
            np.isfinite(distance).all()
            and np.isfinite(indices).all()
        ),
        "baseline_peak_rss_mib": baseline_peak_kib / 1024.0,
        "final_peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        ),
    }
    with open(args.output, "w") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
