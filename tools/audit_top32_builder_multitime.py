import argparse
import json
import math

import numpy as np
import torch

from audit_top32_cached_knn import (
    certified_top8,
    exact_topk,
    jaccard_overlap,
    load_motion_arrays,
    timestamp_state,
)
from utils.motion_utils import robust_voxel_knn_indices


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--query-count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift-sigma", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--radius", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    motion = load_motion_arrays(args.checkpoint, device)
    timestamps = [index * 10.0 / 7.0 for index in range(8)]
    timestamps[-1] = min(timestamps[-1], 299.0 / 30.0)
    results = []
    for timestamp in timestamps:
        state = timestamp_state(motion, timestamp)
        n_active = state["points"].shape[0]
        count = min(args.query_count, n_active)
        query_rows = torch.randperm(
            n_active,
            generator=torch.Generator().manual_seed(
                args.seed + int(round(timestamp * 1e6))
            ),
        )[:count].to(device)
        exact32 = exact_topk(
            state["points"], state["points"][query_rows], 32
        )
        candidates = robust_voxel_knn_indices(
            state["points"],
            k=32,
            resolution=args.resolution,
            radius=args.radius,
            query_chunk=8192,
            candidate_block=4096,
            query_indices=query_rows,
        )
        quality = jaccard_overlap(exact32, candidates, 32)
        exact8_recall = torch.stack(
            [
                torch.isin(exact32[row, :8], candidates[row])
                .float()
                .mean()
                for row in range(count)
            ]
        )
        superset = torch.stack(
            [
                torch.isin(exact32[row], candidates[row]).all().reshape(())
                for row in range(count)
            ]
        )
        distance = torch.linalg.vector_norm(
            state["points"][candidates].double()
            - state["points"][query_rows].double()[:, None, :],
            dim=-1,
        )
        bound = distance[:, -1]
        age_results = []
        for age in (0, 100, 1000):
            drift = (
                torch.randn(
                    state["points"].shape,
                    dtype=state["points"].dtype,
                    device=device,
                )
                * (args.drift_sigma * math.sqrt(float(age)))
                if age
                else torch.zeros_like(state["points"])
            )
            current = state["points"] + drift
            certified = certified_top8(
                state["points"],
                candidates,
                bound,
                current,
                query_rows,
                torch.ones(
                    current.shape[0], dtype=torch.bool, device=device
                ),
            )
            exact_current = exact_topk(
                current, current[query_rows], 8
            )
            overlap = jaccard_overlap(
                exact_current, certified["indices"], 8
            )
            passed = certified["certified"].cpu().numpy()
            false = passed & (overlap < 1.0)
            age_results.append(
                {
                    "age_iterations": age,
                    "certified_fraction": float(passed.mean()),
                    "certified_exact_match_fraction": (
                        float((overlap[passed] == 1.0).mean())
                        if passed.any()
                        else 1.0
                    ),
                    "false_certified_count": int(false.sum()),
                    "false_certified_fraction": float(false.mean()),
                }
            )
        results.append(
            {
                "timestamp": timestamp,
                "N_act": int(n_active),
                "queries": int(count),
                "jaccard32_mean": float(quality.mean()),
                "jaccard32_p10": float(np.quantile(quality, 0.1)),
                "exact_top8_recall_mean": float(exact8_recall.mean()),
                "exact_top32_superset_fraction": float(
                    superset.float().mean()
                ),
                "certification": age_results,
            }
        )

    payload = {
        "checkpoint": args.checkpoint,
        "builder": {
            "mode": "robust_cells",
            "resolution": args.resolution,
            "radius": args.radius,
            "K": 32,
        },
        "drift_sigma_per_iteration": args.drift_sigma,
        "results": results,
    }
    with open(args.output, "w") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
