import argparse
import json
import math
import os
import time

import numpy as np
import torch

from audit_top32_cached_knn import load_motion_arrays, timestamp_state
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from scene.cameras import Camera
from utils.motion_utils import robust_voxel_knn_indices


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cameras", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--timestamp", type=float, default=5.0)
    parser.add_argument("--camera-ids", default="1,10,13,20")
    args = parser.parse_args()

    device = torch.device(args.device)
    motion = load_motion_arrays(args.checkpoint, device)
    state = timestamp_state(motion, args.timestamp)
    with open(args.cameras) as stream:
        camera_entries = json.load(stream)
    camera_by_name = {
        entry["img_name"]: entry
        for entry in camera_entries
        if "_" in entry["img_name"]
    }
    frame = int(round(args.timestamp * 30.0))
    results = []
    for camera_id in [int(value) for value in args.camera_ids.split(",")]:
        image_name = f"cam{camera_id:02d}_{frame:04d}"
        entry = camera_by_name[image_name]
        position = torch.tensor(
            entry["position"], dtype=state["points"].dtype, device=device
        )
        rotation = torch.tensor(
            entry["rotation"], dtype=state["points"].dtype, device=device
        )
        camera_points = (state["points"] - position) @ rotation
        depth = camera_points[:, 2]
        x = camera_points[:, 0] / depth.clamp_min(1e-8) * entry["fx"] + entry["width"] / 2
        y = camera_points[:, 1] / depth.clamp_min(1e-8) * entry["fy"] + entry["height"] / 2
        visible = (
            (depth > 1e-6)
            & (x >= 0)
            & (x < entry["width"])
            & (y >= 0)
            & (y < entry["height"])
        )
        rotation_np = np.asarray(entry["rotation"], dtype=np.float32)
        position_np = np.asarray(entry["position"], dtype=np.float32)
        translation_np = -rotation_np.T @ position_np
        fovx = 2.0 * math.atan(entry["width"] / (2.0 * entry["fx"]))
        fovy = 2.0 * math.atan(entry["height"] / (2.0 * entry["fy"]))
        camera = Camera(
            colmap_id=camera_id,
            R=rotation_np,
            T=translation_np,
            FoVx=fovx,
            FoVy=fovy,
            image=None,
            gt_alpha_mask=None,
            image_name=image_name,
            uid=camera_id,
            data_device=str(device),
            timestamp=args.timestamp,
            resolution=(entry["width"], entry["height"]),
            meta_only=True,
        )
        settings = GaussianRasterizationSettings(
            image_height=entry["height"],
            image_width=entry["width"],
            tanfovx=math.tan(fovx * 0.5),
            tanfovy=math.tan(fovy * 0.5),
            bg=torch.zeros(3, device=device),
            scale_modifier=1.0,
            viewmatrix=camera.world_view_transform.to(device),
            projmatrix=camera.full_proj_transform.to(device),
            sh_degree=3,
            sh_degree_t=0,
            campos=camera.camera_center.to(device),
            timestamp=args.timestamp,
            time_duration=10.0,
            rot_4d=True,
            gaussian_dim=4,
            force_sh_3d=False,
            prefiltered=False,
            debug=False,
        )
        rasterizer = GaussianRasterizer(raster_settings=settings)
        mark_visible = rasterizer.markVisible(state["points"])
        visible_count = int(mark_visible.sum())
        query_indices = torch.where(visible)[0]
        query_indices_exact = torch.where(mark_visible)[0]
        timing = {}
        for k in (8, 32):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            _ = robust_voxel_knn_indices(
                state["points"],
                k=k,
                resolution=64,
                radius=1,
                query_chunk=8192,
                candidate_block=4096,
                query_indices=query_indices_exact,
            )
            torch.cuda.synchronize(device)
            timing[str(k)] = (time.perf_counter() - started) * 1000.0
        results.append(
            {
                "camera_id": camera_id,
                "frame": frame,
                "N_act": int(state["points"].shape[0]),
                "M_visible": int(visible.sum()),
                "M_mark_visible": visible_count,
                "visible_fraction": float(
                    visible.float().mean()
                ),
                "robust_query_ms": timing,
            }
        )

    payload = {
        "checkpoint": args.checkpoint,
        "timestamp": args.timestamp,
        "camera_json": args.cameras,
        "cameras": results,
    }
    directory = os.path.dirname(args.output)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(args.output, "w") as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
