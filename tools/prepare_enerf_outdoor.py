#!/usr/bin/env python3
"""Convert an ENeRF-Outdoor scene into the COLMAP layout used by 4C4D.

The converter keeps the source resolution, applies the calibrated OpenCV
undistortion, and writes one COLMAP camera plus per-frame image entries.
It intentionally does not run SfM or introduce an external depth/flow model.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement


def as_list(value):
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    return list(value)


def read_calibration(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise RuntimeError(f"Cannot open calibration file: {path}")
    return storage


def read_names(storage):
    node = storage.getNode("names")
    names = []
    for index in range(node.size()):
        value = node.at(index).string()
        names.append(value or str(int(node.at(index).real())).zfill(2))
    return names


def rotation_to_quaternion(rotation):
    """Return COLMAP's qw, qx, qy, qz convention."""
    r = np.asarray(rotation, dtype=np.float64)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    return q / np.linalg.norm(q)


def write_points_ply(path, source_ply, num_points, seed=42):
    """Create the static initialization PLY, using the supplied background if any."""
    rng = np.random.default_rng(seed)
    points = None
    colors = None
    if source_ply and Path(source_ply).is_file():
        try:
            vertices = PlyData.read(str(source_ply))["vertex"].data
            points = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1)
            if all(key in vertices.dtype.names for key in ("red", "green", "blue")):
                colors = np.stack(
                    [vertices["red"], vertices["green"], vertices["blue"]], axis=1
                )
        except Exception as exc:
            print(f"WARNING: could not read {source_ply}: {exc}")

    if points is None or len(points) == 0:
        radius = 3.0
        points = rng.uniform(-radius, radius, size=(max(num_points, 1000), 3))
        colors = np.full((len(points), 3), 128, dtype=np.uint8)

    if len(points) > num_points:
        index = rng.choice(len(points), size=num_points, replace=False)
        points = points[index]
        colors = colors[index] if colors is not None else np.full((num_points, 3), 128, dtype=np.uint8)
    elif len(points) < num_points:
        index = rng.choice(len(points), size=num_points - len(points), replace=True)
        extra_points = points[index]
        extra_colors = colors[index] if colors is not None else np.full((len(index), 3), 128, dtype=np.uint8)
        points = np.concatenate([points, extra_points], axis=0)
        colors = np.concatenate([colors, extra_colors], axis=0) if colors is not None else np.full((len(points), 3), 128, dtype=np.uint8)

    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)
    if colors.max(initial=0) <= 1.0:
        colors *= 255.0
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    normals = np.zeros_like(points, dtype=np.float32)
    data = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("nx", "f4"),
            ("ny", "f4"),
            ("nz", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    data["x"], data["y"], data["z"] = points.T
    data["nx"], data["ny"], data["nz"] = normals.T
    data["red"], data["green"], data["blue"] = colors.T
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Extracted scene directory")
    parser.add_argument("--output", required=True, help="4C4D scene directory")
    parser.add_argument("--train-cameras", default="04,07,10,17")
    parser.add_argument("--frames", default="0:300", help="Python-like start:stop range")
    parser.add_argument("--background-ply", default=None)
    parser.add_argument("--num-points", type=int, default=300000)
    parser.add_argument("--jpeg-quality", type=int, default=100)
    parser.add_argument(
        "--metadata-dir",
        default=None,
        help="Directory containing intri.yml/extri.yml; defaults to --source.",
    )
    parser.add_argument(
        "--flat-image-names",
        action="store_true",
        help="Read flat images/camXX_YYYY.jpg files instead of images/XX/*.jpg.",
    )
    parser.add_argument(
        "--output-format",
        choices=("jpg", "png"),
        default="jpg",
        help="Lossless PNG or high-quality JPEG output.",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    image_source = source / "images"
    metadata_root = Path(args.metadata_dir) if args.metadata_dir else source
    if not (metadata_root / "intri.yml").is_file() or not (metadata_root / "extri.yml").is_file():
        raise FileNotFoundError(
            "intri.yml/extri.yml are required in --metadata-dir or the scene root"
        )
    if not image_source.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_source}")

    frame_parts = args.frames.split(":")
    if len(frame_parts) != 2:
        raise ValueError("--frames must be start:stop")
    frame_start, frame_stop = map(int, frame_parts)
    train_cameras = {f"cam{int(item):02d}" for item in args.train_cameras.split(",") if item.strip()}

    intri = read_calibration(metadata_root / "intri.yml")
    extri = read_calibration(metadata_root / "extri.yml")
    names = [str(name) for name in read_names(intri)]
    if len(names) != 18:
        raise ValueError(f"Expected 18 ENeRF cameras, got {len(names)}: {names}")

    def camera_frame_paths(name):
        if args.flat_image_names:
            return sorted(image_source.glob(f"cam{name}_*.*"))
        return sorted((image_source / name).glob("*.*"))

    def frame_id_of(path):
        if args.flat_image_names:
            return int(path.stem.rsplit("_", 1)[-1])
        return int(path.stem)

    images_out = output / "images"
    sparse_out = output / "sparse" / "0"
    images_out.mkdir(parents=True, exist_ok=True)
    sparse_out.mkdir(parents=True, exist_ok=True)

    first_image = None
    for name in names:
        candidates = camera_frame_paths(name)
        if not candidates:
            raise FileNotFoundError(f"No source images for camera {name}")
        first_image = cv2.imread(str(candidates[0]), cv2.IMREAD_COLOR)
        if first_image is None:
            raise RuntimeError(f"Cannot read {candidates[0]}")
        break
    height, width = first_image.shape[:2]

    calibration = {}
    image_entries = []
    conversion_tasks = []
    for name in names:
        cam = f"cam{int(name):02d}"
        intrinsic = intri.getNode(f"K_{name}").mat()
        distortion = intri.getNode(f"dist_{name}").mat().reshape(-1)
        rotation_vector = extri.getNode(f"R_{name}").mat().reshape(-1)
        translation = extri.getNode(f"T_{name}").mat().reshape(-1)
        world_to_camera = np.eye(4, dtype=np.float64)
        world_to_camera[:3, :3] = cv2.Rodrigues(rotation_vector)[0]
        world_to_camera[:3, 3] = translation
        camera_center = -world_to_camera[:3, :3].T @ translation
        calibration[cam] = {
            "intrinsic": intrinsic.tolist(),
            "distortion": distortion.tolist(),
            "world_to_camera": world_to_camera.tolist(),
            "camera_center": camera_center.tolist(),
        }

        frame_paths = camera_frame_paths(name)
        selected = [p for p in frame_paths if frame_start <= frame_id_of(p) < frame_stop]
        if not selected:
            raise FileNotFoundError(f"No selected frames for camera {name}")
        for frame_path in selected:
            frame_id = frame_id_of(frame_path)
            output_name = f"{cam}_{frame_id:04d}.{args.output_format}"
            output_path = images_out / output_name
            conversion_tasks.append(
                (frame_path, output_path, intrinsic.copy(), distortion.copy())
            )
            image_entries.append((cam, frame_id, output_name))

        if frame_id_of(selected[0]) != 0 and cam in train_cameras:
            # The COLMAP seed image is only metadata; all frames are added by
            # 4C4D's process_camera_info from the image directory.
            pass

    if not image_entries:
        raise RuntimeError("No images were converted")

    cv2.setNumThreads(1)

    def convert_one(task):
        frame_path, output_path, intrinsic_matrix, distortion_vector = task
        if output_path.is_file():
            return
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read {frame_path}")
        undistorted = cv2.undistort(
            image, intrinsic_matrix, distortion_vector, None, intrinsic_matrix
        )
        write_args = (
            [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]
            if args.output_format == "jpg"
            else []
        )
        if not cv2.imwrite(str(output_path), undistorted, write_args):
            raise RuntimeError(f"Failed to write {output_path.name}")

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        list(executor.map(convert_one, conversion_tasks))

    fx, fy, cx, cy = (
        float(intrinsic[0, 0]),
        float(intrinsic[1, 1]),
        float(intrinsic[0, 2]),
        float(intrinsic[1, 2]),
    )
    with (sparse_out / "cameras.txt").open("w", encoding="utf-8") as stream:
        stream.write(f"1 PINHOLE {width} {height} {fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f}\n")

    # Use the first frame of each camera as the COLMAP seed. The 4C4D reader
    # expands all remaining frames from the image directory.
    seed_by_camera = {}
    for cam, frame_id, output_name in image_entries:
        seed_by_camera.setdefault(cam, (frame_id, output_name))
    with (sparse_out / "images.txt").open("w", encoding="utf-8") as stream:
        for image_id, (cam, (frame_id, output_name)) in enumerate(seed_by_camera.items(), 1):
            world_to_camera = np.asarray(calibration[cam]["world_to_camera"], dtype=np.float64)
            q = rotation_to_quaternion(world_to_camera[:3, :3])
            t = world_to_camera[:3, 3]
            stream.write(
                f"{image_id} {q[0]:.15g} {q[1]:.15g} {q[2]:.15g} {q[3]:.15g} "
                f"{t[0]:.15g} {t[1]:.15g} {t[2]:.15g} 1 {output_name}\n\n"
            )

    write_points_ply(
        sparse_out / "points3D.ply",
        args.background_ply,
        args.num_points,
    )

    test_cameras = sorted(set(calibration) - train_cameras)
    metadata = {
        "dataset": "ENeRF-Outdoor",
        "scene": "Actor1_4",
        "source": str(source),
        "resolution": [width, height],
        "frame_range": [frame_start, frame_stop],
        "num_frames_per_camera": frame_stop - frame_start,
        "total_images": len(image_entries),
        "image_format": args.output_format,
        "flat_image_names": bool(args.flat_image_names),
        "metadata_dir": str(metadata_root),
        "workers": int(args.workers),
        "camera_ids": names,
        "train_cameras": sorted(train_cameras),
        "test_cameras": test_cameras,
        "calibration": calibration,
        "note": "Images are undistorted; COLMAP seed contains one frame per camera.",
    }
    (output / "conversion_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
