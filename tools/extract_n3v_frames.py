#!/usr/bin/env python3
"""Extract the first N frames from Neural3DV per-camera MP4 files."""

import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--scale", type=float, default=0.5)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    videos = sorted(source.glob("cam*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No cam*.mp4 files in {source}")

    for video in videos:
        cam = video.stem
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {video}")
        frame_id = 0
        while frame_id < args.frames:
            ok, frame = capture.read()
            if not ok:
                break
            if args.scale != 1.0:
                frame = cv2.resize(
                    frame,
                    None,
                    fx=args.scale,
                    fy=args.scale,
                    interpolation=cv2.INTER_AREA,
                )
            path = output / f"{cam}_{frame_id:04d}.png"
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Failed to write {path}")
            frame_id += 1
        capture.release()
        if frame_id != args.frames:
            raise RuntimeError(f"{cam} yielded only {frame_id} frames")
        print(f"{cam}: {frame_id} frames, shape={frame.shape}", flush=True)


if __name__ == "__main__":
    main()
