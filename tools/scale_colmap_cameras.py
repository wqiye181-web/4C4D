#!/usr/bin/env python3
"""Scale COLMAP PINHOLE cameras by a scalar while preserving camera IDs."""

import argparse
import struct

from scene.colmap_loader import read_intrinsics_binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--scale", type=float, default=0.5)
    args = parser.parse_args()

    cameras = sorted(read_intrinsics_binary(args.source).values(), key=lambda c: c.id)
    with open(args.output, "wb") as stream:
        stream.write(struct.pack("Q", len(cameras)))
        for camera in cameras:
            if camera.model != "PINHOLE" or len(camera.params) != 4:
                raise ValueError(f"Expected PINHOLE camera, got {camera.model}")
            fx, fy, cx, cy = [float(value) * args.scale for value in camera.params]
            stream.write(struct.pack("i", camera.id))
            stream.write(struct.pack("i", 1))
            stream.write(struct.pack("Q", int(round(camera.width * args.scale))))
            stream.write(struct.pack("Q", int(round(camera.height * args.scale))))
            for value in (fx, fy, cx, cy):
                stream.write(struct.pack("d", value))
    print(f"wrote {len(cameras)} cameras to {args.output}")


if __name__ == "__main__":
    main()
