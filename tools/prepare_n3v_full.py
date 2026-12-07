import argparse
import os
import shutil

from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--scale", type=float, default=2.0)
    args = parser.parse_args()

    images = read_extrinsics_binary(os.path.join(args.source, "images.bin"))
    intrinsics = read_intrinsics_binary(os.path.join(args.source, "cameras.bin"))
    os.makedirs(args.destination, exist_ok=True)

    with open(os.path.join(args.destination, "cameras.txt"), "w") as output:
        output.write("# Camera list with one line of data per camera:\n")
        for camera_id, camera in sorted(intrinsics.items()):
            width = round(camera.width / args.scale)
            height = round(camera.height / args.scale)
            parameters = " ".join(
                "{:.12g}".format(float(value) / args.scale) for value in camera.params
            )
            output.write(
                "{} {} {} {} {}\n".format(
                    camera.id, camera.model, width, height, parameters
                )
            )

    with open(os.path.join(args.destination, "images.txt"), "w") as output:
        output.write("# Image list with two lines of data per image:\n")
        for image_id, image in sorted(images.items()):
            qvec = " ".join("{:.12g}".format(value) for value in image.qvec)
            tvec = " ".join("{:.12g}".format(value) for value in image.tvec)
            output.write(
                "{} {} {} {} {}\n".format(
                    image.id, qvec, tvec, image.camera_id, image.name
                )
            )
            points = " ".join(
                "{:.6f} {:.6f} {}".format(x, y, int(point_id))
                for (x, y), point_id in zip(image.xys, image.point3D_ids)
            )
            output.write(points + "\n")

    shutil.copy2(
        os.path.join(args.source, "points3D.bin"),
        os.path.join(args.destination, "points3D.bin"),
    )
    print("Wrote {} cameras/images at half resolution".format(len(images)))


if __name__ == "__main__":
    main()
