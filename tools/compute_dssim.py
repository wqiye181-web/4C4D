import argparse
import json
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.ndimage import uniform_filter


def ssim_for_range(ux, uy, vx, vy, vxy, data_range):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * ux * uy + c1) * (2 * vxy + c2)
    denominator = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    return (numerator / denominator)[3:-3, 3:-3].mean(dtype=np.float64)


def ssim_pair(rendered, ground_truth):
    filter_size = (7, 7, 1)
    ux = uniform_filter(rendered, size=filter_size)
    uy = uniform_filter(ground_truth, size=filter_size)
    uxx = uniform_filter(rendered * rendered, size=filter_size)
    uyy = uniform_filter(ground_truth * ground_truth, size=filter_size)
    uxy = uniform_filter(rendered * ground_truth, size=filter_size)
    covariance_norm = 49.0 / 48.0
    vx = covariance_norm * (uxx - ux * ux)
    vy = covariance_norm * (uyy - uy * uy)
    vxy = covariance_norm * (uxy - ux * uy)
    return (
        ssim_for_range(ux, uy, vx, vy, vxy, 1.0),
        ssim_for_range(ux, uy, vx, vy, vxy, 2.0),
    )


def compute_one(entry):
    rendered = cv2.imread(entry["render"], cv2.IMREAD_COLOR)
    ground_truth = cv2.imread(entry["ground_truth"], cv2.IMREAD_COLOR)
    if rendered is None or ground_truth is None:
        raise RuntimeError("Failed to read {}".format(entry))

    height, width = rendered.shape[:2]
    ground_truth = cv2.resize(
        ground_truth, (width, height), interpolation=cv2.INTER_LINEAR
    )
    rendered = rendered[:, :, ::-1].astype(np.float32) / 255.0
    ground_truth = ground_truth[:, :, ::-1].astype(np.float32) / 255.0

    ssim1, ssim2 = ssim_pair(rendered, ground_truth)
    return (1.0 - ssim1) / 2.0, (1.0 - ssim2) / 2.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    with open(args.manifest) as manifest_file:
        entries = json.load(manifest_file)

    with Pool(processes=args.workers) as pool:
        values = list(pool.imap_unordered(compute_one, entries, chunksize=8))

    result = {
        "num_images": len(values),
        "DSSIM1": float(np.mean([value[0] for value in values])),
        "DSSIM2": float(np.mean([value[1] for value in values])),
    }
    with open(args.output, "w") as output_file:
        json.dump(result, output_file, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
