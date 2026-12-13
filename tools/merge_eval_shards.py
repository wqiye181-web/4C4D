import argparse
import json
import os


def weighted(values, weights, key):
    total = sum(weights)
    return sum(value[key] * weight for value, weight in zip(values, weights)) / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    metrics = []
    manifests = []
    for path in args.inputs:
        with open(path) as stream:
            metric = json.load(stream)
        manifest_path = os.path.join(
            os.path.dirname(path), "metric_manifest.json"
        )
        with open(manifest_path) as stream:
            manifest = json.load(stream)
        if metric["num_images"] != len(manifest):
            raise ValueError(f"Manifest size mismatch for {path}")
        metrics.append(metric)
        manifests.extend(manifest)

    manifests.sort(key=lambda item: item["index"])
    indices = [item["index"] for item in manifests]
    expected = list(range(len(manifests)))
    if indices != expected:
        raise ValueError("Shard manifests do not cover every image exactly once")

    weights = [metric["num_images"] for metric in metrics]
    gaussian_counts = {metric["num_gaussians"] for metric in metrics}
    checkpoint_iterations = {
        metric["checkpoint_iteration"] for metric in metrics
    }
    if len(gaussian_counts) != 1 or len(checkpoint_iterations) != 1:
        raise ValueError("Shards came from different models or iterations")

    result = {
        "checkpoint_iteration": checkpoint_iterations.pop(),
        "start_image": 0,
        "end_image": len(manifests),
        "num_images": len(manifests),
        "PSNR": weighted(metrics, weights, "PSNR"),
        "DSSIM1": weighted(metrics, weights, "DSSIM1"),
        "DSSIM2": weighted(metrics, weights, "DSSIM2"),
        "LPIPS": weighted(metrics, weights, "LPIPS"),
        "render_time_sec": sum(
            metric["render_time_sec"] for metric in metrics
        ),
        "peak_gpu_memory_mib": max(
            metric["peak_gpu_memory_mib"] for metric in metrics
        ),
        "num_gaussians": gaussian_counts.pop(),
        "shards": args.inputs,
    }
    directory = os.path.dirname(args.output)
    os.makedirs(directory, exist_ok=True)
    with open(args.output, "w") as stream:
        json.dump(result, stream, indent=2)
    with open(
        os.path.join(directory, "metric_manifest.json"), "w"
    ) as stream:
        json.dump(manifests, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
