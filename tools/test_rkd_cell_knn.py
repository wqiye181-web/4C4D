import argparse
import time

import torch

from utils.motion_utils import (
    robust_voxel_knn_indices,
    voxel_knn_indices,
)


def exact_knn(
    points, k, include_self=True, query_block=64, query_indices=None
):
    points = points.detach()
    k = min(k, points.shape[0])
    if query_indices is None:
        query_indices = torch.arange(points.shape[0], device=points.device)
    else:
        query_indices = query_indices.to(points.device)
    output = torch.empty(
        (query_indices.numel(), k),
        dtype=torch.long,
        device=points.device,
    )
    for start in range(0, query_indices.numel(), query_block):
        end = min(start + query_block, query_indices.numel())
        query = query_indices[start:end]
        distance = torch.cdist(points[query], points).square()
        if not include_self:
            distance[
                torch.arange(query.numel(), device=points.device), query
            ] = float("inf")
        output[start:end] = torch.topk(
            distance, k=k, dim=1, largest=False, sorted=True
        ).indices
    return output


def jaccard(reference, candidate):
    values = []
    for first, second in zip(reference.tolist(), candidate.tolist()):
        union = set(first) | set(second)
        values.append(
            len(set(first) & set(second)) / max(len(union), 1)
        )
    return sum(values) / len(values)


def assert_valid(indices, count, k, include_self):
    expected_k = min(k, count if include_self else max(count - 1, 0))
    assert indices.shape == (count, expected_k)
    assert torch.isfinite(indices.float()).all()
    assert (indices >= 0).all() and (indices < count).all()
    if include_self:
        assert torch.equal(indices[:, 0], torch.arange(count, device=indices.device))
    else:
        query = torch.arange(count, device=indices.device)[:, None]
        assert not indices.eq(query).any()


def correctness_tests(device):
    generator = torch.Generator().manual_seed(19)
    points = torch.randn((4096, 3), generator=generator).double().to(device)
    for include_self in (True, False):
        reference = exact_knn(points, 8, include_self=include_self)
        actual = robust_voxel_knn_indices(
            points,
            k=8,
            resolution=256,
            radius=4,
            query_chunk=512,
            candidate_block=1024,
            include_self=include_self,
        )
        assert_valid(actual, points.shape[0], 8, include_self)
        overlap = jaccard(reference, actual)
        assert overlap > 0.995, overlap
        print(
            f"uniform_include_self_{include_self}: jaccard={overlap:.6f}"
        )

    generator = torch.Generator().manual_seed(29)
    clustered = torch.cat(
        (
            torch.randn((3000, 3), generator=generator) * 0.002 - 1.0,
            torch.randn((1000, 3), generator=generator) * 0.002 + 1.0,
            torch.tensor(
                [[100.0, -200.0, 80.0], [-80.0, 160.0, -70.0]],
            ),
        ),
        dim=0,
    ).double().to(device)
    reference = exact_knn(clustered, 8, include_self=True)
    actual = robust_voxel_knn_indices(
        clustered,
        k=8,
        resolution=256,
        radius=4,
        robust_quantile=0.01,
        query_chunk=512,
        candidate_block=1024,
    )
    assert_valid(actual, clustered.shape[0], 8, True)
    overlap = jaccard(reference, actual)
    assert overlap > 0.90, overlap
    print(f"clustered_with_outliers: jaccard={overlap:.6f}")

    edge = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        device=device,
    )
    edge_result = robust_voxel_knn_indices(
        edge,
        k=8,
        resolution=256,
        radius=1,
        include_self=False,
    )
    assert edge_result.shape == (3, 2)
    assert not edge_result.eq(
        torch.arange(3, device=device)[:, None]
    ).any()
    assert robust_voxel_knn_indices(
        torch.empty((0, 3), device=device), k=8
    ).shape == (0, 0)
    assert robust_voxel_knn_indices(edge[:1], k=8).shape == (1, 1)
    subset = torch.tensor([0, 7, 31, 127], device=device)
    full_result = robust_voxel_knn_indices(
        points,
        k=8,
        resolution=256,
        radius=4,
    )
    subset_result = robust_voxel_knn_indices(
        points,
        k=8,
        resolution=256,
        radius=4,
        query_indices=subset,
    )
    assert torch.equal(full_result[subset], subset_result)
    print("edge_cases: OK")


def benchmark(device, points, radius, query_chunk, candidate_block):
    torch.manual_seed(23)
    clusters = torch.randn((points, 3), device=device) * 0.03
    cluster_centers = torch.randint(
        -4,
        5,
        (points, 3),
        device=device,
    ).float()
    xyz = clusters + cluster_centers

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    robust = robust_voxel_knn_indices(
        xyz,
        k=8,
        resolution=256,
        radius=radius,
        query_chunk=query_chunk,
        candidate_block=candidate_block,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    robust_seconds = time.perf_counter() - started
    robust_peak = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    started = time.perf_counter()
    legacy = voxel_knn_indices(xyz, k=8, resolution=64, window=32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    legacy_seconds = time.perf_counter() - started

    query_count = min(1024, points)
    query = torch.linspace(
        0, points - 1, query_count, device=device
    ).long()
    exact = exact_knn(xyz, 8, query_block=16, query_indices=query)
    overlap = jaccard(exact, robust[query])
    previous_overlap = jaccard(exact, legacy[query])
    print(
        f"benchmark points={points} robust_seconds={robust_seconds:.4f} "
        f"robust_peak_mib={robust_peak:.1f} "
        f"legacy_seconds={legacy_seconds:.4f} "
        f"jaccard_robust={overlap:.6f} "
        f"jaccard_legacy={previous_overlap:.6f}"
    )
    assert overlap > 0.99


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--benchmark-points", type=int, default=100000)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--query-chunk", type=int, default=8192)
    parser.add_argument("--candidate-block", type=int, default=4096)
    args = parser.parse_args()
    device = torch.device(args.device)
    correctness_tests(device)
    benchmark(
        device,
        args.benchmark_points,
        args.radius,
        args.query_chunk,
        args.candidate_block,
    )
    print("all_rkd_cell_knn_tests: OK")


if __name__ == "__main__":
    main()
