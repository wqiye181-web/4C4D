import torch
import torch.nn.functional as F


def _decode_voxel(cells, resolution):
    z = cells % resolution
    cells = cells // resolution
    y = cells % resolution
    x = cells // resolution
    return torch.stack((x, y, z), dim=-1)


@torch.no_grad()
def voxel_knn_indices(
    points,
    k=8,
    resolution=64,
    window=32,
    query_chunk=32768,
    profiler=None,
):
    """Approximate KNN over a sorted voxel grid.

    This intentionally does not persist neighbor indices across training
    steps or visibility sets. A persistent index can silently refer to old
    Gaussian ordering after densification/pruning; rebuilding the local
    candidate graph from the current positions avoids that failure mode.
    """
    n = points.shape[0]
    k = max(1, min(int(k), n))
    if n == 0:
        return torch.empty((0, 0), dtype=torch.long, device=points.device)
    if n == 1:
        return torch.zeros((1, 1), dtype=torch.long, device=points.device)

    if profiler is not None:
        profiler.record_start("grid_build")
    points = points.detach()
    xyz_min = points.min(dim=0).values
    xyz_max = points.max(dim=0).values
    normalized = (points - xyz_min) / (xyz_max - xyz_min + 1e-6)
    cells_xyz = torch.clamp(
        torch.floor(normalized * (resolution - 1)), 0, resolution - 1
    ).long()
    cells = (
        cells_xyz[:, 0] * resolution * resolution
        + cells_xyz[:, 1] * resolution
        + cells_xyz[:, 2]
    )

    order = torch.argsort(cells, stable=True)
    rank = torch.empty(n, dtype=torch.long, device=points.device)
    rank[order] = torch.arange(n, device=points.device)
    if profiler is not None:
        profiler.record_end("grid_build")

    offsets = torch.arange(
        -window, window + 1, device=points.device, dtype=torch.long
    )
    result = torch.empty((n, k), dtype=torch.long, device=points.device)
    center = window

    for start in range(0, n, query_chunk):
        end = min(start + query_chunk, n)
        query = torch.arange(start, end, device=points.device)
        if profiler is not None:
            profiler.record_start("neighbor_gather")
        sorted_pos = rank[query, None] + offsets[None]
        in_range = (sorted_pos >= 0) & (sorted_pos < n)
        safe_pos = torch.clamp(sorted_pos, 0, n - 1)
        candidates = order[safe_pos]
        candidate_cells = cells[candidates]
        candidate_cell_xyz = _decode_voxel(candidate_cells, resolution)
        query_cell_xyz = _decode_voxel(cells[query], resolution)
        cell_distance = (
            candidate_cell_xyz - query_cell_xyz[:, None, :]
        ).abs().max(dim=-1).values
        valid = in_range & (cell_distance <= 1)

        candidate_points = points[candidates.reshape(-1)].reshape(
            candidates.shape[0], candidates.shape[1], 3
        )
        if profiler is not None:
            profiler.record_end("neighbor_gather")
            profiler.record_start("distance_topk")
        distance = (
            candidate_points - points[query, None, :]
        ).pow(2).sum(dim=-1)
        distance = distance.masked_fill(~valid, float("inf"))
        distance[:, center] = 0.0
        candidates = candidates.clone()
        candidates[:, center] = query

        _, topk = torch.topk(distance, k=k, dim=1, largest=False, sorted=True)
        result[start:end] = candidates.gather(1, topk)
        if profiler is not None:
            profiler.record_end("distance_topk")

    return result


@torch.no_grad()
def robust_voxel_knn_indices(
    points,
    k=8,
    resolution=256,
    radius=1,
    query_chunk=2048,
    candidate_block=4096,
    fallback_chunk=16,
    robust_quantile=0.001,
    include_self=True,
    query_indices=None,
    profiler=None,
):
    """Exact top-k over all candidates in a robust voxel neighborhood.

    Voxel bounds use symmetric tail quantiles so a small number of spatial
    outliers cannot collapse most Gaussians into a few enormous cells.
    Candidate blocks never materialize a full N x N matrix. Queries whose
    local cells contain fewer than k admissible points fall back to a chunked
    global exact search.
    """
    n = int(points.shape[0])
    k = min(int(k), n if include_self else max(n - 1, 0))
    if n == 0:
        return torch.empty((0, 0), dtype=torch.long, device=points.device)
    if k == 0:
        return torch.empty((n, 0), dtype=torch.long, device=points.device)
    if query_indices is None:
        queries = torch.arange(n, device=points.device)
    else:
        queries = query_indices.reshape(-1).to(
            device=points.device, dtype=torch.long
        )
        if queries.numel() == 0:
            return torch.empty(
                (0, k), dtype=torch.long, device=points.device
            )
        if int(queries.min()) < 0 or int(queries.max()) >= n:
            raise ValueError("query_indices are outside the point set")
    if n == 1:
        return queries[:, None].clone()

    points = points.detach()
    resolution = max(2, int(resolution))
    radius = max(1, int(radius))
    query_chunk = max(1, int(query_chunk))
    candidate_block = max(1, int(candidate_block))
    fallback_chunk = max(1, int(fallback_chunk))

    if profiler is not None:
        profiler.set_count("knn_reference_points", n)
        profiler.record_start("grid_build")
    rank = max(0, int(robust_quantile * n) - 1)
    lower = []
    upper = []
    for axis in range(3):
        sorted_axis = points[:, axis]
        low_rank = min(rank + 1, n)
        high_rank = max(1, n - rank)
        lower.append(torch.kthvalue(sorted_axis, low_rank).values)
        upper.append(torch.kthvalue(sorted_axis, high_rank).values)
    lower = torch.stack(lower)
    upper = torch.stack(upper)
    extent = (upper - lower).clamp_min(1e-6)

    normalized = (points - lower) / extent
    cells_xyz = torch.clamp(
        torch.floor(normalized * (resolution - 1)).long(),
        0,
        resolution - 1,
    )
    cells = (
        cells_xyz[:, 0] * resolution * resolution
        + cells_xyz[:, 1] * resolution
        + cells_xyz[:, 2]
    )
    unique_cells, inverse = torch.unique(cells, return_inverse=True)
    counts = torch.bincount(inverse, minlength=unique_cells.numel())
    starts = counts.cumsum(dim=0) - counts
    order = torch.argsort(cells, stable=True)
    if profiler is not None:
        profiler.record_end("grid_build")

    offsets = torch.cartesian_prod(
        torch.arange(-radius, radius + 1, device=points.device),
        torch.arange(-radius, radius + 1, device=points.device),
        torch.arange(-radius, radius + 1, device=points.device),
    )
    result = torch.empty(
        (queries.numel(), k), dtype=torch.long, device=points.device
    )
    def exact_global(query):
        output = torch.empty(
            (query.numel(), k), dtype=torch.long, device=points.device
        )
        if profiler is not None:
            profiler.record_start("exact_fallback")
        for start in range(0, query.numel(), fallback_chunk):
            end = min(start + fallback_chunk, query.numel())
            current = query[start:end]
            distance = torch.cdist(points[current], points).square()
            if not include_self:
                distance[
                    torch.arange(current.numel(), device=points.device),
                    current,
                ] = float("inf")
            output[start:end] = torch.topk(
                distance, k=k, dim=1, largest=False, sorted=True
            ).indices
        if profiler is not None:
            profiler.record_end("exact_fallback")
        return output

    for start in range(0, queries.numel(), query_chunk):
        end = min(start + query_chunk, queries.numel())
        query = queries[start:end]
        query_cells = cells_xyz[query]
        slots = k - 1 if include_self else k
        collect_candidate_counts = (
            profiler is not None
            and profiler.collect_candidate_counts_enabled
        )
        if collect_candidate_counts:
            query_candidate_count = torch.zeros(
                query.numel(), dtype=torch.long, device=points.device
            )
        # Query self is inserted only once, after selecting its K-1 neighbors.
        # Seeding the K-1 buffer with self makes Top-K retain self and later
        # duplicate it, forcing every sufficiently populated query to fallback.
        best_indices = torch.empty(
            (query.numel(), slots), dtype=torch.long, device=points.device
        )
        best_distance = torch.full(
            (query.numel(), slots),
            float("inf"),
            dtype=points.dtype,
            device=points.device,
        )

        for offset in offsets:
            if profiler is not None:
                profiler.record_start("neighbor_gather")
            neighbor_cells = query_cells + offset
            valid_cell = (
                (neighbor_cells >= 0)
                & (neighbor_cells < resolution)
            ).all(dim=1)
            neighbor_cells = neighbor_cells.clamp(0, resolution - 1)
            neighbor_codes = (
                neighbor_cells[:, 0] * resolution * resolution
                + neighbor_cells[:, 1] * resolution
                + neighbor_cells[:, 2]
            )
            positions = torch.searchsorted(unique_cells, neighbor_codes)
            found = positions < unique_cells.numel()
            positions = positions.clamp_max(unique_cells.numel() - 1)
            matched = found & (unique_cells[positions] == neighbor_codes)
            cell_counts = torch.where(
                valid_cell & matched,
                counts[positions],
                torch.zeros_like(counts[positions]),
            )
            max_count = int(cell_counts.max())
            if max_count == 0:
                continue
            cell_starts = starts[positions]
            for block_start in range(0, max_count, candidate_block):
                block_size = min(candidate_block, max_count - block_start)
                relative = torch.arange(
                    block_start,
                    block_start + block_size,
                    device=points.device,
                )
                gather_position = (
                    cell_starts[:, None] + relative[None, :]
                )
                valid = (
                    valid_cell[:, None]
                    & matched[:, None]
                    & (relative[None, :] < cell_counts[:, None])
                )
                candidate = order[
                    gather_position.clamp(0, n - 1)
                ]
                if profiler is not None:
                    profiler.record_end("neighbor_gather")
                    if slots > 0:
                        profiler.record_start("distance_topk")
                candidate_distance = (
                    points[query, None] - points[candidate]
                ).square().sum(dim=-1)
                reject = ~valid | candidate.eq(query[:, None])
                if collect_candidate_counts:
                    query_candidate_count += (
                        ~reject
                    ).sum(dim=1)
                candidate_distance = candidate_distance.masked_fill(
                    reject, float("inf")
                )
                if slots == 0:
                    continue
                gathered_distance = torch.cat(
                    (best_distance, candidate_distance), dim=1
                )
                gathered_indices = torch.cat(
                    (best_indices, candidate), dim=1
                )
                missing = slots - gathered_distance.shape[1]
                if missing > 0:
                    gathered_distance = torch.cat(
                        (
                            gathered_distance,
                            torch.full(
                                (query.numel(), missing),
                                float("inf"),
                                dtype=points.dtype,
                                device=points.device,
                            ),
                        ),
                        dim=1,
                    )
                    gathered_indices = torch.cat(
                        (
                            gathered_indices,
                            torch.zeros(
                                (query.numel(), missing),
                                dtype=torch.long,
                                device=points.device,
                            ),
                        ),
                        dim=1,
                    )
                best_distance, selected = torch.topk(
                    gathered_distance, k=slots, dim=1, largest=False
                )
                best_indices = gathered_indices.gather(1, selected)
                if profiler is not None:
                    profiler.record_end("distance_topk")

        if include_self:
            if slots > 0:
                best_indices = torch.cat((query[:, None], best_indices), dim=1)
                best_distance = torch.cat(
                    (
                        torch.zeros(
                            (query.numel(), 1),
                            dtype=points.dtype,
                            device=points.device,
                        ),
                        best_distance,
                    ),
                    dim=1,
                )
        incomplete = ~torch.isfinite(best_distance[:, -1])
        local_duplicate = None
        if profiler is not None:
            if collect_candidate_counts:
                profiler.add_candidate_counts(query_candidate_count)
            sorted_local_indices = torch.sort(best_indices, dim=1).values
            local_duplicate = (
                sorted_local_indices[:, 1:]
                == sorted_local_indices[:, :-1]
            ).any(dim=1)
            profiler.add_count("incomplete_queries", int(incomplete.sum()))
            profiler.add_count(
                "duplicate_queries",
                int((local_duplicate & ~incomplete).sum()),
            )
        if bool(incomplete.any()):
            fallback_query = query[incomplete]
            best_indices[incomplete] = exact_global(fallback_query)
        sorted_indices = torch.sort(best_indices, dim=1).values
        duplicate = (sorted_indices[:, 1:] == sorted_indices[:, :-1]).any(dim=1)
        if bool(duplicate.any()):
            best_indices[duplicate] = exact_global(query[duplicate])
        if profiler is not None:
            profiler.add_count(
                "exact_fallback_queries",
                int((incomplete | duplicate).sum()),
            )
        complete = ~incomplete
        if bool(complete.any()):
            ordering = torch.argsort(
                best_distance[complete], dim=1, stable=True
            )
            best_indices[complete] = best_indices[complete].gather(1, ordering)
        if include_self:
            best_indices[:, 0] = query
        result[start:end] = best_indices

    return result


def _cross(a, b):
    return torch.cross(a, b, dim=-1)


def _safe_norm(value, eps=1e-6, dim=None, keepdim=False):
    """Smooth norm with a finite derivative at the zero vector."""
    squared = value.pow(2).sum(dim=dim, keepdim=keepdim)
    return torch.sqrt(squared + eps * eps) - eps


def _safe_sqrt(value, eps=1e-6):
    """Smooth square root with a finite derivative at zero."""
    return torch.sqrt(value.clamp_min(0) + eps * eps) - eps


def _condition_number_with_fallback(hessian, fallback_threshold=1e6):
    """Compute 2-norm condition numbers for small SPD matrices.

    The local rigid-motion Hessian is symmetric positive semidefinite plus a
    positive diagonal regularizer.  Its singular values therefore equal its
    eigenvalues, so batched eigvalsh avoids the generic SVD path used by
    torch.linalg.cond.  Ill-conditioned or non-finite rows fall back to the
    original cond implementation so the numerical-safety classification is
    unchanged.
    """
    with torch.no_grad():
        eigenvalues = torch.linalg.eigvalsh(hessian)
        finite_eigenvalues = torch.isfinite(eigenvalues).all(dim=-1)
        min_eigenvalue = eigenvalues[:, 0]
        max_eigenvalue = eigenvalues[:, -1]
        positive_minimum = torch.isfinite(min_eigenvalue) & (min_eigenvalue > 0)
        safe_minimum = torch.where(
            positive_minimum,
            min_eigenvalue,
            torch.ones_like(min_eigenvalue),
        )
        condition = max_eigenvalue / safe_minimum
        valid = (
            finite_eigenvalues
            & positive_minimum
            & torch.isfinite(condition)
        )
        condition = torch.where(
            valid,
            condition,
            torch.full_like(condition, float("inf")),
        )
        fallback = (~valid) | (condition > fallback_threshold)
        if bool(fallback.any()):
            condition[fallback] = torch.linalg.cond(hessian[fallback])
    return condition


def stable_ema_velocity_statistics(
    previous_mean,
    previous_variance,
    previous_velocity,
    previous_innovation,
    velocity,
    initialized,
    ema,
):
    """Update mean/variance and temporal innovation without cancellation."""
    ema = float(ema)
    alpha = 1.0 - ema
    delta = velocity - previous_mean
    updated_mean = previous_mean + alpha * delta
    updated_variance = ema * previous_variance + alpha * delta * (
        velocity - updated_mean
    )
    innovation = 0.5 * (
        velocity - previous_velocity
    ).square().sum(dim=1, keepdim=True)
    updated_innovation = ema * previous_innovation + alpha * innovation

    updated_mean = torch.where(initialized, updated_mean, velocity)
    updated_variance = torch.where(
        initialized,
        updated_variance.clamp_min(0.0),
        torch.zeros_like(updated_variance),
    )
    updated_innovation = torch.where(
        initialized, updated_innovation, innovation
    )
    return updated_mean, updated_variance, updated_innovation, innovation


def separated_motion_reliability(
    velocity_mean,
    velocity_innovation,
    speed_floor=1e-3,
    gamma=1.0,
):
    """Reliability from temporal innovation relative to coherent motion."""
    mean_speed_squared = velocity_mean.square().sum(
        dim=1, keepdim=True
    )
    denominator = mean_speed_squared + float(speed_floor) ** 2
    return torch.exp(
        -float(gamma) * velocity_innovation.clamp_min(0.0) / denominator
    ).clamp(0.0, 1.0)


def rigid_motion_descriptors(
    points,
    velocities,
    k=8,
    resolution=64,
    window=32,
    query_chunk=32768,
    knn_mode="legacy_window",
    knn_resolution=256,
    knn_radius=1,
    knn_candidate_block=4096,
    knn_robust_quantile=0.001,
    knn_indices=None,
    profiler=None,
    regularization=1e-4,
    eps=1e-6,
    numeric_safe=False,
    condition_max=1e8,
):
    """Return translation speed, rotation magnitude and non-rigid residual.

    Neighbor topology, neighbor positions/velocities and the weighted 3x3
    rigid solution are detached. The query Gaussian's own current position and
    velocity remain differentiable, so D_i and ||u_i|| can route gradients to
    the query's temporal covariance parameters without expanding a graph over
    every neighbor.
    """
    if points.shape[0] == 0:
        return points.new_empty((0, 3))
    if points.shape[0] == 1:
        speed = (
            _safe_norm(velocities, eps=eps, dim=1, keepdim=True)
            if numeric_safe
            else torch.linalg.norm(velocities, dim=1, keepdim=True)
        )
        return torch.cat((speed, points.new_zeros((1, 2))), dim=1)

    if knn_indices is not None:
        if knn_indices.shape != (points.shape[0], min(k, points.shape[0])):
            raise ValueError(
                "precomputed KNN shape does not match points and k"
            )
        knn = knn_indices
    elif knn_mode == "robust_cells":
        knn = robust_voxel_knn_indices(
            points,
            k=k,
            resolution=knn_resolution,
            radius=knn_radius,
            query_chunk=query_chunk,
            candidate_block=knn_candidate_block,
            robust_quantile=knn_robust_quantile,
            profiler=profiler,
        )
    elif knn_mode == "legacy_window":
        knn = voxel_knn_indices(
            points,
            k=k,
            resolution=resolution,
            window=window,
            query_chunk=query_chunk,
            profiler=profiler,
        )
    else:
        raise ValueError(f"Unknown KNN mode: {knn_mode}")
    n = points.shape[0]
    output = points.new_empty((n, 3))
    identity = torch.eye(3, dtype=points.dtype, device=points.device)
    if profiler is not None:
        profiler.record_start("rkd_solve")

    for start in range(0, n, query_chunk):
        end = min(start + query_chunk, n)
        query = torch.arange(start, end, device=points.device)
        neighbors = knn[start:end]

        points_detached = points.detach()
        velocities_detached = velocities.detach()
        neighbor_points = points_detached[neighbors]
        neighbor_velocities = velocities_detached[neighbors]

        distance_vec = neighbor_points - points_detached[query, None, :]
        distance = (
            _safe_norm(distance_vec, eps=eps, dim=-1)
            if numeric_safe
            else torch.linalg.norm(distance_vec, dim=-1)
        )
        mean_distance = distance.mean(dim=1, keepdim=True)
        weights = torch.exp(
            -(distance.pow(2)) / (2.0 * mean_distance.pow(2) + eps)
        )
        weights = weights / (weights.sum(dim=1, keepdim=True) + eps)

        point_centroid = (weights[..., None] * neighbor_points).sum(dim=1)
        velocity_centroid = (
            weights[..., None] * neighbor_velocities
        ).sum(dim=1)
        relative_points = neighbor_points - point_centroid[:, None, :]
        relative_velocities = neighbor_velocities - velocity_centroid[:, None, :]

        rx, ry, rz = relative_points.unbind(-1)
        zeros = torch.zeros_like(rx)
        skew = torch.stack(
            (
                torch.stack((zeros, -rz, ry), dim=-1),
                torch.stack((rz, zeros, -rx), dim=-1),
                torch.stack((-ry, rx, zeros), dim=-1),
            ),
            dim=-2,
        )

        weighted_skew = weights[..., None, None] * skew
        hessian = (
            torch.einsum("qkij,qkjl->qil", skew.transpose(-1, -2), weighted_skew)
            + regularization * identity[None]
        )
        rhs = (
            weights[..., None] * _cross(relative_points, relative_velocities)
        ).sum(dim=1)
        if numeric_safe:
            # The Hessian/rhs are built from detached neighbors.  Replacing
            # invalid systems before solve prevents a NaNs from entering the
            # differentiable query path.  This is a numerical fallback, not
            # a replacement for the descriptor's mathematical definition.
            finite_hessian = torch.isfinite(hessian).reshape(
                hessian.shape[0], -1
            ).all(dim=-1)
            finite_rhs = torch.isfinite(rhs).all(dim=-1)
            with torch.no_grad():
                condition = _condition_number_with_fallback(hessian)
            degenerate = (
                ~finite_hessian
                | ~finite_rhs
                | ~torch.isfinite(condition)
                | (condition > condition_max)
            )
            safe_hessian = torch.where(
                degenerate[..., None, None],
                identity[None].expand_as(hessian),
                hessian,
            )
            safe_rhs = torch.where(
                degenerate[..., None],
                torch.zeros_like(rhs),
                rhs,
            )
            omega = torch.linalg.solve(
                safe_hessian, safe_rhs[..., None]
            ).squeeze(-1)
        else:
            omega = torch.linalg.solve(
                hessian, rhs[..., None]
            ).squeeze(-1)
            omega = torch.nan_to_num(
                omega, nan=0.0, posinf=0.0, neginf=0.0
            )

        translation = velocity_centroid + _cross(
            omega, points[query] - point_centroid
        )

        residual_neighbors = relative_velocities - _cross(
            omega[:, None, :], relative_points
        )
        center_mask = neighbors.eq(query[:, None])
        velocity_relative_query = velocities[query] - velocity_centroid
        point_relative_query = points[query] - point_centroid
        residual_query = velocity_relative_query - _cross(
            omega, point_relative_query
        )
        residual_neighbors = torch.where(
            center_mask[..., None],
            residual_query[:, None, :],
            residual_neighbors,
        )
        relative_velocities_for_denominator = torch.where(
            center_mask[..., None],
            velocity_relative_query[:, None, :],
            relative_velocities,
        )

        numerator = (
            weights * residual_neighbors.pow(2).sum(dim=-1)
        ).sum(dim=1)
        denominator = (
            weights * relative_velocities_for_denominator.pow(2).sum(dim=-1)
        ).sum(dim=1)
        if numeric_safe:
            residual_ratio = (numerator / (denominator + eps)).clamp_min(0.0)
            nonrigid = _safe_sqrt(residual_ratio, eps=eps).clamp_max(1.0 - eps)
            rotation_magnitude = (
                _safe_norm(omega, eps=eps, dim=1) * mean_distance[:, 0]
            )
            speed = _safe_norm(translation, eps=eps, dim=1)
        else:
            nonrigid = torch.sqrt(
                numerator / (denominator + eps)
            ).clamp_max(1.0 - eps)
            rotation_magnitude = torch.linalg.norm(omega, dim=1) * mean_distance[:, 0]
            speed = torch.linalg.norm(translation, dim=1)
        output[start:end] = torch.stack(
            (speed, rotation_magnitude, nonrigid), dim=1
        )

    if profiler is not None:
        profiler.record_end("rkd_solve")
    return output


def project_points(points, full_proj_transform):
    homogeneous = torch.cat(
        (points, torch.ones_like(points[:, :1])), dim=1
    )
    clip = homogeneous @ full_proj_transform.transpose(0, 1)
    w = clip[:, 3:4]
    ndc = clip[:, :3] / w.clamp_min(1e-6)
    return ndc, w[:, 0] > 1e-6


def projected_pixel_coordinates(points, camera):
    ndc, valid = project_points(points, camera.full_proj_transform)
    width = float(camera.image_width)
    height = float(camera.image_height)
    pixel_x = (ndc[:, 0] + 1.0) * 0.5 * (width - 1.0)
    pixel_y = (1.0 - ndc[:, 1]) * 0.5 * (height - 1.0)
    valid = (
        valid
        & (ndc[:, 0].abs() <= 1.0)
        & (ndc[:, 1].abs() <= 1.0)
        & (ndc[:, 2] >= -1.0)
        & (ndc[:, 2] <= 1.0)
    )
    return torch.stack((pixel_x, pixel_y), dim=1), valid


def sample_image_bilinear(image, pixel_coordinates, valid):
    if image.shape[0] != 1:
        image = image.mean(dim=0, keepdim=True)
    height, width = image.shape[-2:]
    grid_x = 2.0 * pixel_coordinates[:, 0] / max(width - 1, 1) - 1.0
    grid_y = 2.0 * pixel_coordinates[:, 1] / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)[None, None]
    sampled = F.grid_sample(
        image[None].float(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0, 0]
    return sampled, valid
