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
    query_chunk=8192,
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

    offsets = torch.arange(
        -window, window + 1, device=points.device, dtype=torch.long
    )
    result = torch.empty((n, k), dtype=torch.long, device=points.device)
    center = window

    for start in range(0, n, query_chunk):
        end = min(start + query_chunk, n)
        query = torch.arange(start, end, device=points.device)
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
        distance = (
            candidate_points - points[query, None, :]
        ).pow(2).sum(dim=-1)
        distance = distance.masked_fill(~valid, float("inf"))
        distance[:, center] = 0.0
        candidates = candidates.clone()
        candidates[:, center] = query

        _, topk = torch.topk(distance, k=k, dim=1, largest=False, sorted=True)
        result[start:end] = candidates.gather(1, topk)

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


def rigid_motion_descriptors(
    points,
    velocities,
    k=8,
    resolution=64,
    window=32,
    query_chunk=8192,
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

    knn = voxel_knn_indices(
        points,
        k=k,
        resolution=resolution,
        window=window,
        query_chunk=query_chunk,
    )
    n = points.shape[0]
    output = points.new_empty((n, 3))
    identity = torch.eye(3, dtype=points.dtype, device=points.device)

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
                condition = torch.linalg.cond(hessian)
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
