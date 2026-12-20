#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import numpy as np
import gc
import inspect
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, build_rotation_4d, build_scaling_rotation_4d
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.sh_utils import sh_channels_4d
from utils.motion_utils import (
    projected_pixel_coordinates,
    rigid_motion_descriptors,
    sample_image_bilinear,
    separated_motion_reliability,
    stable_ema_velocity_statistics,
)
import math


def create_adam_optimizer(parameters, **kwargs):
    """Use fused Adam when the installed PyTorch/CUDA combination supports it."""
    supports_fused = (
        torch.cuda.is_available()
        and "fused" in inspect.signature(torch.optim.Adam).parameters
    )
    if supports_fused:
        try:
            return torch.optim.Adam(parameters, fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.Adam(parameters, **kwargs)

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L.transpose(1, 2) @ L
            symm = strip_symmetric(actual_covariance)
            return symm
        
        def build_covariance_from_scaling_rotation_4d(scaling, scaling_modifier, rotation_l, rotation_r, dt=0.0):
            L = build_scaling_rotation_4d(scaling_modifier * scaling, rotation_l, rotation_r)
            actual_covariance = L @ L.transpose(1, 2)
            cov_11 = actual_covariance[:,:3,:3]
            cov_12 = actual_covariance[:,0:3,3:4]
            cov_t = actual_covariance[:,3:4,3:4]
            current_covariance = cov_11 - cov_12 @ cov_12.transpose(1, 2) / cov_t
            symm = strip_symmetric(current_covariance)
            if dt.shape[1] > 1:
                mean_offset = (cov_12.squeeze(-1) / cov_t.squeeze(-1))[:, None, :] * dt[..., None]
                mean_offset = mean_offset[..., None]  # [num_pts, num_time, 3, 1]
            else:
                mean_offset = cov_12.squeeze(-1) / cov_t.squeeze(-1) * dt
            return symm, mean_offset.squeeze(-1)
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        if not self.rot_4d:
            self.covariance_activation = build_covariance_from_scaling_rotation
        else:
            self.covariance_activation = build_covariance_from_scaling_rotation_4d

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree : int, gaussian_dim : int = 3, time_duration: list = [-0.5, 0.5], rot_4d: bool = False, force_sh_3d: bool = False, sh_degree_t : int = 0, coefficient=None):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.coef_optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        
        self.gaussian_dim = gaussian_dim
        self._t = torch.empty(0)
        self._scaling_t = torch.empty(0)
        self.time_duration = time_duration
        self.rot_4d = rot_4d
        self._rotation_r = torch.empty(0)
        self.force_sh_3d = force_sh_3d
        self.t_gradient_accum = torch.empty(0)
        if self.rot_4d or self.force_sh_3d:
            assert self.gaussian_dim == 4
        self.env_map = torch.empty(0)
        
        self.active_sh_degree_t = 0
        self.max_sh_degree_t = sh_degree_t
        
        self.coefficient = coefficient
        self.last_decay_smooth_loss = None
        self.last_uandf_metrics = None
        self.last_active_indices = None
        self.last_current_xyz = None
        self.last_velocity = None
        self._uandf_state_initialized = False
        self._uandf_camera_groups = {}
        self.setup_functions()

    def capture(self):
        if self.gaussian_dim == 3:
            model_args = (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                self.max_radii2D,
                self.xyz_gradient_accum,
                self.denom,
                self.optimizer.state_dict(),
                None if self.coef_optimizer is None else self.coef_optimizer.state_dict(),
                self.spatial_lr_scale,
                None if self.coefficient is None else self.coefficient.state_dict(),
            )
            return model_args
        elif self.gaussian_dim == 4:
            model_args = (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                self.max_radii2D,
                self.xyz_gradient_accum,
                self.t_gradient_accum,
                self.denom,
                self.optimizer.state_dict(),
                None if self.coef_optimizer is None else self.coef_optimizer.state_dict(),
                self.spatial_lr_scale,
                self._t,
                self._scaling_t,
                self._rotation_r,
                self.rot_4d,
                self.env_map,
                self.active_sh_degree_t,
                None if self.coefficient is None else self.coefficient.state_dict(),
            )
            return self._append_uandf_state(model_args)
    
    def restore(self, model_args, training_args):
        model_args = list(model_args)
        uandf_state = model_args[21] if len(model_args) > 21 else None
        if self.gaussian_dim == 3:
            (self.active_sh_degree, 
            self._xyz, 
            self._features_dc, 
            self._features_rest,
            self._scaling, 
            self._rotation, 
            self._opacity,
            self.max_radii2D, 
            xyz_gradient_accum, 
            denom,
            opt_dict, 
            coef_opt_dict,
            self.spatial_lr_scale,
            coefficient_dict) = model_args[:14]
        elif self.gaussian_dim == 4:
            (self.active_sh_degree, 
            self._xyz, 
            self._features_dc, 
            self._features_rest,
            self._scaling, 
            self._rotation, 
            self._opacity,
            self.max_radii2D, 
            xyz_gradient_accum, 
            t_gradient_accum,
            denom,
            opt_dict, 
            coef_opt_dict,
            self.spatial_lr_scale,
            self._t,
            self._scaling_t,
            self._rotation_r,
            self.rot_4d,
            self.env_map,
            self.active_sh_degree_t,
            coefficient_dict) = model_args[:21]
            
        if training_args is not None:
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.t_gradient_accum = t_gradient_accum
            self.denom = denom
            self.optimizer.load_state_dict(opt_dict)
            
            if coefficient_dict is not None and self.coefficient is not None:
                self.coefficient.load_state_dict(coefficient_dict)
                
            if self.coef_optimizer is not None:
                self.coef_optimizer.load_state_dict(coef_opt_dict)
        elif coefficient_dict is not None and self.coefficient is not None:
            self.coefficient.load_state_dict(coefficient_dict)

        self._ensure_uandf_state(self.get_xyz.shape[0])
        if uandf_state is not None and self._uandf_state_initialized:
            self._load_uandf_state(uandf_state)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_scaling_t(self):
        return self.scaling_activation(self._scaling_t)
    
    @property
    def get_scaling_xyzt(self):
        return self.scaling_activation(torch.cat([self._scaling, self._scaling_t], dim = 1))
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_rotation_r(self):
        return self.rotation_activation(self._rotation_r)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_t(self):
        return self._t
    
    @property
    def get_xyzt(self):
        return torch.cat([self._xyz, self._t], dim = 1)
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_max_sh_channels(self):
        if self.gaussian_dim == 3 or self.force_sh_3d:
            return (self.max_sh_degree+1)**2
        elif self.gaussian_dim == 4 and self.max_sh_degree_t == 0:
            return sh_channels_4d[self.max_sh_degree]
        elif self.gaussian_dim == 4 and self.max_sh_degree_t > 0:
            return (self.max_sh_degree+1)**2 * (self.max_sh_degree_t + 1)
    
    def get_cov_t(self, scaling_modifier=1, mask=None):
        scaling = self.get_scaling_xyzt
        rotation = self._rotation
        rotation_r = self._rotation_r
        if mask is not None:
            scaling = scaling[mask]
            rotation = rotation[mask]
            rotation_r = rotation_r[mask]
        if self.rot_4d:
            L = build_scaling_rotation_4d(scaling_modifier * scaling, rotation, rotation_r)
            actual_covariance = L @ L.transpose(1, 2)
            return actual_covariance[:,3,3].unsqueeze(1)
        else:
            scaling_t = self.get_scaling_t
            if mask is not None:
                scaling_t = scaling_t[mask]
            return scaling_t * scaling_modifier

    def get_marginal_t(self, timestamp, scaling_modifier=1, mask=None):
        sigma = self.get_cov_t(scaling_modifier, mask=mask)
        if mask is None:
            t = self.get_t
        else:
            t = self.get_t[mask]
        return torch.exp(-0.5*(t-timestamp)**2/sigma)

    def get_motion_descriptors(self, timestamp, mask=None, iteration=-1):
        """Return current Gaussian centers, analytic velocities and local divergence.

        All quantities are derived from the 4D Gaussian parameters. The local
        divergence uses a differentiable velocity aggregation over an adaptive
        voxel neighborhood, which avoids an external nearest-neighbor dependency.
        """
        if mask is not None:
            selector = mask.reshape(-1)
            if selector.dtype == torch.bool:
                selector = torch.where(selector)[0]
            xyz = self._xyz[selector]
            t = self._t[selector]
            scaling = self.get_scaling_xyzt[selector]
            if self.rot_4d:
                rotation_l = self._rotation[selector]
                rotation_r = self._rotation_r[selector]
        else:
            xyz = self._xyz
            t = self._t
            scaling = self.get_scaling_xyzt
            if self.rot_4d:
                rotation_l = self._rotation
                rotation_r = self._rotation_r

        if self.rot_4d:
            L = build_scaling_rotation_4d(scaling, rotation_l, rotation_r)
            covariance = L @ L.transpose(1, 2)
            cov_space_time = covariance[:, :3, 3:4]
            cov_time = torch.clamp_min(covariance[:, 3:4, 3:4], 1e-8)
            velocity = (cov_space_time / cov_time).squeeze(-1)
            delta_t = timestamp - t
            current_xyz = xyz + velocity * delta_t
        else:
            velocity = torch.zeros_like(xyz)
            delta_t = timestamp - t
            current_xyz = xyz

        use_rkd = bool(getattr(self.coefficient, "use_rkd", False))
        if use_rkd:
            knn_profiler = getattr(self.coefficient, "rkd_profiler", None)
            if (
                knn_profiler is not None
                and knn_profiler.should_profile(iteration)
            ):
                temporal_active = (
                    self.get_marginal_t(timestamp)[:, 0] > 0.05
                ).sum().item()
                if not knn_profiler.begin(
                    iteration,
                    self._xyz.shape[0],
                    int(temporal_active),
                    current_xyz.shape[0],
                    getattr(self.coefficient, "rkd_knn_k", 8),
                    getattr(
                        self.coefficient,
                        "rkd_knn_mode",
                        "legacy_window",
                    ),
                ):
                    knn_profiler = None
                else:
                    knn_profiler.record_start("total_knn")
            else:
                knn_profiler = None
            motion = rigid_motion_descriptors(
                current_xyz,
                velocity,
                k=getattr(self.coefficient, "rkd_knn_k", 8),
                resolution=getattr(self.coefficient, "voxel_resolution", 64),
                window=getattr(self.coefficient, "rkd_knn_window", 32),
                query_chunk=getattr(self.coefficient, "rkd_query_chunk", 32768),
                knn_mode=getattr(
                    self.coefficient, "rkd_knn_mode", "legacy_window"
                ),
                knn_resolution=getattr(
                    self.coefficient, "rkd_knn_resolution", 256
                ),
                knn_radius=getattr(self.coefficient, "rkd_knn_radius", 1),
                knn_candidate_block=getattr(
                    self.coefficient, "rkd_knn_candidate_block", 4096
                ),
                knn_robust_quantile=getattr(
                    self.coefficient, "rkd_knn_robust_quantile", 0.001
                ),
                regularization=getattr(
                    self.coefficient, "rkd_regularization", 1e-4
                ),
                numeric_safe=bool(
                    getattr(self.coefficient, "rkd_numeric_safe", False)
                ),
                condition_max=float(
                    getattr(self.coefficient, "rkd_condition_max", 1e8)
                ),
                profiler=knn_profiler,
            )
            if knn_profiler is not None:
                knn_profiler.record_end("total_knn")
                knn_profiler.finish()
        else:
            speed = torch.linalg.norm(velocity, dim=1, keepdim=True)
            divergence = torch.zeros_like(speed)

            if current_xyz.shape[0] > 1:
                resolution = getattr(self.coefficient, "voxel_resolution", 64)
                xyz_min = current_xyz.min(dim=0, keepdim=True).values
                xyz_max = current_xyz.max(dim=0, keepdim=True).values
                xyz_norm = (current_xyz - xyz_min) / (xyz_max - xyz_min + 1e-6)
                xyz_bin = torch.clamp(
                    torch.floor(xyz_norm * (resolution - 1)).long(),
                    0,
                    resolution - 1,
                )
                cell_code = (
                    xyz_bin[:, 0] * resolution * resolution
                    + xyz_bin[:, 1] * resolution
                    + xyz_bin[:, 2]
                )
                _, inverse, counts = torch.unique(
                    cell_code, return_inverse=True, return_counts=True
                )
                cell_velocity = current_xyz.new_zeros((counts.shape[0], 3))
                cell_velocity = cell_velocity.index_add(0, inverse, velocity)
                cell_velocity = cell_velocity / counts.to(velocity.dtype)[:, None]
                cell_velocity = cell_velocity[inverse]
                divergence = torch.linalg.norm(
                    velocity - cell_velocity, dim=1, keepdim=True
                )
                divergence = divergence / (
                    speed
                    + torch.linalg.norm(cell_velocity, dim=1, keepdim=True)
                    + 1e-6
                )
            motion = torch.cat((speed, divergence), dim=1)

        delta_t = delta_t / (self.time_duration[1] - self.time_duration[0] + 1e-6)
        motion = torch.cat((delta_t, motion), dim=1)
        self.last_uandf_nonrigid = motion[:, 3:4] if use_rkd else motion[:, 2:3]
        return current_xyz, velocity, motion

    def uandf_enabled(self):
        return self.coefficient is not None and bool(
            getattr(self.coefficient, "use_uandf", False)
        )

    def _uses_stable_uandf_velocity(self):
        return bool(
            getattr(
                self.coefficient,
                "uandf_fp32_velocity_stats",
                False,
            )
            or getattr(
                self.coefficient,
                "uandf_confidence_mode",
                "legacy",
            )
            == "separated_motion"
        )

    def configure_ua_cameras(self, cameras):
        if not self.uandf_enabled():
            return
        groups = {}
        for camera in cameras:
            key = round(float(camera.timestamp), 6)
            groups.setdefault(key, []).append(
                {
                    "full_proj_transform": camera.full_proj_transform.detach().to(
                        self._xyz.device
                    ),
                    "width": camera.image_width,
                    "height": camera.image_height,
                }
            )
        self._uandf_camera_groups = groups

    def _ensure_uandf_state(self, num_points):
        if not self.uandf_enabled():
            return
        num_points = int(num_points)
        if (
            self._uandf_state_initialized
            and self._uandf_velocity_ema.shape[0] == num_points
        ):
            return
        device = self._xyz.device
        stable_velocity = self._uses_stable_uandf_velocity()
        velocity_dtype = torch.float32 if stable_velocity else torch.float16
        self._uandf_velocity_ema = torch.zeros(
            (num_points, 3), dtype=velocity_dtype, device=device
        )
        if stable_velocity:
            self._uandf_velocity_var = torch.zeros(
                (num_points, 3), dtype=torch.float32, device=device
            )
            if (
                getattr(
                    self.coefficient,
                    "uandf_confidence_mode",
                    "legacy",
                )
                == "separated_motion"
            ):
                self._uandf_velocity_prev = torch.zeros(
                    (num_points, 3), dtype=torch.float32, device=device
                )
                self._uandf_velocity_innovation_ema = torch.zeros(
                    (num_points, 1), dtype=torch.float32, device=device
                )
        else:
            self._uandf_velocity_ema_sq = torch.zeros(
                (num_points, 3), dtype=torch.float16, device=device
            )
        self._uandf_photo_residual_ema = torch.full(
            (num_points, 1),
            float(getattr(self.coefficient, "photo_residual_init", 0.01)),
            dtype=torch.float16,
            device=device,
        )
        self._uandf_visibility_support = torch.full(
            (num_points, 1),
            float(getattr(self.coefficient, "visibility_support_init", 0.75)),
            dtype=torch.float16,
            device=device,
        )
        self._uandf_initialized = torch.zeros(
            (num_points, 1), dtype=torch.bool, device=device
        )
        self._uandf_state_initialized = True

    def _append_uandf_state(self, model_args):
        if not self.uandf_enabled():
            return model_args
        state = {}
        if self._uandf_state_initialized:
            state = {
                "velocity_ema": self._uandf_velocity_ema,
                "photo_residual_ema": self._uandf_photo_residual_ema,
                "visibility_support": self._uandf_visibility_support,
                "initialized": self._uandf_initialized,
            }
            if self._uses_stable_uandf_velocity():
                state["velocity_variance"] = self._uandf_velocity_var
                if (
                    getattr(
                        self.coefficient,
                        "uandf_confidence_mode",
                        "legacy",
                    )
                    == "separated_motion"
                ):
                    state["velocity_prev"] = self._uandf_velocity_prev
                    state["velocity_innovation_ema"] = (
                        self._uandf_velocity_innovation_ema
                    )
            else:
                state["velocity_ema_sq"] = self._uandf_velocity_ema_sq
        return tuple(model_args) + (state,)

    def _load_uandf_state(self, state):
        if not state or not self._uandf_state_initialized:
            return
        with torch.no_grad():
            self._uandf_velocity_ema.copy_(
                state["velocity_ema"].to(
                    self._uandf_velocity_ema.device,
                    self._uandf_velocity_ema.dtype,
                )
            )
            if self._uses_stable_uandf_velocity():
                if "velocity_variance" not in state:
                    raise RuntimeError(
                        "FP32 UA-NDF velocity statistics require "
                        "checkpoint key 'velocity_variance'"
                    )
                self._uandf_velocity_var.copy_(
                    state["velocity_variance"].to(
                        self._uandf_velocity_var.device,
                        self._uandf_velocity_var.dtype,
                    )
                )
                if (
                    getattr(
                        self.coefficient,
                        "uandf_confidence_mode",
                        "legacy",
                    )
                    == "separated_motion"
                ):
                    if (
                        "velocity_prev" not in state
                        or "velocity_innovation_ema" not in state
                    ):
                        raise RuntimeError(
                            "Separated UA-NDF confidence requires "
                            "velocity_prev and velocity_innovation_ema"
                        )
                    self._uandf_velocity_prev.copy_(
                        state["velocity_prev"].to(
                            self._uandf_velocity_prev.device,
                            self._uandf_velocity_prev.dtype,
                        )
                    )
                    self._uandf_velocity_innovation_ema.copy_(
                        state["velocity_innovation_ema"].to(
                            self._uandf_velocity_innovation_ema.device,
                            self._uandf_velocity_innovation_ema.dtype,
                        )
                    )
            else:
                if "velocity_ema_sq" not in state:
                    raise RuntimeError(
                        "Legacy UA-NDF velocity statistics require "
                        "checkpoint key 'velocity_ema_sq'"
                    )
                self._uandf_velocity_ema_sq.copy_(
                    state["velocity_ema_sq"].to(
                        self._uandf_velocity_ema_sq.device,
                        self._uandf_velocity_ema_sq.dtype,
                    )
                )
            self._uandf_photo_residual_ema.copy_(
                state["photo_residual_ema"].to(
                    self._uandf_photo_residual_ema.device,
                    self._uandf_photo_residual_ema.dtype,
                )
            )
            self._uandf_visibility_support.copy_(
                state["visibility_support"].to(
                    self._uandf_visibility_support.device,
                    self._uandf_visibility_support.dtype,
                )
            )
            self._uandf_initialized.copy_(
                state["initialized"].to(
                    self._uandf_initialized.device,
                    self._uandf_initialized.dtype,
                )
            )

    def _extend_uandf_state(self, parent_indices=None):
        if not self._uandf_state_initialized:
            return
        old_size = self._uandf_velocity_ema.shape[0]
        new_size = self._xyz.shape[0]
        if new_size <= old_size:
            return
        count = new_size - old_size
        with torch.no_grad():
            if parent_indices is None:
                parent_indices = torch.zeros(
                    count, dtype=torch.long, device=self._xyz.device
                )
                valid = torch.zeros_like(parent_indices, dtype=torch.bool)
            else:
                parent_indices = parent_indices.to(
                    self._xyz.device, dtype=torch.long
                )
                valid = torch.ones_like(parent_indices, dtype=torch.bool)

            def extend(buffer, default):
                copied = buffer[parent_indices].clone()
                if not valid.all():
                    copied[~valid] = default
                return torch.cat((buffer, copied), dim=0)

            self._uandf_velocity_ema = extend(
                self._uandf_velocity_ema, 0.0
            )
            if self._uses_stable_uandf_velocity():
                self._uandf_velocity_var = extend(
                    self._uandf_velocity_var, 0.0
                )
                if (
                    getattr(
                        self.coefficient,
                        "uandf_confidence_mode",
                        "legacy",
                    )
                    == "separated_motion"
                ):
                    self._uandf_velocity_prev = extend(
                        self._uandf_velocity_prev, 0.0
                    )
                    self._uandf_velocity_innovation_ema = extend(
                        self._uandf_velocity_innovation_ema, 0.0
                    )
            else:
                self._uandf_velocity_ema_sq = extend(
                    self._uandf_velocity_ema_sq, 0.0
                )
            self._uandf_photo_residual_ema = extend(
                self._uandf_photo_residual_ema,
                float(getattr(self.coefficient, "photo_residual_init", 0.01)),
            )
            self._uandf_visibility_support = extend(
                self._uandf_visibility_support,
                float(getattr(self.coefficient, "visibility_support_init", 0.75)),
            )
            self._uandf_initialized = extend(
                self._uandf_initialized, False
            )

    def _prune_uandf_state(self, keep_mask):
        if not self._uandf_state_initialized:
            return
        self._uandf_velocity_ema = self._uandf_velocity_ema[keep_mask]
        if self._uses_stable_uandf_velocity():
            self._uandf_velocity_var = self._uandf_velocity_var[keep_mask]
            if (
                getattr(
                    self.coefficient,
                    "uandf_confidence_mode",
                    "legacy",
                )
                == "separated_motion"
            ):
                self._uandf_velocity_prev = self._uandf_velocity_prev[keep_mask]
                self._uandf_velocity_innovation_ema = (
                    self._uandf_velocity_innovation_ema[keep_mask]
                )
        else:
            self._uandf_velocity_ema_sq = self._uandf_velocity_ema_sq[keep_mask]
        self._uandf_photo_residual_ema = self._uandf_photo_residual_ema[keep_mask]
        self._uandf_visibility_support = self._uandf_visibility_support[keep_mask]
        self._uandf_initialized = self._uandf_initialized[keep_mask]

    @torch.no_grad()
    def get_uandf_confidence(self, indices, iteration):
        if not self.uandf_enabled():
            return None, {}
        indices = indices.reshape(-1).long()
        self._ensure_uandf_state(self.get_xyz.shape[0])
        if indices.numel() == 0:
            empty = self.get_xyz.new_ones((0, 1))
            return empty, {
                "confidence_raw": empty,
                "visibility": empty,
                "stability": empty,
                "photometric": empty,
                "motion_reliability": empty,
                "motion_innovation": empty,
                "uandf_gate": empty,
            }

        visibility = self._uandf_visibility_support[indices].float().clamp(0, 1)
        photo_residual = self._uandf_photo_residual_ema[indices].float()
        velocity_mean = self._uandf_velocity_ema[indices].float()
        if self._uses_stable_uandf_velocity():
            velocity_var = self._uandf_velocity_var[indices].float().clamp_min(0.0)
        else:
            velocity_sq = self._uandf_velocity_ema_sq[indices].float()
            velocity_var = (
                velocity_sq - velocity_mean.pow(2)
            ).clamp_min(0.0)
        velocity_std = torch.linalg.norm(
            torch.sqrt(velocity_var), dim=1, keepdim=True
        )
        mean_speed = torch.linalg.norm(velocity_mean, dim=1, keepdim=True)

        visibility_floor = float(
            getattr(self.coefficient, "uandf_visibility_floor", 0.05)
        )
        photo_gamma = float(
            getattr(self.coefficient, "uandf_photo_gamma", 10.0)
        )
        stability_gamma = float(
            getattr(self.coefficient, "uandf_stability_gamma", 1.0)
        )
        stability_deadzone = float(
            getattr(self.coefficient, "uandf_stability_deadzone", 0.05)
        )
        speed_floor = float(
            getattr(self.coefficient, "uandf_speed_floor", 1e-3)
        )

        visibility_score = visibility_floor + (1.0 - visibility_floor) * visibility
        photometric_score = torch.exp(
            -photo_gamma * photo_residual
        ).clamp(0.0, 1.0)
        relative_drift = velocity_std / (mean_speed + speed_floor)
        stability_score = torch.exp(
            -stability_gamma
            * torch.clamp_min(relative_drift - stability_deadzone, 0.0)
        ).clamp(0.0, 1.0)
        confidence_mode = getattr(
            self.coefficient, "uandf_confidence_mode", "legacy"
        )
        if confidence_mode == "separated_motion":
            motion_innovation = self._uandf_velocity_innovation_ema[
                indices
            ].float().clamp_min(0.0)
            motion_reliability = separated_motion_reliability(
                velocity_mean,
                motion_innovation,
                speed_floor=speed_floor,
                gamma=stability_gamma,
            )
            confidence = motion_reliability
        elif confidence_mode == "legacy":
            motion_innovation = torch.zeros_like(mean_speed)
            motion_reliability = stability_score
            confidence = (
                visibility_score * photometric_score * stability_score
            ).clamp_min(1e-8).pow(1.0 / 3.0)
        else:
            raise ValueError(
                f"Unknown UA-NDF confidence mode: {confidence_mode}"
            )
        gate = float(self.coefficient.uandf_gate(iteration))
        effective = confidence * gate
        factors = {
            "confidence_raw": confidence,
            "visibility": visibility_score,
            "stability": stability_score,
            "photometric": photometric_score,
            "motion_reliability": motion_reliability,
            "motion_innovation": motion_innovation,
            "uandf_gate": torch.full_like(confidence, gate),
        }
        return effective, factors

    @torch.no_grad()
    def update_uandf_statistics(
        self,
        active_indices,
        rendered_image,
        ground_truth,
        viewpoint_camera,
    ):
        if not self.uandf_enabled() or active_indices is None:
            return
        active_indices = active_indices.reshape(-1).long()
        if active_indices.numel() == 0 or self.last_current_xyz is None:
            return
        self._ensure_uandf_state(self.get_xyz.shape[0])
        current_xyz = self.last_current_xyz.detach()
        velocity = self.last_velocity.detach()

        timestamp_key = round(float(viewpoint_camera.timestamp), 6)
        cameras = self._uandf_camera_groups.get(timestamp_key)
        if not cameras:
            cameras = [
                {
                    "full_proj_transform": viewpoint_camera.full_proj_transform.detach(),
                    "width": viewpoint_camera.image_width,
                    "height": viewpoint_camera.image_height,
                }
            ]

        temporal = self.get_marginal_t(
            viewpoint_camera.timestamp, mask=active_indices
        )
        opacity = self.get_opacity[active_indices]
        alpha = opacity * temporal
        visible_votes = torch.zeros(
            (active_indices.numel(), 1),
            dtype=torch.float32,
            device=current_xyz.device,
        )
        visibility_threshold = float(
            getattr(self.coefficient, "uandf_visibility_threshold", 0.01)
        )
        for camera in cameras:
            camera_view = type(
                "ProjectionCamera",
                (),
                {
                    "full_proj_transform": camera["full_proj_transform"],
                    "image_width": camera["width"],
                    "image_height": camera["height"],
                },
            )()
            _, valid = projected_pixel_coordinates(current_xyz, camera_view)
            visible_votes += (
                valid[:, None] & (alpha > visibility_threshold)
            ).float()
        visibility_support = visible_votes / float(len(cameras))

        residual = (
            rendered_image.detach().float()
            - ground_truth.detach().float()
        ).abs().mean(dim=0, keepdim=True)
        pixels, pixel_valid = projected_pixel_coordinates(
            current_xyz, viewpoint_camera
        )
        sampled_residual, sample_valid = sample_image_bilinear(
            residual, pixels, pixel_valid
        )
        photometric_valid = pixel_valid & sample_valid

        ema = float(getattr(self.coefficient, "uncertainty_ema", 0.9))
        initialized = self._uandf_initialized[active_indices]

        old_mean = self._uandf_velocity_ema[active_indices].float()
        alpha = 1.0 - ema
        stable_velocity = self._uses_stable_uandf_velocity()
        if stable_velocity:
            old_var = self._uandf_velocity_var[active_indices].float()
            separated_motion = (
                getattr(
                    self.coefficient,
                    "uandf_confidence_mode",
                    "legacy",
                )
                == "separated_motion"
            )
            if separated_motion:
                old_prev = self._uandf_velocity_prev[active_indices].float()
                old_innovation = (
                    self._uandf_velocity_innovation_ema[
                        active_indices
                    ].float()
                )
            else:
                old_prev = velocity
                old_innovation = torch.zeros(
                    (velocity.shape[0], 1),
                    dtype=torch.float32,
                    device=velocity.device,
                )
            (
                new_mean,
                new_var,
                new_innovation,
                _,
            ) = stable_ema_velocity_statistics(
                old_mean,
                old_var,
                old_prev,
                old_innovation,
                velocity,
                initialized,
                ema,
            )
        else:
            new_mean = ema * old_mean + alpha * velocity
            new_mean = torch.where(initialized, new_mean, velocity)
            old_sq = self._uandf_velocity_ema_sq[active_indices].float()
            new_sq = ema * old_sq + alpha * velocity.pow(2)
            new_sq = torch.where(initialized, new_sq, velocity.pow(2))

        old_photo = self._uandf_photo_residual_ema[active_indices].float()
        update = photometric_valid[:, None]
        new_photo = ema * old_photo + (1.0 - ema) * sampled_residual[:, None]
        new_photo = torch.where(
            update, torch.where(initialized, new_photo, sampled_residual[:, None]), old_photo
        )

        old_visibility = self._uandf_visibility_support[active_indices].float()
        new_visibility = (
            ema * old_visibility + (1.0 - ema) * visibility_support
        )
        new_visibility = torch.where(
            initialized, new_visibility, visibility_support
        )

        mean_dtype = torch.float32 if stable_velocity else torch.float16
        self._uandf_velocity_ema[active_indices] = new_mean.to(mean_dtype)
        if stable_velocity:
            self._uandf_velocity_var[active_indices] = new_var.to(torch.float32)
            if (
                getattr(
                    self.coefficient,
                    "uandf_confidence_mode",
                    "legacy",
                )
                == "separated_motion"
            ):
                self._uandf_velocity_innovation_ema[
                    active_indices
                ] = new_innovation.to(torch.float32)
                self._uandf_velocity_prev[active_indices] = velocity.to(
                    torch.float32
                )
        else:
            self._uandf_velocity_ema_sq[active_indices] = new_sq.to(torch.float16)
        self._uandf_photo_residual_ema[active_indices] = new_photo.to(torch.float16)
        self._uandf_visibility_support[active_indices] = new_visibility.to(
            torch.float16
        )
        self._uandf_initialized[active_indices] = True
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)
    
    def get_current_covariance_and_mean_offset(self, scaling_modifier=1, timestamp=0.0, mask=None):
        scaling = self.get_scaling_xyzt
        rotation = self._rotation
        rotation_r = self._rotation_r
        t = self.get_t
        if mask is not None:
            scaling = scaling[mask]
            rotation = rotation[mask]
            rotation_r = rotation_r[mask]
            t = t[mask]
        return self.covariance_activation(
            scaling,
            scaling_modifier,
            rotation,
            rotation_r,
            dt=timestamp - t,
        )

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))

        if self.active_sh_degree > 0:
            for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
               l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l
 
    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
            
        rot_r_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot_r")]
        rot_r_names = sorted(rot_r_names, key = lambda x: int(x.split('_')[-1]))
        rot_rs = np.zeros((xyz.shape[0], len(rot_r_names)))
        for idx, attr_name in enumerate(rot_r_names):
            rot_rs[:, idx] = np.asarray(plydata.elements[0][attr_name])
        t_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("t")]
        t_names = sorted(t_names, key = lambda x: int(x.split('_')[-1]))
        ts = np.zeros((xyz.shape[0], len(t_names)))
        for idx, attr_name in enumerate(t_names):
            ts[:, idx] = np.asarray(plydata.elements[0][attr_name])
            
        scaling_t_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_t")]
        scaling_t_names = sorted(scaling_t_names, key = lambda x: int(x.split('_')[-1]))
        scaling_ts = np.zeros((xyz.shape[0], len(scaling_t_names)))
        for idx, attr_name in enumerate(scaling_t_names):
            scaling_ts[:, idx] = np.asarray(plydata.elements[0][attr_name])
            
        if self.gaussian_dim == 4:
            t = torch.tensor(ts, dtype=torch.float, device="cuda")
            scaling_t = torch.tensor(scaling_ts, dtype=torch.float, device="cuda")
            rot_r = torch.tensor(rot_rs, dtype=torch.float, device="cuda")
            self._t = nn.Parameter(t.requires_grad_(True))
            self._scaling_t = nn.Parameter(scaling_t.requires_grad_(True))
            self._rotation_r = nn.Parameter(rot_r.requires_grad_(True))
            
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree
        
    def save_ply(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        xyz = self._xyz.detach().cpu().numpy()
        scaling = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        opacity = self._opacity.detach().cpu().numpy()

        normals = np.zeros_like(xyz)

        t = self._t.detach().cpu().numpy()
        scaling_t = self._scaling_t.detach().cpu().numpy()
        rotation_r = self._rotation_r.detach().cpu().numpy()
        
        sh_degree = self.active_sh_degree
        sh_channels = (sh_degree + 1) ** 2
        feature_rest = self._features_rest[:, :sh_channels - 1, :]

        f_dc = self._features_dc.transpose(1, 2).flatten(start_dim=1).detach().cpu().numpy()
        f_rest = feature_rest.transpose(1, 2).flatten(start_dim=1).detach().cpu().numpy()

        attributes = np.concatenate(
            [xyz, normals, f_dc, f_rest, opacity, scaling, rotation, t, scaling_t, rotation_r],
            axis=1
        )
        
        def construct_list_of_attributes(gaussians):
            l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
            # All channels except the 3 DC
            for i in range(f_dc.shape[1]):
                l.append('f_dc_{}'.format(i))
            for i in range(f_rest.shape[1]):
                l.append('f_rest_{}'.format(i))
            l.append('opacity')
            for i in range(gaussians._scaling.shape[1]):
                l.append('scale_{}'.format(i))
            for i in range(gaussians._rotation.shape[1]):
                l.append('rot_{}'.format(i))
            l.append('t')
            l.append('scale_t')
            for i in range(gaussians._rotation_r.shape[1]):
                l.append('rot_r_{}'.format(i))
            return l
        
        dtype_full = [(name, 'f4') for name in construct_list_of_attributes(self)]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))

        el = PlyElement.describe(elements, 'vertex')
        ply_data = PlyData([el])
        ply_data.write(path)
      
    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
        elif self.max_sh_degree_t and self.active_sh_degree_t < self.max_sh_degree_t:
            self.active_sh_degree_t += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, redundant_ratio = 0.2):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, self.get_max_sh_channels)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0
        if self.gaussian_dim == 4:
            if pcd.time is None:
                fused_times = (torch.rand(fused_point_cloud.shape[0], 1, device="cuda") * (1.0 + redundant_ratio) - (redundant_ratio / 2.0)) * (self.time_duration[1] - self.time_duration[0]) + self.time_duration[0]
                print(f"No time information provided, using random time values with redundant ratio {redundant_ratio}.")
            else:
                fused_times = torch.from_numpy(pcd.time).cuda().float()
            
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        if self.gaussian_dim == 4:
            # dist_t = torch.clamp_min(distCUDA2(fused_times.repeat(1,3)), 1e-10)[...,None]
            dist_t = torch.zeros_like(fused_times, device="cuda") + (self.time_duration[1] - self.time_duration[0]) / 5
            scales_t = torch.log(torch.sqrt(dist_t))
            if self.rot_4d:
                rots_r = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
                rots_r[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        if self.gaussian_dim == 4:
            self._t = nn.Parameter(fused_times.requires_grad_(True))
            self._scaling_t = nn.Parameter(scales_t.requires_grad_(True))
            if self.rot_4d:
                self._rotation_r = nn.Parameter(rots_r.requires_grad_(True))

    def create_from_pth(self, path, spatial_lr_scale):
        assert self.gaussian_dim == 4 and self.rot_4d
        self.spatial_lr_scale = spatial_lr_scale
        init_4d_gaussian = torch.load(path)
        fused_point_cloud = init_4d_gaussian['xyz'].cuda()
        features_dc = init_4d_gaussian['features_dc'].cuda()
        features_rest = init_4d_gaussian['features_rest'].cuda()
        fused_times = init_4d_gaussian['t'].cuda()
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        scales = init_4d_gaussian['scaling'].cuda()
        rots = init_4d_gaussian['rotation'].cuda()
        scales_t = init_4d_gaussian['scaling_t'].cuda()
        rots_r = init_4d_gaussian['rotation_r'].cuda()

        opacities = init_4d_gaussian['opacity'].cuda()
        
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features_dc.transpose(1, 2).requires_grad_(True))
        self._features_rest = nn.Parameter(features_rest.transpose(1, 2).requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        self._t = nn.Parameter(fused_times.requires_grad_(True))
        self._scaling_t = nn.Parameter(scales_t.requires_grad_(True))
        self._rotation_r = nn.Parameter(rots_r.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]
        if self.gaussian_dim == 4: # TODO: tune time_lr_scale
            if training_args.position_t_lr_init < 0:
                training_args.position_t_lr_init = training_args.position_lr_init
            self.t_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
            l.append({'params': [self._t], 'lr': training_args.position_t_lr_init * self.spatial_lr_scale, "name": "t"})
            l.append({'params': [self._scaling_t], 'lr': training_args.scaling_lr, "name": "scaling_t"})
            if self.rot_4d:
                l.append({'params': [self._rotation_r], 'lr': training_args.rotation_lr, "name": "rotation_r"})
        
        if self.coefficient is not None:
            self.coef_optimizer = create_adam_optimizer(
                self.coefficient.parameters(),
                lr=training_args.coefficient_lr,
                eps=1e-15,
                weight_decay=training_args.coefficient_weight_decay,
            )
        
        self.optimizer = create_adam_optimizer(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self._ensure_uandf_state(self.get_xyz.shape[0])

    def _finite_tensor_failure(self, name, value):
        if not torch.is_tensor(value) or not torch.is_floating_point(value):
            return None
        bad = int((~torch.isfinite(value)).sum())
        if bad == 0:
            return None
        return {
            "name": name,
            "nonfinite": bad,
            "total": int(value.numel()),
        }

    def finite_state_report(self, include_optimizer=True, include_gradients=False):
        """Return a read-only finite-state report for training diagnostics."""
        failures = []
        parameter_names = (
            "_xyz",
            "_features_dc",
            "_features_rest",
            "_scaling",
            "_rotation",
            "_opacity",
            "_t",
            "_scaling_t",
            "_rotation_r",
            "max_radii2D",
            "xyz_gradient_accum",
            "t_gradient_accum",
            "denom",
        )
        if self._uandf_state_initialized:
            parameter_names += (
                "_uandf_velocity_ema",
                "_uandf_photo_residual_ema",
                "_uandf_visibility_support",
            )
            if self._uses_stable_uandf_velocity():
                parameter_names += ("_uandf_velocity_var",)
                if (
                    getattr(
                        self.coefficient,
                        "uandf_confidence_mode",
                        "legacy",
                    )
                    == "separated_motion"
                ):
                    parameter_names += (
                        "_uandf_velocity_prev",
                        "_uandf_velocity_innovation_ema",
                    )
            else:
                parameter_names += ("_uandf_velocity_ema_sq",)

        for name in parameter_names:
            failure = self._finite_tensor_failure(name, getattr(self, name, None))
            if failure:
                failures.append(failure)

        if include_gradients:
            for name in parameter_names:
                parameter = getattr(self, name, None)
                if not torch.is_tensor(parameter):
                    continue
                failure = self._finite_tensor_failure(
                    "grad:" + name, parameter.grad
                )
                if failure:
                    failures.append(failure)
            if self.coefficient is not None:
                for name, parameter in self.coefficient.named_parameters():
                    failure = self._finite_tensor_failure(
                        "coefficient_grad:" + name, parameter.grad
                    )
                    if failure:
                        failures.append(failure)

        if include_optimizer:
            optimizers = (
                ("optimizer", self.optimizer),
                ("coef_optimizer", self.coef_optimizer),
            )
            for optimizer_name, optimizer in optimizers:
                if optimizer is None:
                    continue
                group_names = {}
                for group in optimizer.param_groups:
                    group_name = group.get("name", "parameter")
                    for parameter in group.get("params", []):
                        group_names[id(parameter)] = group_name
                for parameter, state in optimizer.state.items():
                    group_name = group_names.get(id(parameter), "parameter")
                    for state_name, value in state.items():
                        failure = self._finite_tensor_failure(
                            f"{optimizer_name}:{group_name}:{state_name}", value
                        )
                        if failure:
                            failures.append(failure)

        return {
            "ok": not failures,
            "failures": failures,
        }

    def assert_finite_state(
        self,
        iteration=None,
        stage="",
        include_optimizer=True,
        include_gradients=False,
    ):
        report = self.finite_state_report(
            include_optimizer=include_optimizer,
            include_gradients=include_gradients,
        )
        if report["ok"]:
            return report
        location = f"iteration={iteration} stage={stage}".strip()
        raise FloatingPointError(
            f"Non-finite Gaussian state at {location}: {report['failures']}"
        )

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr
            # if param_group["name"] == "t" and self.gaussian_dim == 4:
            #     lr = self.xyz_scheduler_args(iteration)
            #     param_group['lr'] = lr
            #     return lr

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        del opacities_new, optimizable_tensors
        gc.collect()
        torch.cuda.empty_cache()

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        
        if self.gaussian_dim == 4:
            self._t = optimizable_tensors['t']
            self._scaling_t = optimizable_tensors['scaling_t']
            if self.rot_4d:
                self._rotation_r = optimizable_tensors['rotation_r']
            self.t_gradient_accum = self.t_gradient_accum[valid_points_mask]
        self._prune_uandf_state(valid_points_mask)

    def opacity_decay(self, f_min=0.99, mode='net', p=2, f_max=1.0, mask=None,
                      timestamp=None, iteration=0, invisible_decay=0.999):
        self.last_decay_smooth_loss = None
        if mode == 'motion':
            if self.coefficient is None or not getattr(self.coefficient, "motion_aware", False):
                raise ValueError("Motion-aware coefficient is not defined")
            if timestamp is None:
                raise ValueError("Timestamp is required for motion-aware decay")

            base_opacity = self.opacity_activation(self._opacity.detach())
            if mask is None:
                active_mask = torch.ones_like(base_opacity[:, 0], dtype=torch.bool)
            else:
                active_mask = mask.reshape(-1).bool()
            active_indices = torch.where(active_mask)[0]

            opacity = base_opacity * invisible_decay
            if active_indices.numel() == 0:
                return opacity

            active_opacity = self.opacity_activation(self._opacity[active_indices])
            active_scales = self.get_scaling_xyzt[active_indices]
            current_xyz, velocity, motion = self.get_motion_descriptors(
                timestamp, active_indices, iteration=iteration
            )
            self.last_active_indices = active_indices.detach()
            self.last_current_xyz = current_xyz.detach()
            self.last_velocity = velocity.detach()

            motion_gate = self.coefficient.motion_gate(iteration)
            confidence, confidence_factors = self.get_uandf_confidence(
                active_indices, iteration
            )
            coefficient_kwargs = {}
            if confidence is not None:
                coefficient_kwargs["confidence"] = confidence
            tau = self.coefficient(
                active_opacity,
                current_xyz,
                active_scales,
                motion,
                motion_gate,
                **coefficient_kwargs,
            )
            branch_stats_now = {
                key: value.detach()
                for key, value in (
                    getattr(self.coefficient, "last_branch_stats", None) or {}
                ).items()
            }

            next_xyz = current_xyz + velocity * self.coefficient.smooth_dt
            next_motion = motion.clone()
            next_motion[:, 0] += self.coefficient.smooth_dt / (
                self.time_duration[1] - self.time_duration[0] + 1e-6
            )
            tau_next = self.coefficient(
                active_opacity,
                next_xyz,
                active_scales,
                next_motion,
                motion_gate,
                **coefficient_kwargs,
            )
            nonrigid = (
                motion[:, 3:4]
                if getattr(self.coefficient, "use_rkd", False)
                else motion[:, 2:3]
            )
            smooth_gate = torch.exp(
                -self.coefficient.smooth_alpha * nonrigid
            )
            if confidence is not None:
                smooth_gate = smooth_gate * confidence
            self.last_decay_smooth_loss = (
                smooth_gate * torch.abs(tau - tau_next)
            ).mean()

            with torch.no_grad():
                if confidence is None:
                    self.last_uandf_metrics = None
                else:
                    self.last_uandf_metrics = {
                        key: value.detach()
                        for key, value in confidence_factors.items()
                    }
                    self.last_uandf_metrics.update(
                        {
                            "nonrigid": nonrigid.detach(),
                            "tau": tau.detach(),
                            "smooth_gate": smooth_gate.detach(),
                        }
                    )
                    if branch_stats_now:
                        self.last_uandf_metrics.update(branch_stats_now)

            visible_opacity = active_opacity * (
                f_min + (f_max - f_min) * tau
            )
            opacity = opacity.index_copy(0, active_indices, visible_opacity)
            opacity = torch.clamp(opacity, 1e-6, 1.0 - 1e-6)
            updated_opacity = base_opacity.index_copy(
                0, active_indices, visible_opacity.detach()
            )
            self._opacity.data = self.inverse_opacity_activation(
                torch.clamp(updated_opacity, 1e-6, 1.0 - 1e-6)
            )
            return opacity

        old_opacity = self.get_opacity
        if mode == 'const':
            curr_opacity = old_opacity * f_min
        elif mode == 'exp_asc':
            if p != 0:
                curr_opacity = old_opacity * (f_min + (f_max - f_min) * (1 - torch.exp(p * old_opacity)) / (1 - math.exp(p)))
            else:
                curr_opacity = old_opacity * (f_min + (f_max - f_min) * old_opacity)
        elif mode == 'exp_desc':
            if p != 0:
                curr_opacity = old_opacity * (f_min + (f_max - f_min) * ((torch.exp(-p * old_opacity) - math.exp(-p)) / (1 - math.exp(-p))))
            else:
                curr_opacity = old_opacity * (f_min + (f_max - f_min) * (1 - old_opacity))
        elif mode == 'mlp': # [f_min, f_max]
            if self.coefficient is None:
                raise ValueError("Coefficient is not defined")
            curr_opacity = old_opacity * (f_min + (f_max - f_min) * self.coefficient(old_opacity))
        elif mode == 'net': # [f_min, f_max]
            if self.coefficient is None:
                raise ValueError("Coefficient is not defined")
            curr_opacity = old_opacity * (f_min + (f_max - f_min) * self.coefficient(old_opacity, self.get_xyzt, self.get_scaling_xyzt))
        elif mode == 'power_desc': 
            assert p > 0, "p should be greater than 0"
            curr_opacity = old_opacity * (f_min + (f_max - f_min) * ((1 - old_opacity) ** p))
        elif mode == 'power_asc': 
            assert p > 0, "p should be greater than 0"
            curr_opacity = old_opacity * (f_min + (f_max - f_min) * (old_opacity ** p))
        else:
            raise NotImplementedError("Opacity decay mode not implemented")
        
        opacity = old_opacity
        if mask is not None:
            # Keep the visibility mask aligned with [N, 1] opacity tensors.
            # Mixing [N] and [N, 1] here broadcasts to [N, N] and can request
            # hundreds of GiB after densification.
            mask = mask.reshape(-1).bool()
            if old_opacity.ndim > 1:
                mask = mask.view(-1, *([1] * (old_opacity.ndim - 1)))
            opacity = torch.where(mask, curr_opacity, old_opacity)
            
        self._opacity.data = self.inverse_opacity_activation(opacity)
        return opacity
          
    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1, print(group["params"])
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_t, new_scaling_t, new_rotation_r, uandf_parent_indices=None):
        d = {"xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling" : new_scaling,
            "rotation" : new_rotation,
        }
        if self.gaussian_dim == 4:
            d["t"] = new_t
            d["scaling_t"] = new_scaling_t
            if self.rot_4d:
                d["rotation_r"] = new_rotation_r

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.gaussian_dim == 4:
            self._t = optimizable_tensors['t']
            self._scaling_t = optimizable_tensors['scaling_t']
            if self.rot_4d:
                self._rotation_r = optimizable_tensors['rotation_r']
            self.t_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self._extend_uandf_state(uandf_parent_indices)

    def densify_and_split(self, grads, grad_threshold, scene_extent, grads_t, grad_t_threshold, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        print(f"num_to_densify_pos: {torch.where(padded_grad >= grad_threshold, True, False).sum()}, num_to_split_pos: {selected_pts_mask.sum()}")
        
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        
        if not self.rot_4d:
            stds = self.get_scaling[selected_pts_mask].repeat(N,1)
            means = torch.zeros((stds.size(0), 3),device="cuda")
            samples = torch.normal(mean=means, std=stds)
            rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
            new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
            new_t = None
            new_scaling_t = None
            new_rotation_r = None
            if self.gaussian_dim == 4:
                stds_t = self.get_scaling_t[selected_pts_mask].repeat(N,1)
                means_t = torch.zeros((stds_t.size(0), 1),device="cuda")
                samples_t = torch.normal(mean=means_t, std=stds_t)
                new_t = samples_t + self.get_t[selected_pts_mask].repeat(N, 1)
                new_scaling_t = self.scaling_inverse_activation(self.get_scaling_t[selected_pts_mask].repeat(N,1) / (0.8*N))
        else:
            stds = self.get_scaling_xyzt[selected_pts_mask].repeat(N,1)
            means = torch.zeros((stds.size(0), 4),device="cuda")
            samples = torch.normal(mean=means, std=stds)
            rots = build_rotation_4d(self._rotation[selected_pts_mask], self._rotation_r[selected_pts_mask]).repeat(N,1,1)
            new_xyzt = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyzt[selected_pts_mask].repeat(N, 1)
            new_xyz = new_xyzt[...,0:3]
            new_t = new_xyzt[...,3:4]
            new_scaling_t = self.scaling_inverse_activation(self.get_scaling_t[selected_pts_mask].repeat(N,1) / (0.8*N))
            new_rotation_r = self._rotation_r[selected_pts_mask].repeat(N,1)

        split_parent_indices = torch.where(selected_pts_mask)[0].repeat(N)
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_t, new_scaling_t, new_rotation_r, split_parent_indices)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent, grads_t, grad_t_threshold):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        print(f"num_to_densify_pos: {torch.where(grads >= grad_threshold, True, False).sum()}, num_to_clone_pos: {selected_pts_mask.sum()}")
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_t = None
        new_scaling_t = None
        new_rotation_r = None
        
        if self.gaussian_dim == 4:
            new_t = self._t[selected_pts_mask]
            new_scaling_t = self._scaling_t[selected_pts_mask]
            if self.rot_4d:
                new_rotation_r = self._rotation_r[selected_pts_mask]

        clone_parent_indices = torch.where(selected_pts_mask)[0]
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_t, new_scaling_t, new_rotation_r, clone_parent_indices)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, max_grad_t=None, prune_only=False):
        if not prune_only:
            grads = self.xyz_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
            if self.gaussian_dim == 4:
                grads_t = self.t_gradient_accum / self.denom
                grads_t[grads_t.isnan()] = 0.0
            else:
                grads_t = None

            self.densify_and_clone(grads, max_grad, extent, grads_t, max_grad_t)
            self.densify_and_split(grads, max_grad, extent, grads_t, max_grad_t)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        del prune_mask
        if not prune_only:
            del grads, grads_t
        gc.collect()
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter, avg_t_grad=None):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
        if self.gaussian_dim == 4:
            self.t_gradient_accum[update_filter] += avg_t_grad[update_filter]
        
    def add_densification_stats_grad(self, viewspace_point_grad, update_filter, avg_t_grad=None):
        self.xyz_gradient_accum[update_filter] += viewspace_point_grad[update_filter]
        self.denom[update_filter] += 1
        if self.gaussian_dim == 4:
            self.t_gradient_accum[update_filter] += avg_t_grad[update_filter]
