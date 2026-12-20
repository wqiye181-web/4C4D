import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class Coefficient(nn.Module):
    
    def __init__(self, 
                 hidden_dim=32,
                 use_4d_features=True,  
                 dropout_rate=0.1,
                 opacity_only=False):    
        
        super().__init__()
        self.use_4d_features = use_4d_features
        self.opacity_only = opacity_only
        input_dim = self._calculate_input_dim()
        
        self.net = nn.Sequential( 
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def _calculate_input_dim(self):
        if self.opacity_only:
            return 1  
        # opacity (1) + xyz/t (4) + scale xyz/t (4)
        input_dim = 9
        if not self.use_4d_features:
            input_dim -= 2
        return input_dim
    
    def forward(self, opacity, positions=None, scales=None):

        opacity = opacity.mul(2).sub(1)

        if self.opacity_only:
            return self.net(opacity)

        pos = positions - positions.mean(0, keepdim=True)
        pos = pos / (positions.std(0, keepdim=True, unbiased=False) + 1e-6)

        sca = torch.log(scales + 1e-6)
        sca = sca - sca.mean(0, keepdim=True)
        sca = sca / (sca.std(0, keepdim=True, unbiased=False) + 1e-6)

        x = torch.cat((opacity, pos, sca), dim=1)

        return self.net(x)


class MotionAwareCoefficient(nn.Module):
    """Time- and motion-conditioned neural decay function.

    The module only consumes quantities available from the 4D Gaussian
    representation: current center, scale, time offset, analytic velocity,
    and local velocity divergence.
    """

    def __init__(
        self,
        hidden_dim=32,
        dropout_rate=0.1,
        voxel_resolution=64,
        motion_warmup_from=500,
        motion_warmup_iters=1500,
        smooth_dt=1.0 / 30.0,
        smooth_alpha=10.0,
        use_rkd=False,
        rkd_knn_k=8,
        rkd_knn_window=32,
        rkd_query_chunk=32768,
        rkd_knn_mode="legacy_window",
        rkd_knn_resolution=256,
        rkd_knn_radius=1,
        rkd_knn_candidate_block=4096,
        rkd_knn_robust_quantile=0.001,
        rkd_regularization=1e-4,
        rkd_numeric_safe=False,
        rkd_condition_max=1e8,
        rkd_output_fp32=False,
    ):
        super().__init__()
        self.motion_aware = True
        self.use_rkd = use_rkd
        self.use_uandf = False
        self.voxel_resolution = voxel_resolution
        self.motion_warmup_from = motion_warmup_from
        self.motion_warmup_iters = max(1, motion_warmup_iters)
        self.smooth_dt = smooth_dt
        self.smooth_alpha = smooth_alpha
        self.motion_dim = 4 if use_rkd else 3
        self.rkd_knn_k = rkd_knn_k
        self.rkd_knn_window = rkd_knn_window
        self.rkd_query_chunk = rkd_query_chunk
        self.rkd_knn_mode = rkd_knn_mode
        self.rkd_knn_resolution = rkd_knn_resolution
        self.rkd_knn_radius = rkd_knn_radius
        self.rkd_knn_candidate_block = rkd_knn_candidate_block
        self.rkd_knn_robust_quantile = rkd_knn_robust_quantile
        self.rkd_regularization = rkd_regularization
        self.rkd_numeric_safe = rkd_numeric_safe
        self.rkd_condition_max = rkd_condition_max
        self.rkd_output_fp32 = rkd_output_fp32
        self.autocast_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )

        # opacity(1) + current xyz(3) + scale xyzt(4) + motion features.
        self.net = nn.Sequential(
            nn.Linear(8 + self.motion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def motion_gate(self, iteration):
        return min(
            max((iteration - self.motion_warmup_from) / self.motion_warmup_iters, 0.0),
            1.0,
        )

    @staticmethod
    def _normalize_feature(feature):
        return (feature - feature.mean(0, keepdim=True)) / (
            feature.std(0, keepdim=True, unbiased=False) + 1e-6
        )

    def _forward_logits(self, inputs):
        value = inputs
        for layer in self.net[:-2]:
            value = layer(value)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return self.net[-2](value.float())

    def _forward_mlp(self, inputs):
        with torch.amp.autocast(
            device_type="cuda", dtype=self.autocast_dtype, enabled=inputs.is_cuda
        ):
            if self.rkd_output_fp32:
                logits = checkpoint(
                    self._forward_logits, inputs, use_reentrant=False
                )
                return torch.sigmoid(logits.float())
            output = checkpoint(self.net, inputs, use_reentrant=False)
            return output.float()

    def forward(self, opacity, positions, scales, motion, motion_scale=1.0):
        opacity = opacity.mul(2).sub(1)
        pos = self._normalize_feature(positions)

        sca = torch.log(scales + 1e-6)
        sca = self._normalize_feature(sca)

        motion = self._encode_motion(motion)
        motion = self._normalize_feature(motion) * motion_scale

        return self._forward_mlp(torch.cat((opacity, pos, sca, motion), dim=1))

    def _encode_motion(self, motion):
        if self.use_rkd:
            # Columns: dt, rigid translation speed, rotation strength, residual.
            return torch.cat(
                (
                    motion[:, 0:1],
                    torch.log1p(torch.clamp_min(motion[:, 1:2], 0.0)),
                    torch.log1p(torch.clamp_min(motion[:, 2:3], 0.0)),
                    motion[:, 3:4],
                ),
                dim=1,
            )
        # Original MT-NDF columns: dt, speed, local velocity divergence.
        return torch.cat(
            (
                motion[:, 0:1],
                torch.log1p(torch.clamp_min(motion[:, 1:2], 0.0)),
                motion[:, 2:3],
            ),
            dim=1,
        )


class ReliableMotionAwareCoefficient(nn.Module):
    """MT-NDF with RKD features and a confidence-gated base/motion split."""

    def __init__(
        self,
        hidden_dim=32,
        dropout_rate=0.1,
        voxel_resolution=64,
        motion_warmup_from=500,
        motion_warmup_iters=1500,
        smooth_dt=1.0 / 30.0,
        smooth_alpha=10.0,
        use_rkd=False,
        uandf_warmup_from=500,
        uandf_warmup_iters=1500,
        rkd_knn_k=8,
        rkd_knn_window=32,
        rkd_query_chunk=32768,
        rkd_knn_mode="legacy_window",
        rkd_knn_resolution=256,
        rkd_knn_radius=1,
        rkd_knn_candidate_block=4096,
        rkd_knn_robust_quantile=0.001,
        rkd_regularization=1e-4,
        rkd_numeric_safe=False,
        rkd_condition_max=1e8,
        uncertainty_ema=0.9,
        uandf_residual_motion_head=False,
        uandf_fp32_velocity_stats=False,
        uandf_confidence_mode="legacy",
    ):
        super().__init__()
        self.motion_aware = True
        self.use_rkd = use_rkd
        self.use_uandf = True
        self.voxel_resolution = voxel_resolution
        self.motion_warmup_from = motion_warmup_from
        self.motion_warmup_iters = max(1, motion_warmup_iters)
        self.smooth_dt = smooth_dt
        self.smooth_alpha = smooth_alpha
        self.uandf_warmup_from = uandf_warmup_from
        self.uandf_warmup_iters = max(1, uandf_warmup_iters)
        self.motion_dim = 4 if use_rkd else 3
        self.rkd_knn_k = rkd_knn_k
        self.rkd_knn_window = rkd_knn_window
        self.rkd_query_chunk = rkd_query_chunk
        self.rkd_knn_mode = rkd_knn_mode
        self.rkd_knn_resolution = rkd_knn_resolution
        self.rkd_knn_radius = rkd_knn_radius
        self.rkd_knn_candidate_block = rkd_knn_candidate_block
        self.rkd_knn_robust_quantile = rkd_knn_robust_quantile
        self.rkd_regularization = rkd_regularization
        self.rkd_numeric_safe = rkd_numeric_safe
        self.rkd_condition_max = rkd_condition_max
        self.uncertainty_ema = uncertainty_ema
        self.uandf_residual_motion_head = bool(uandf_residual_motion_head)
        self.uandf_fp32_velocity_stats = bool(uandf_fp32_velocity_stats)
        self.uandf_confidence_mode = uandf_confidence_mode
        self.autocast_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

        input_dim = 8 + self.motion_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.base_trunk = (
            nn.Sequential(
                nn.Linear(8, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            )
            if self.uandf_residual_motion_head
            else None
        )
        self.motion_head = nn.Linear(hidden_dim + self.motion_dim, 1)
        self.base_head = nn.Linear(hidden_dim, 1)

        # Legacy UA-NDF initialized both branches to the same function and
        # mixed them by confidence. The residual variant instead initializes
        # the motion head to exactly zero, so the base branch is always in the
        # optimization path and the motion branch learns only a correction.
        with torch.no_grad():
            if self.uandf_residual_motion_head:
                self.motion_head.weight.zero_()
                self.motion_head.bias.zero_()
            else:
                self.motion_head.weight[:, :hidden_dim].copy_(
                    self.base_head.weight
                )
                self.motion_head.weight[:, hidden_dim:].zero_()
                self.motion_head.bias.copy_(self.base_head.bias)

        self.last_branch_stats = None

    def motion_gate(self, iteration):
        return min(
            max((iteration - self.motion_warmup_from) / self.motion_warmup_iters, 0.0),
            1.0,
        )

    def uandf_gate(self, iteration):
        return min(
            max((iteration - self.uandf_warmup_from) / self.uandf_warmup_iters, 0.0),
            1.0,
        )

    @staticmethod
    def _normalize_feature(feature):
        return (feature - feature.mean(0, keepdim=True)) / (
            feature.std(0, keepdim=True, unbiased=False) + 1e-6
        )

    def _encode_motion(self, motion):
        return MotionAwareCoefficient._encode_motion(self, motion)

    def _forward_heads(self, static_inputs, inputs, motion):
        shared = self.trunk(inputs)
        base_shared = (
            self.base_trunk(static_inputs) if self.base_trunk is not None else shared
        )
        motion_logits = self.motion_head(torch.cat((shared, motion), dim=1))
        base_logits = self.base_head(base_shared)
        if self.uandf_residual_motion_head:
            return motion_logits, base_logits
        return torch.sigmoid(motion_logits), torch.sigmoid(base_logits)

    def _forward_mlp(self, static_inputs, inputs, motion):
        with torch.amp.autocast(
            device_type="cuda", dtype=self.autocast_dtype, enabled=inputs.is_cuda
        ):
            motion_output, base_output = checkpoint(
                self._forward_heads,
                static_inputs,
                inputs,
                motion,
                use_reentrant=False,
            )
        return motion_output.float(), base_output.float()

    def forward(
        self,
        opacity,
        positions,
        scales,
        motion,
        motion_scale=1.0,
        confidence=None,
    ):
        opacity = opacity.mul(2).sub(1)
        pos = self._normalize_feature(positions)
        sca = torch.log(scales + 1e-6)
        sca = self._normalize_feature(sca)
        encoded_motion = self._normalize_feature(
            self._encode_motion(motion)
        ) * motion_scale
        static_inputs = torch.cat((opacity, pos, sca), dim=1)
        inputs = torch.cat((static_inputs, encoded_motion), dim=1)
        motion_output, base_output = self._forward_mlp(
            static_inputs, inputs, encoded_motion
        )

        if confidence is None:
            confidence = torch.ones_like(base_output)
        confidence = confidence.to(base_output.dtype).clamp(0.0, 1.0)
        if self.uandf_residual_motion_head:
            base_logits = base_output
            motion_residual_logits = motion_output
            tau = torch.sigmoid(
                base_logits + confidence * motion_residual_logits
            )
            base_tau = torch.sigmoid(base_logits)
            motion_tau = torch.sigmoid(
                base_logits + motion_residual_logits
            )
        else:
            motion_tau = motion_output
            base_tau = base_output
            tau = (1.0 - confidence) * base_tau + confidence * motion_tau
            motion_residual_logits = None
        with torch.no_grad():
            self.last_branch_stats = {
                "confidence": confidence.detach(),
                "tau_base": base_tau.detach(),
                "tau_motion": motion_tau.detach(),
                "tau": tau.detach(),
            }
            if motion_residual_logits is not None:
                self.last_branch_stats["motion_residual_logits"] = (
                    motion_residual_logits.detach()
                )
        return tau
