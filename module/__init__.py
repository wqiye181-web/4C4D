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
    ):
        super().__init__()
        self.motion_aware = True
        self.voxel_resolution = voxel_resolution
        self.motion_warmup_from = motion_warmup_from
        self.motion_warmup_iters = max(1, motion_warmup_iters)
        self.smooth_dt = smooth_dt
        self.smooth_alpha = smooth_alpha
        self.autocast_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )

        # opacity(1) + current xyz(3) + scale xyzt(4) + dt/speed/divergence(3)
        self.net = nn.Sequential(
            nn.Linear(11, hidden_dim),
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

    def _forward_mlp(self, inputs):
        with torch.amp.autocast(
            device_type="cuda", dtype=self.autocast_dtype, enabled=inputs.is_cuda
        ):
            output = checkpoint(self.net, inputs, use_reentrant=False)
        return output.float()

    def forward(self, opacity, positions, scales, motion, motion_scale=1.0):
        opacity = opacity.mul(2).sub(1)
        pos = self._normalize_feature(positions)

        sca = torch.log(scales + 1e-6)
        sca = self._normalize_feature(sca)

        # Columns are [normalized time offset, log(1 + speed), divergence].
        motion = torch.cat(
            (
                motion[:, 0:1],
                torch.log1p(torch.clamp_min(motion[:, 1:2], 0.0)),
                motion[:, 2:3],
            ),
            dim=1,
        )
        motion = self._normalize_feature(motion) * motion_scale

        return self._forward_mlp(torch.cat((opacity, pos, sca, motion), dim=1))
