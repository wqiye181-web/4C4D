import json
import os
import sys
import time
from argparse import ArgumentParser, Namespace

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from skimage.metrics import structural_similarity
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from lpipsPyTorch import LPIPS
from module import Coefficient, MotionAwareCoefficient, ReliableMotionAwareCoefficient
from scene import GaussianModel, Scene
from utils.image_utils import psnr
from utils.rkd_profiler import RKDKNNProfiler


def merge_config(args, config):
    def recursive_merge(key, host):
        if isinstance(host[key], DictConfig):
            for child_key in host[key].keys():
                recursive_merge(child_key, host[key])
        else:
            # Training-only fields (motion warm-up, DataLoader size, etc.) are
            # irrelevant after loading the checkpoint.
            if hasattr(args, key):
                setattr(args, key, host[key])

    for key in config.keys():
        recursive_merge(key, config)


def format_camera_names(view_arg):
    if not view_arg:
        return None
    return ["cam{}".format(str(int(cam)).zfill(2)) for cam in view_arg.split(",")]


def main():
    parser = ArgumentParser(description="Evaluate a trained 4C4D checkpoint")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training_view", type=str, default="1,10,13,20")
    parser.add_argument("--testing_view", type=str, default="0,5,6")
    parser.add_argument("--gaussian_dim", type=int, default=4)
    parser.add_argument("--time_duration", nargs=2, type=float, default=[0.0, 10.0])
    parser.add_argument("--rot_4d", action="store_true", default=False)
    parser.add_argument("--force_sh_3d", action="store_true", default=False)
    parser.add_argument("--num_pts", type=int, default=300000)
    parser.add_argument("--num_pts_ratio", type=float, default=1.0)
    parser.add_argument(
        "--use_exact_intrinsics",
        action="store_true",
        default=False,
        help="Use COLMAP principal point and focal lengths in the renderer projection.",
    )
    parser.add_argument("--max_images", type=int, default=-1)
    parser.add_argument("--start_image", type=int, default=0)
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--skip_dssim", action="store_true")
    parser.add_argument("--tau_output", type=str, default="")
    parser.add_argument("--opacity_decay", action="store_true", default=True)
    parser.add_argument("--f_min", type=float, default=0.996)
    parser.add_argument("--f_max", type=float, default=0.998)
    parser.add_argument("--decay_from_iter", type=int, default=500)
    parser.add_argument("--time_aware", action="store_true", default=True)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--motion_aware", action="store_true", default=False)
    parser.add_argument("--motion_warmup_from", type=int, default=500)
    parser.add_argument("--motion_warmup_iters", type=int, default=1500)
    parser.add_argument("--motion_voxel_resolution", type=int, default=64)
    parser.add_argument("--decay_smooth_dt", type=float, default=1.0 / 30.0)
    parser.add_argument("--decay_smooth_alpha", type=float, default=10.0)
    parser.add_argument("--use_rkd", action="store_true", default=False)
    parser.add_argument("--use_uandf", action="store_true", default=False)
    parser.add_argument("--rkd_knn_k", type=int, default=8)
    parser.add_argument("--rkd_knn_window", type=int, default=32)
    parser.add_argument("--rkd_query_chunk", type=int, default=32768)
    parser.add_argument(
        "--rkd_knn_mode",
        choices=("legacy_window", "robust_cells"),
        default="legacy_window",
    )
    parser.add_argument("--rkd_knn_resolution", type=int, default=256)
    parser.add_argument("--rkd_knn_radius", type=int, default=1)
    parser.add_argument("--rkd_knn_candidate_block", type=int, default=4096)
    parser.add_argument("--rkd_knn_robust_quantile", type=float, default=0.001)
    parser.add_argument("--profile_rkd_knn", action="store_true", default=False)
    parser.add_argument("--rkd_profile_iterations", type=int, default=50)
    parser.add_argument("--rkd_profile_output", type=str, default="")
    parser.add_argument("--rkd_regularization", type=float, default=1e-4)
    parser.add_argument("--rkd_numeric_safe", action="store_true", default=False)
    parser.add_argument("--rkd_condition_max", type=float, default=1e8)
    parser.add_argument("--rkd_finite_check_interval", type=int, default=50)
    parser.add_argument("--rkd_output_fp32", action="store_true", default=False)
    parser.add_argument("--uandf_warmup_from", type=int, default=500)
    parser.add_argument("--uandf_warmup_iters", type=int, default=1500)
    parser.add_argument("--uandf_ema", type=float, default=0.9)
    parser.add_argument("--uandf_photo_gamma", type=float, default=10.0)
    parser.add_argument("--uandf_photo_init", type=float, default=0.01)
    parser.add_argument("--uandf_visibility_init", type=float, default=0.75)
    parser.add_argument("--uandf_visibility_floor", type=float, default=0.05)
    parser.add_argument("--uandf_visibility_threshold", type=float, default=0.01)
    parser.add_argument("--uandf_stability_gamma", type=float, default=1.0)
    parser.add_argument("--uandf_stability_deadzone", type=float, default=0.05)
    parser.add_argument("--uandf_speed_floor", type=float, default=1e-3)
    parser.add_argument("--uandf_residual_motion_head", action="store_true", default=False)
    parser.add_argument("--uandf_fp32_velocity_stats", action="store_true", default=False)
    parser.add_argument(
        "--uandf_confidence_mode",
        choices=("legacy", "separated_motion"),
        default="legacy",
    )
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    merge_config(args, config)
    args.training_view = format_camera_names(args.training_view)
    args.testing_view = format_camera_names(args.testing_view)

    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    background = torch.tensor(
        [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0],
        dtype=torch.float32,
        device="cuda",
    )

    coefficient = None
    if args.opacity_decay:
        coefficient_kwargs = dict(
            hidden_dim=args.hidden_dim,
            dropout_rate=args.dropout_rate,
            voxel_resolution=args.motion_voxel_resolution,
            motion_warmup_from=args.motion_warmup_from,
            motion_warmup_iters=args.motion_warmup_iters,
            smooth_dt=args.decay_smooth_dt,
            smooth_alpha=args.decay_smooth_alpha,
            use_rkd=args.use_rkd,
            rkd_knn_k=args.rkd_knn_k,
            rkd_knn_window=args.rkd_knn_window,
            rkd_query_chunk=args.rkd_query_chunk,
            rkd_knn_mode=args.rkd_knn_mode,
            rkd_knn_resolution=args.rkd_knn_resolution,
            rkd_knn_radius=args.rkd_knn_radius,
            rkd_knn_candidate_block=args.rkd_knn_candidate_block,
            rkd_knn_robust_quantile=args.rkd_knn_robust_quantile,
            rkd_regularization=args.rkd_regularization,
            rkd_numeric_safe=args.rkd_numeric_safe,
            rkd_condition_max=args.rkd_condition_max,
        )
        if args.use_uandf:
            coefficient = ReliableMotionAwareCoefficient(
                **coefficient_kwargs,
                uandf_warmup_from=args.uandf_warmup_from,
                uandf_warmup_iters=args.uandf_warmup_iters,
                uncertainty_ema=args.uandf_ema,
                uandf_residual_motion_head=args.uandf_residual_motion_head,
                uandf_fp32_velocity_stats=args.uandf_fp32_velocity_stats,
                uandf_confidence_mode=args.uandf_confidence_mode,
            ).cuda()
        elif args.motion_aware:
            coefficient = MotionAwareCoefficient(
                **coefficient_kwargs,
                rkd_output_fp32=args.rkd_output_fp32,
            ).cuda()
        else:
            coefficient = Coefficient(
                hidden_dim=args.hidden_dim,
                dropout_rate=args.dropout_rate,
            ).cuda()
        coefficient.photo_residual_init = args.uandf_photo_init
        coefficient.visibility_support_init = args.uandf_visibility_init
        coefficient.uandf_visibility_floor = args.uandf_visibility_floor
        coefficient.uandf_visibility_threshold = args.uandf_visibility_threshold
        coefficient.uandf_photo_gamma = args.uandf_photo_gamma
        coefficient.uandf_stability_gamma = args.uandf_stability_gamma
        coefficient.uandf_stability_deadzone = args.uandf_stability_deadzone
        coefficient.uandf_speed_floor = args.uandf_speed_floor
        if args.profile_rkd_knn:
            if not args.use_rkd:
                raise ValueError("--profile_rkd_knn requires --use_rkd")
            coefficient.rkd_profiler = RKDKNNProfiler(
                max_iterations=args.rkd_profile_iterations,
                output_path=args.rkd_profile_output
                or os.path.join(
                    os.path.dirname(args.output),
                    "rkd_knn_profile.json",
                ),
            )

    gaussians = GaussianModel(
        dataset.sh_degree,
        gaussian_dim=args.gaussian_dim,
        time_duration=args.time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        sh_degree_t=2 if pipe.eval_shfs_4d else 0,
        coefficient=coefficient,
    )
    scene = Scene(
        dataset,
        gaussians,
        shuffle=False,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
        time_duration=args.time_duration,
        training_view=args.training_view,
        testing_view=args.testing_view,
    )

    # Loading the full training tuple directly on CUDA can transiently double
    # peak memory because it contains Adam states in addition to model tensors.
    # Load on CPU, discard evaluation-irrelevant optimizer states, and move only
    # the actual model tensors to the GPU.
    model_params, iteration = torch.load(args.checkpoint, map_location="cpu")
    model_params = list(model_params)
    optimizer_index = 11 if args.gaussian_dim == 4 else 10
    model_params[optimizer_index] = None
    model_params[optimizer_index + 1] = None
    model_params = [
        value.cuda() if torch.is_tensor(value) else value
        for value in model_params
    ]
    gaussians.restore(model_params, None)
    gaussians.configure_ua_cameras(scene.getTrainCameras().viewpoint_stack)
    if gaussians.coefficient is not None:
        gaussians.coefficient.eval()
        if args.tau_output:
            from train import write_coefficient_diagnostics

            write_coefficient_diagnostics(
                gaussians,
                iteration,
                args.tau_output,
            )
            gaussians.coefficient.eval()
    del model_params
    torch.cuda.empty_cache()
    base_opacity = gaussians._opacity.detach().clone()

    cameras = scene.getTestCameras()
    if len(cameras) == 0:
        raise RuntimeError("No test cameras were selected")
    start_image = max(0, int(args.start_image))
    end_image = len(cameras.viewpoint_stack)
    if args.max_images > 0:
        end_image = min(end_image, start_image + args.max_images)
    if start_image >= len(cameras.viewpoint_stack):
        raise RuntimeError("--start_image is outside the test camera list")
    cameras.viewpoint_stack = cameras.viewpoint_stack[start_image:end_image]

    lpips_model = None
    image_dir = os.path.join(os.path.dirname(args.output), "renders")
    if args.save_images:
        os.makedirs(image_dir, exist_ok=True)
    manifest = []

    values_psnr = []
    values_dssim1 = []
    values_dssim2 = []
    values_lpips = []
    started = time.time()
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for local_index, (gt_image, camera) in enumerate(tqdm(cameras, ncols=80)):
            index = start_image + local_index
            gt_image = gt_image.cuda()
            camera = camera.cuda()
            # opacity_decay() updates the base opacity for training.  At
            # inference, every camera/frame must start from the checkpoint
            # state so NDF modulation is not accumulated across test views.
            gaussians._opacity.data.copy_(base_opacity)
            rendered = torch.clamp(
                render(camera, gaussians, pipe, background, args=args, iteration=iteration + 1)["render"],
                0.0,
                1.0,
            )
            gaussians._opacity.data.copy_(base_opacity)
            gt_image = torch.clamp(gt_image, 0.0, 1.0)

            if lpips_model is None:
                lpips_model = LPIPS(net_type="alex", version="0.1").cuda().eval()
            values_psnr.append(psnr(gt_image.unsqueeze(0), rendered.unsqueeze(0)).mean())
            if not args.skip_dssim:
                rendered_np = rendered.permute(1, 2, 0).cpu().numpy()
                gt_np = gt_image.permute(1, 2, 0).cpu().numpy()
                values_dssim1.append(
                    (1.0 - structural_similarity(
                        rendered_np, gt_np, data_range=1.0, channel_axis=-1
                    )) / 2.0
                )
                values_dssim2.append(
                    (1.0 - structural_similarity(
                        rendered_np, gt_np, data_range=2.0, channel_axis=-1
                    )) / 2.0
                )
            values_lpips.append(
                lpips_model(gt_image.unsqueeze(0), rendered.unsqueeze(0)).mean()
            )

            record = {
                "index": index,
                "image_name": camera.image_name,
                "ground_truth": camera.image_path,
            }
            if args.save_images:
                from PIL import Image
                import numpy as np

                image = (rendered.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                name = "{:05d}_{}.png".format(index, camera.image_name)
                render_path = os.path.join(image_dir, name)
                Image.fromarray(image).save(render_path, compress_level=1)
                record["render"] = render_path
            manifest.append(record)

    result = {
        "checkpoint_iteration": int(iteration),
        "start_image": start_image,
        "end_image": end_image,
        "num_images": len(values_psnr),
        "PSNR": torch.stack(values_psnr).mean().item(),
        "DSSIM1": (
            float(torch.tensor(values_dssim1).mean()) if values_dssim1 else None
        ),
        "DSSIM2": (
            float(torch.tensor(values_dssim2).mean()) if values_dssim2 else None
        ),
        "LPIPS": torch.stack(values_lpips).mean().item(),
        "render_time_sec": time.time() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "num_gaussians": int(gaussians.get_xyz.shape[0]),
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as output_file:
        json.dump(result, output_file, indent=2)
    with open(os.path.join(os.path.dirname(args.output), "metric_manifest.json"), "w") as manifest_file:
        json.dump(manifest, manifest_file)
    print(json.dumps(result, indent=2))
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
