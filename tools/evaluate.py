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
from scene import GaussianModel, Scene
from utils.image_utils import psnr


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
    parser.add_argument("--max_images", type=int, default=-1)
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--skip_dssim", action="store_true")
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

    gaussians = GaussianModel(
        dataset.sh_degree,
        gaussian_dim=args.gaussian_dim,
        time_duration=args.time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        sh_degree_t=2 if pipe.eval_shfs_4d else 0,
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

    model_params, iteration = torch.load(args.checkpoint, map_location="cuda")
    gaussians.restore(model_params, None)
    del model_params
    torch.cuda.empty_cache()

    cameras = scene.getTestCameras()
    if len(cameras) == 0:
        raise RuntimeError("No test cameras were selected")
    if args.max_images > 0:
        cameras.viewpoint_stack = cameras.viewpoint_stack[: args.max_images]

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
        for index, (gt_image, camera) in enumerate(tqdm(cameras, ncols=80)):
            gt_image = gt_image.cuda()
            camera = camera.cuda()
            rendered = torch.clamp(
                render(camera, gaussians, pipe, background, args=None, iteration=iteration + 1)["render"],
                0.0,
                1.0,
            )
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

            if args.save_images:
                from PIL import Image
                import numpy as np

                image = (rendered.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                name = "{:05d}_{}.png".format(index, camera.image_name)
                render_path = os.path.join(image_dir, name)
                Image.fromarray(image).save(render_path, compress_level=1)
                manifest.append(
                    {"render": render_path, "ground_truth": camera.image_path}
                )

    result = {
        "checkpoint_iteration": int(iteration),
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
    if args.save_images:
        with open(os.path.join(os.path.dirname(args.output), "metric_manifest.json"), "w") as manifest_file:
            json.dump(manifest, manifest_file)
    print(json.dumps(result, indent=2))
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
