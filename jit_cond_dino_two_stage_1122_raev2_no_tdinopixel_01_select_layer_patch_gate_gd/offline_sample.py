"""Sample numbered PNGs for offline FID, Inception Score, and FDR6 evaluation."""

import json
import os
from pathlib import Path

import torch

import main_jit
from checkpoint_io import latent_spec, read_checkpoint, resume_model
from denoiser import Denoiser
from engine_jit import evaluate
from util import misc
from util.training import initialize_run


def get_offline_parser():
    parser = main_jit.get_args_parser()
    parser.set_defaults(evaluate_gen=True)
    if not any(action.dest == "grounding_split" for action in parser._actions):
        parser.add_argument(
            "--grounding_split", default=None,
            help="Real-image grounding split; only supported by the patch_gate_gd experiment",
        )
    return parser


def _publish_text(path, content):
    temporary = path.with_name(path.name + ".incomplete")
    try:
        temporary.write_text(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(args):
    configure_grounding = getattr(main_jit, "configure_grounding_dataset", None)
    if configure_grounding is None and getattr(args, "grounding_split", None) is not None:
        raise ValueError("--grounding_split is only supported by the patch_gate_gd experiment")

    checkpoint_path = main_jit.validate_args(args)
    args.latent_spec = latent_spec(args)
    device, seed = initialize_run(args)
    model = Denoiser(args).to(device)
    resume_model(model, None, read_checkpoint(checkpoint_path), args)
    if configure_grounding is not None:
        configure_grounding(model, args)
    model.eval()

    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        image_dir = evaluate(model, args, args.start_epoch, batch_size=args.gen_bsz, log_writer=None)
    if image_dir is None:
        raise RuntimeError("Sampling did not return its image directory")

    if misc.is_main_process():
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": args.start_epoch,
            "image_dir": str(image_dir),
            "num_images": args.num_images,
            "img_size": args.img_size,
            "seed": args.seed,
            "world_size": misc.get_world_size(),
            "gen_bsz": args.gen_bsz,
            "condition_mode_pixel": args.condition_mode_pixel,
            "grounding_split": getattr(args, "grounding_split", None),
            "dino_method": model.method_dino,
            "dino_steps": model.steps_dino,
            "pixel_method": model.method_pixel,
            "pixel_steps": model.steps_pixel,
            "cfg_pixel": model.cfg_pixel,
            "cfg_branches_pixel": list(model.cfg_branches_pixel),
            "cfg_interval_pixel": list(model.cfg_interval_pixel),
            "metrics": "Deferred to evaluation.evaluate_fdr6; PNGs are retained",
        }
        _publish_text(output_dir / "image_dir.txt", f"{image_dir}\n")
        _publish_text(
            output_dir / "sampling_manifest.json",
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        )
        print(f"Offline sampling complete: {image_dir}", flush=True)
    return image_dir


if __name__ == "__main__":
    main(get_offline_parser().parse_args())
