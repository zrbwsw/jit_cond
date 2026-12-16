"""Train or sample the original 32-block PixelDiT2-H/16 IG-pred experiment on ImageNet-256."""
import argparse
from pathlib import Path

from pixel_conditioning import add_pixel_conditioning_args, probability, validate_cfg_branches
from resource_paths import PROJECT_ROOT, asset_defaults


def get_args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.set_defaults(training_stage='PixelDiTv2_cond_RAEv2_select_layer_patch_gate_ig_pred')
    for key, default in asset_defaults().items():
        p.add_argument('--' + key, default=default)
    p.add_argument('--model', choices=['PixelDiT2-H/16'], default='PixelDiT2-H/16')
    p.add_argument('--depth', default=32, type=int)
    p.add_argument('--grounding_layers', type=int, nargs='+', default=list(range(4, 8)),
                   metavar='INDEX', help='Zero-based blocks with gated patch grounding')
    p.add_argument('--grounding_final', action='store_true', help='Use gated patch grounding in the final AdaLN')
    p.add_argument('--condition_mode_pixel', choices=['clean', 'noised', 'pred'], default='pred')
    p.add_argument('--noise_beta_dino_pixel', default=0.25, type=float)
    p.add_argument('--img_size', choices=[256], default=256, type=int)
    p.add_argument('--class_num', choices=[1000], default=1000, type=int)
    p.add_argument('--attn_dropout', default=0., type=float)
    p.add_argument('--proj_dropout', default=0.2, type=float)
    p.add_argument('--label_drop_prob', default=0.1, type=probability)
    add_pixel_conditioning_args(p)
    p.add_argument('--repa_weight', default=0.5, type=float)
    p.add_argument('--repa_align_layer', default=8, type=int)
    p.add_argument('--t_mean_pixel', default=-0.8, type=float)
    p.add_argument('--t_std_pixel', default=0.8, type=float)
    p.add_argument('--t_eps', default=0.05, type=float)
    p.add_argument('--noise_scale_pixel', default=1.0, type=float)
    p.add_argument('--steps_raev2', type=int, help='Override the number of Euler steps from the RAEv2 sampling YAML')
    p.add_argument('--steps_pixel', default=50, type=int)
    p.add_argument('--sampling_method_pixel', choices=['heun'], default='heun')
    p.add_argument('--cfg_pixel', default=2.0, type=float)
    p.add_argument('--interval_min_pixel', default=0.1, type=float)
    p.add_argument('--interval_max_pixel', default=1.0, type=float)
    p.add_argument('--epochs', default=160, type=int)
    p.add_argument('--batch_size', default=128, type=int, help='Training batch size per GPU')
    p.add_argument('--accum_steps', default=1, type=int, help='Batches per optimizer update')
    p.add_argument('--lr', default=2e-4, type=float)
    p.add_argument('--weight_decay', default=0., type=float)
    p.add_argument('--warmup_steps', default=6255, type=int, help='Number of optimizer updates')
    p.add_argument('--ema_decay', default=0.9999, type=float)
    p.add_argument('--num_workers', default=4, type=int)
    p.add_argument('--pin_mem', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--start_epoch', default=0, type=int, help=argparse.SUPPRESS)
    p.add_argument('--output_dir', default='')
    p.add_argument('--resume', default='', help='Training checkpoint or directory containing checkpoint-last.pth')
    p.add_argument('--save_last_freq', default=5, type=int)
    p.add_argument('--save_interval', default=80, type=int)
    p.add_argument('--log_freq', default=50, type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--world_size', default=1, type=int)
    p.add_argument('--local_rank', '--local-rank', default=-1, type=int)
    p.add_argument('--dist_on_itp', action='store_true')
    p.add_argument('--dist_url', default='env://')
    p.add_argument('--dist_timeout', default=60, type=int, help='Process group timeout in minutes')
    p.add_argument('--online_eval', action='store_true')
    p.add_argument('--eval_freq', default=20, type=int)
    p.add_argument('--evaluate_gen', action='store_true')
    p.add_argument('--checkpoint', default='', help='Pixel checkpoint for generation')
    p.add_argument('--samples_only', action='store_true', help='Keep generated PNGs and skip FID/IS')
    p.add_argument('--resume_samples', type=Path, metavar='PNG_DIR',
                   help='Resume an interrupted offline run in its existing epoch*-cfg*-* directory')
    p.add_argument('--num_images', default=50000, type=int)
    p.add_argument('--gen_bsz', default=64, type=int)
    return p


def validate_args(args):
    from util.training import resolve_checkpoint
    validate_cfg_branches(args.cfg_branches_pixel)
    if args.steps_raev2 is not None and args.steps_raev2 <= 0:
        raise ValueError('steps_raev2 must be positive')
    for name in ('epochs', 'batch_size', 'accum_steps', 'log_freq', 'save_interval', 'save_last_freq',
                 'num_images', 'gen_bsz', 'steps_pixel', 'eval_freq', 'dist_timeout', 'lr', 'noise_scale_pixel'):
        if getattr(args, name) <= 0:
            raise ValueError(f'{name} must be positive')
    if min(args.num_workers, args.warmup_steps, args.repa_weight, args.t_std_pixel, args.weight_decay) < 0:
        raise ValueError('Worker count, warmup, REPA weight, time std and weight decay must be nonnegative')
    if not 0 <= args.ema_decay < 1 or not 0 < args.t_eps <= 1:
        raise ValueError('Require 0 <= ema_decay < 1 and 0 < t_eps <= 1')
    if not 0 < args.noise_beta_dino_pixel <= 1:
        raise ValueError('noise_beta_dino_pixel must be in (0, 1]')
    if not 0 <= args.interval_min_pixel <= args.interval_max_pixel <= 1:
        raise ValueError('Invalid Pixel CFG interval')
    if args.depth < 1 or not 1 <= args.repa_align_layer <= args.depth:
        raise ValueError('Depth must be positive and REPA layer must be between 1 and depth')
    args.grounding_layers = sorted(args.grounding_layers)
    if (not args.grounding_layers or len(set(args.grounding_layers)) != len(args.grounding_layers)
            or not all(0 <= layer < args.depth for layer in args.grounding_layers)):
        raise ValueError('grounding_layers must contain distinct block indices in [0, depth)')
    if any(not 0 <= prob <= 1 for prob in (args.attn_dropout, args.proj_dropout, args.label_drop_prob)):
        raise ValueError('Dropout probabilities must be within [0, 1]')
    if args.checkpoint and (args.resume or not args.evaluate_gen):
        raise ValueError('Use --resume for training or --evaluate_gen --checkpoint for sampling')
    if args.resume_samples is not None:
        if not (args.evaluate_gen and args.samples_only):
            raise ValueError('--resume_samples requires --evaluate_gen --samples_only')
        folder = args.resume_samples.expanduser().resolve(strict=True)
        if not folder.is_dir() or (args.output_dir and Path(args.output_dir).resolve() != folder.parent):
            raise ValueError('Expected the original PNG directory directly under --output_dir')
        args.resume_samples = folder
        args.output_dir = str(folder.parent)
    checkpoint = resolve_checkpoint(args.checkpoint or args.resume)
    if args.evaluate_gen and checkpoint is None:
        raise ValueError('--evaluate_gen needs a Pixel checkpoint')
    required = [args.dino_stat_path]
    if not args.evaluate_gen:
        required.extend([Path(args.data_path) / 'train', Path(args.dino_encoder_repo) / 'hubconf.py',
                         args.dino_encoder_weights_path])
        if args.repa_weight:
            required.append(args.repa_encoder_weights_path)
    if args.online_eval or args.evaluate_gen or args.condition_mode_pixel == 'pred':
        required.extend([args.raev2_checkpoint, args.raev2_config])
        if not args.samples_only:
            required.append(args.fid_stats)
            if args.num_images % args.class_num:
                raise ValueError('Class-balanced FID/IS needs a multiple of 1000 images')
    for path in required:
        if not path or not Path(path).expanduser().exists():
            raise FileNotFoundError(f'Required resource missing: {path}')
    return checkpoint


def main(args):
    import torch
    from checkpoint_io import initialize_ema, latent_spec, read_checkpoint, resume_model
    from denoiser import Denoiser
    from engine_jit import evaluate
    from util.train_epoch import train_one_epoch
    from util.training import initialize_run, make_log_writer, make_optimizer, make_train_loader, save_epoch, wrap_distributed

    checkpoint = validate_args(args)
    if not args.output_dir:
        if checkpoint:
            out = checkpoint.parent
            if args.evaluate_gen:
                branches = "-".join(args.cfg_branches_pixel)
                out = out / f'eval-{checkpoint.stem}-{branches}'
        else:
            if args.condition_mode_pixel == 'clean':
                condition = 'clean'
            else:
                time_tag = f'{1 - args.noise_beta_dino_pixel:g}-1'
                prediction = 'ig-pred' if args.condition_mode_pixel == 'pred' else 'noised'
                condition = f'{time_tag}-{prediction}'
            layers = ''.join(map(str, args.grounding_layers))
            if max(args.grounding_layers) >= 10:
                first, last = args.grounding_layers[0], args.grounding_layers[-1]
                layers = (f'{first}to{last}' if last > first and last - first + 1 == len(args.grounding_layers)
                          else '_'.join(map(str, args.grounding_layers)))
            if args.grounding_final:
                layers = 'all' if len(args.grounding_layers) == args.depth else f'{layers}-final'
            repa_tag = '-norepa' if args.repa_weight == 0 else ''
            name = (f'stage1-dinov3l-k7-raev2-stage2-pixeldith-{condition}-'
                    f'{layers}-patch-gate-inddrop{repa_tag}-e{args.epochs}')
            out = PROJECT_ROOT / 'checkpoints' / name
        args.output_dir = str(out)
    args.latent_spec = latent_spec(args)
    device = initialize_run(args)
    try:
        model = Denoiser(args).to(device)
        wrapper = model if args.evaluate_gen else wrap_distributed(model, args)
        optimizer = None if args.evaluate_gen else make_optimizer(model, args)
        if checkpoint:
            resume_model(model, optimizer, read_checkpoint(checkpoint), args)
        else:
            initialize_ema(model)
        writer = make_log_writer(args.output_dir)
        try:
            if args.evaluate_gen:
                evaluate(model, args, args.start_epoch, args.gen_bsz, writer)
                return
            loader = make_train_loader(args)
            for epoch in range(args.start_epoch, args.epochs):
                loader.sampler.set_epoch(epoch)
                train_one_epoch(wrapper, model, loader, optimizer, device, epoch, writer, args)
                completed = epoch + 1
                save_epoch(args, model, optimizer, completed)
                if args.online_eval and (completed % args.eval_freq == 0 or completed == args.epochs):
                    evaluate(model, args, completed, args.gen_bsz, writer)
                if writer:
                    writer.flush()
        finally:
            if writer:
                writer.close()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main(get_args_parser().parse_args())
