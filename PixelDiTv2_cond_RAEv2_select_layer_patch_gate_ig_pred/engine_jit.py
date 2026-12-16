"""Distributed JiT image generation and FID/IS from the Pixel EMA."""
from pathlib import Path
import shutil
import tempfile

import torch
from PIL import Image

from checkpoint_io import use_ema
from sampling_resume import image_indices, prepare_samples, save_png, valid_png
from util import misc


def _sample_folder(args, epoch):
    # Only an explicit offline resume may reuse a directory.
    value = [None, set()]
    if misc.is_main_process():
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if args.resume_samples:
            value[0] = args.resume_samples
            value[1] = image_indices(args.resume_samples, args.num_images)
        else:
            value[0] = tempfile.mkdtemp(prefix=f'epoch{epoch}-cfg{args.cfg_pixel}-', dir=output)
        if args.evaluate_gen and args.samples_only:
            prepare_samples(Path(value[0]), args, epoch, misc.get_world_size())
    if misc.is_dist_avail_and_initialized():
        torch.distributed.broadcast_object_list(value)
    return Path(value[0]), value[1]


def _score(folder, args, device):
    import torch_fidelity
    stats = Path(args.fid_stats)
    weights = stats.with_name('weights-inception-2015-12-05-6726825d.pth')
    metrics_options = {'feature_extractor_weights_path': str(weights)} if weights.is_file() else {}
    metrics = torch_fidelity.calculate_metrics(
        input1=str(folder), input2=None, fid_statistics_file=str(stats), cuda=device.type == 'cuda',
        isc=True, fid=True, kid=False, prc=False, verbose=False, **metrics_options)
    return metrics['frechet_inception_distance'], metrics['inception_score_mean']


@torch.no_grad()
def evaluate(model, args, epoch, batch_size, log_writer=None):
    folder, existing = _sample_folder(args, epoch)
    rank, world = misc.get_rank(), misc.get_world_size()
    starts = range(rank * batch_size, args.num_images, world * batch_size)
    keep = set()
    if args.resume_samples:
        # Check each existing file on its owner rank, including partial batches.
        keep = {i for i in existing if (i // batch_size) % world == rank
                and valid_png(folder / f'{i:05d}.png', args.img_size)}
        counts = [len(keep)] * world
        if misc.is_dist_avail_and_initialized():
            torch.distributed.all_gather_object(counts, len(keep))
        if misc.is_main_process():
            print(f'Resuming {folder}: verified {sum(counts)}/{args.num_images}, '
                  f'to write {args.num_images - sum(counts)}', flush=True)
        if sum(counts) == args.num_images:
            starts = ()
    device = next(model.parameters()).device
    previous = model.training
    model.eval()
    try:
        # Keep training RNG on every rank and make a repeated evaluation reproducible.
        devices = [torch.cuda.current_device()] if device.type == 'cuda' else []
        with use_ema(model), torch.random.fork_rng(devices=devices):
            torch.manual_seed(args.seed + rank)
            num_batches = (args.num_images + world * batch_size - 1) // (world * batch_size)
            for batch_index, start in enumerate(starts):
                stop = min(start + batch_size, args.num_images)
                indices = torch.arange(start, stop, device=device)
                labels = indices * args.class_num // args.num_images
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    if keep and all(i in keep for i in range(start, stop)):
                        model.advance_sampling_rng(labels)
                        continue
                    if misc.is_main_process():
                        print(f"Generation step {batch_index}/{num_batches}", flush=True)
                    # Generate the entire original batch even for a single missing PNG.
                    images = model.generate(labels)
                images = ((images.float() + 1) * 127.5).clamp_(0, 255).round_().byte()
                pixels = images.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                for index, pixel in enumerate(pixels, start):
                    path = folder / f'{index:05d}.png'
                    if args.evaluate_gen and args.samples_only:
                        if index not in keep:
                            save_png(pixel, path)
                    else:
                        Image.fromarray(pixel).save(path)
    finally:
        model.release_latent_sampler()
        model.train(previous)
    if misc.is_dist_avail_and_initialized():
        torch.distributed.barrier()
    if misc.is_main_process():
        if args.samples_only:
            if args.evaluate_gen:
                if len(image_indices(folder, args.num_images)) != args.num_images:
                    raise RuntimeError(f'Incomplete PNG set in {folder}, refusing to mark complete')
                manifest = Path(args.output_dir) / 'image_dir.txt'
                with tempfile.NamedTemporaryFile(mode='w', dir=manifest.parent, delete=False) as tmp:
                    tmp.write(f'{folder.resolve()}\n')
                Path(tmp.name).replace(manifest)
            print(f'Saved {args.num_images} images to {folder}')
        else:
            fid, score = _score(folder, args, device)
            print(f'FID: {fid:.4f}, Inception Score: {score:.4f}', flush=True)
            if log_writer:
                log_writer.add_scalar(f'fid_cfg_pixel{args.cfg_pixel}', fid, epoch)
                log_writer.add_scalar(f'is_cfg_pixel{args.cfg_pixel}', score, epoch)
            shutil.rmtree(folder)
    if misc.is_dist_avail_and_initialized():
        torch.distributed.barrier()
