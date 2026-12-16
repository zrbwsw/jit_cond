"""CPU/Gloo regression tests for the offline PNG sampler. No model weights required."""
from pathlib import Path
import shlex

import pytest
import torch

from denoiser import Denoiser
from engine_jit import evaluate
from main_jit import get_args_parser, validate_args
from raev2_latent_sampler import RAEv2LatentSampler
from sampling_resume import image_indices, prepare_samples


class TinySampler:
    draw_noise = RAEv2LatentSampler.draw_noise
    latent_size = (2, 2, 2)
    device = torch.device('cpu')

    def __init__(self):
        torch.randn(7)  # lazy initialization can also consume RNG


class TinyGenerator(torch.nn.Module):
    advance_sampling_rng = Denoiser.advance_sampling_rng
    _pixel_noise = Denoiser._pixel_noise
    ema_loaded_for_sampling = True
    img_size = 8

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        self.sampler = None
        self.calls = []

    def _get_raev2_sampler(self, device):
        if self.sampler is None:
            self.sampler = TinySampler()
        return self.sampler

    def release_latent_sampler(self):
        self.sampler = None

    def generate(self, labels):
        self.calls.append(labels.tolist())
        latent = self._get_raev2_sampler(labels.device).draw_noise(len(labels))
        return (self._pixel_noise(labels) + latent[:, :1, :1, :1]).tanh()


def settings(tmp_path):
    asset = tmp_path / 'fixture'
    asset.write_text('synthetic')
    args = get_args_parser().parse_args([
        '--evaluate_gen', '--samples_only', '--checkpoint', str(asset),
        '--output_dir', str(tmp_path), '--raev2_checkpoint', str(asset),
        '--raev2_config', str(asset), '--dino_stat_path', str(asset),
        '--gen_bsz', '2', '--num_images', '11', '--cfg_pixel', '1.5',
    ])
    args.latent_spec = {'stats_sha256': 'test'}
    args.img_size = TinyGenerator.img_size
    args.class_num = 11
    return args


def _distributed_run(rank, args, rendezvous):
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = TinyGenerator()
        state = torch.random.get_rng_state()
        evaluate(model, args, 80, args.gen_bsz)
        assert torch.equal(state, torch.random.get_rng_state())
        assert model.training
        if args.resume_samples:
            # Rank 0 skips indices 0,1. Rank 1 skips 2,3 and 6,7.
            assert model.calls == ([[4, 5], [8, 9]] if rank == 0 else [[10]])
    finally:
        torch.distributed.destroy_process_group()


def test_interrupted_matches_uninterrupted(tmp_path):
    args = settings(tmp_path)
    torch.multiprocessing.spawn(_distributed_run, (args, (tmp_path / 'first').as_uri()), nprocs=2)
    manifest = tmp_path / 'image_dir.txt'
    folder = Path(manifest.read_text().strip())
    original = {p: p.read_bytes() for p in folder.glob('*.png')}
    assert len(original) == 11
    manifest.unlink()
    (folder / '00004.png').write_bytes(b'incomplete')
    (folder / '00008.png').unlink()
    (folder / '00009.png').unlink()
    (folder / '00010.png').replace(folder / '00010.tmp.png')
    untouched = (folder / '00005.png').stat().st_mtime_ns
    args.resume_samples = folder
    validate_args(args)
    torch.multiprocessing.spawn(_distributed_run, (args, (tmp_path / 'second').as_uri()), nprocs=2)
    assert Path(manifest.read_text().strip()) == folder
    assert (folder / '00005.png').stat().st_mtime_ns == untouched
    assert {p: p.read_bytes() for p in folder.glob('*.png')} == original
    with pytest.raises(ValueError, match='world_size'):
        prepare_samples(folder, args, 80, 1)
    args.seed += 1
    with pytest.raises(ValueError, match='seed'):
        prepare_samples(folder, args, 80, 2)


def test_legacy_run(tmp_path):
    args = settings(tmp_path)
    folder = tmp_path / 'epoch80-cfg1.5-abc'
    folder.mkdir()
    args.resume_samples = folder
    args.class_num, args.img_size = 1000, 256
    argv = ['torchrun', '--nproc_per_node=8', 'main_jit.py', '--evaluate_gen', '--samples_only',
            '--checkpoint', 'old', '--cfg_pixel', '2', '--checkpoint', args.checkpoint,
            '--output_dir', str(tmp_path), '--cfg_pixel', '1.5', '--num_images', '11', '--gen_bsz', '2']
    (tmp_path / 'sampling.log').write_text(shlex.join(argv) + '\n')
    with pytest.raises(ValueError, match='world size'):
        prepare_samples(folder, args, 80, 4)
    args.gen_bsz = 16
    with pytest.raises(ValueError, match='gen_bsz'):
        prepare_samples(folder, args, 80, 8)
    args.gen_bsz = 2
    prepare_samples(folder, args, 80, 8)
    assert (folder / 'sampling.json').is_file()
    (folder / '00011.png').touch()
    with pytest.raises(ValueError, match='Unexpected image'):
        image_indices(folder, 11)
    args.samples_only = False
    with pytest.raises(ValueError, match='samples_only'):
        validate_args(args)


def test_legacy_raev2_guidance(tmp_path):
    args = settings(tmp_path)
    folder = tmp_path / 'epoch80-cfg1.5-abc'
    folder.mkdir()
    args.resume_samples = folder
    args.class_num, args.img_size = 1000, 256
    args.raev2_config = str(tmp_path / 'sampler.yaml')
    argv = ['torchrun', '--nproc_per_node=8', 'main_jit.py', '--evaluate_gen', '--samples_only',
            '--checkpoint', args.checkpoint, '--output_dir', str(tmp_path),
            '--cfg_pixel', '1.5', '--num_images', '11', '--gen_bsz', '2']
    (tmp_path / 'sampling.log').write_text(
        shlex.join(argv) + '\n'
        f'Loaded stage2.models.DDT.DiTwDDTHeadIG from {args.raev2_checkpoint}\n'
        'RAEv2 sampler ready: steps=100, CFG=1.0, IG=1.78, latent_size=(1024, 16, 16)\n')
    config = Path(args.raev2_config)
    config.write_text('sampler: {num_steps: 100}\nguidance: {ig: {scale: 1.0}}\n')
    with pytest.raises(ValueError, match='IG'):
        prepare_samples(folder, args, 80, 8)
    assert not (folder / 'sampling.json').exists()
    config.write_text('sampler: {num_steps: 100}\nguidance: {ig: {scale: 1.78}}\n')
    prepare_samples(folder, args, 80, 8)
    assert (folder / 'sampling.json').is_file()
