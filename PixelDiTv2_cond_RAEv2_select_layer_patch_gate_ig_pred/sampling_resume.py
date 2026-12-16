"""Resume offline PNG generation with the original rank, batch and seed layout."""
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import shlex
import tempfile

from PIL import Image


_FIELDS = (
    'model', 'depth', 'class_num', 'img_size', 'grounding_layers', 'grounding_final',
    'repa_weight', 'condition_mode_pixel', 'steps_raev2', 'sampling_method_pixel',
    'steps_pixel', 'cfg_pixel', 'cfg_branches_pixel', 'interval_min_pixel',
    'interval_max_pixel', 'noise_scale_pixel', 't_eps', 'num_images', 'seed', 'gen_bsz',
)


def _weights(path):
    path = Path(path).expanduser().resolve(strict=True)
    info = path.stat()
    return [str(path), info.st_size, info.st_mtime_ns]


def _pixel_checkpoint(args):
    from util.training import resolve_checkpoint

    return resolve_checkpoint(args.checkpoint or args.resume).resolve()


def _check_legacy(folder, args, world):
    # Old offline_sample_eval.sh logged the launcher's shell-quoted argv.
    # Parse it as data. Repeated options must follow argparse's last-value rule.
    from main_jit import get_args_parser

    with (folder.parent / 'sampling.log').open() as log:
        command = shlex.split(log.readline())
        # Old launchers passed the RAE checkpoint via the environment, outside argv.
        for line in islice(log, 100):
            if 'Loaded stage2.models.' in line and ' from ' in line:
                if not Path(line.split(' from ', 1)[1].strip()).samefile(args.raev2_checkpoint):
                    raise ValueError('RAEv2 checkpoint differs from sampling.log')
            if 'RAEv2 sampler ready:' in line:
                from omegaconf import OmegaConf

                config = OmegaConf.load(args.raev2_config)
                match = re.search(r'steps=(\d+), CFG=([^,]+), IG=([^,]+),', line)
                steps = args.steps_raev2 or OmegaConf.select(config, 'sampler.num_steps', default=50)
                cfg = OmegaConf.select(config, 'guidance.cfg.scale', default=1.0)
                ig = OmegaConf.select(config, 'guidance.ig.scale', default=1.0)
                if not match or tuple(map(float, match.groups())) != (steps, cfg, ig):
                    raise ValueError('RAEv2 steps, CFG or IG differ from sampling.log')
                break
    entry = next((i for i, arg in enumerate(command) if Path(arg).name == 'main_jit.py'), None)
    if entry is None:
        raise ValueError('Missing original main_jit.py invocation in sampling.log')
    if f'--nproc_per_node={world}' not in command[:entry]:
        raise ValueError('Cannot verify original world size in sampling.log')
    old = get_args_parser().parse_args(command[entry + 1:])
    if not (old.evaluate_gen and old.samples_only and Path(old.output_dir).resolve() == folder.parent
            and _pixel_checkpoint(old) == _pixel_checkpoint(args)):
        raise ValueError('Original checkpoint or output directory differs from sampling.log')
    for key in _FIELDS:
        if getattr(args, key) != getattr(old, key):
            raise ValueError(f'Cannot resume with different {key}')
    if len(list(folder.parent.glob('epoch*-cfg*-*'))) != 1:
        raise ValueError('Ambiguous legacy run: expected exactly one PNG directory')


def prepare_samples(folder, args, epoch, world):
    """Called once on rank zero, before any PNG writes."""
    folder = folder.resolve()
    if not folder.name.startswith(f'epoch{epoch}-cfg{args.cfg_pixel}-'):
        raise ValueError('PNG directory does not match the checkpoint epoch and CFG')
    meta = folder / 'sampling.json'
    info = {key: getattr(args, key) for key in _FIELDS}
    info.update(world_size=world, epoch=epoch, checkpoint=_weights(_pixel_checkpoint(args)),
                raev2_checkpoint=_weights(args.raev2_checkpoint),
                raev2_config_sha256=hashlib.sha256(Path(args.raev2_config).read_bytes()).hexdigest(),
                stats_sha256=args.latent_spec['stats_sha256'])
    if meta.exists():
        previous = json.loads(meta.read_text())
        for key, value in info.items():
            if previous.get(key) != value:
                raise ValueError(f'Cannot resume with different {key}')
    else:
        if args.resume_samples:
            _check_legacy(folder, args, world)
        with tempfile.NamedTemporaryFile(mode='w', dir=folder, delete=False) as tmp:
            json.dump(info, tmp, indent=2)
        Path(tmp.name).replace(meta)


def image_indices(folder, count):
    """Reject extra files that the downstream FDR6 loader would count as images."""
    indices = set()
    for path in folder.iterdir():
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg') or path.name.endswith('.tmp.png'):
            continue
        if (not path.stem.isdecimal() or int(path.stem) >= count
                or path.name != f'{int(path.stem):05d}.png' or path.is_symlink() or not path.is_file()):
            raise ValueError(f'Unexpected image in sampling directory: {path}')
        indices.add(int(path.stem))
    return indices


def valid_png(path, size):
    try:
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode != 'RGB' or image.size != (size, size):
                return False
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except OSError as exc:
        # PIL raises OSError without errno for broken streams. Propagate disk errors.
        if exc.errno is not None and not isinstance(exc, FileNotFoundError):
            raise
        return False
    except (SyntaxError, ValueError):
        return False


def save_png(pixel, path):
    # A killed writer may leave a temporary file. The evaluator ignores .tmp.png.
    tmp = path.with_suffix('.tmp.png')
    Image.fromarray(pixel).save(tmp)
    tmp.replace(path)
