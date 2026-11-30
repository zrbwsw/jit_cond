import json
from types import SimpleNamespace

import pytest
import torch

from engine_jit import evaluate
from latent_cache import LatentCacheReader, cache_raev2_latents


class FakeSampler:
    latent_size = (2, 2, 2)

    def __init__(self):
        self.calls = 0

    def sample_dino_latent(self, labels):
        values = torch.arange(len(labels) * 8, dtype=torch.float32).reshape(len(labels), 2, 2, 2)
        values = values + self.calls * 100
        self.calls += 1
        return values


def cache_args(tmp_path):
    checkpoint = tmp_path / "teacher.pt"
    config = tmp_path / "sampling.yaml"
    checkpoint.write_bytes(b"teacher")
    config.write_text("sampler: 100\n", encoding="utf-8")
    return SimpleNamespace(
        latent_cache_dir=str(tmp_path / "cache"),
        raev2_checkpoint=str(checkpoint),
        raev2_config=str(config),
        num_images=4,
        class_num=2,
        img_size=4,
        seed=0,
        latent_spec={"stats": "test"},
    )


def test_per_image_cache_roundtrip_with_padding_and_new_batch_size(tmp_path):
    args = cache_args(tmp_path)
    cache_raev2_latents(args, torch.device("cpu"), batch_size=3, sampler=FakeSampler())
    root = tmp_path / "cache"
    assert sorted(path.name for path in root.glob("*.pt")) == [
        "00000.pt", "00001.pt", "00002.pt", "00003.pt"
    ]
    with (root / "manifest.json").open(encoding="utf-8") as handle:
        assert json.load(handle)["complete"] is True

    saved = torch.load(root / "00000.pt", weights_only=True)
    assert saved.untyped_storage().nbytes() == saved.numel() * saved.element_size()

    reader = LatentCacheReader(args)
    first = reader.load([0, 1], torch.tensor([0, 0]), torch.device("cpu"))
    torch.testing.assert_close(first[0], saved)
    torch.testing.assert_close(first[1], torch.load(root / "00001.pt", weights_only=True))

    padded = reader.load([3, 4, 5], torch.tensor([1, 1, 1]), torch.device("cpu"))
    last = torch.load(root / "00003.pt", weights_only=True)
    for latent in padded:
        torch.testing.assert_close(latent, last)


class CachedPixel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.ema_params1 = [self.weight.detach().clone()]
        self.method_dino = "raev2"
        self.steps_dino = 100
        self.cfg_dino = 1.0
        self.cfg_interval_dino = (0.0, 1.0)
        self.method_pixel = "heun"
        self.steps_pixel = 1
        self.cfg_pixel = 2.9
        self.cfg_interval_pixel = (0.1, 1.0)
        self.cached = []

    def generate(self, labels, grounding_tokens=None, latent=None):
        assert grounding_tokens is None and latent is not None
        self.cached.append(latent)
        return torch.randn(len(labels), 3, 8, 8)


def test_engine_reuses_cache_with_different_batch_size(tmp_path):
    args = cache_args(tmp_path)
    cache_raev2_latents(args, torch.device("cpu"), batch_size=3, sampler=FakeSampler())
    args.output_dir = str(tmp_path / "pixel-eval")
    args.img_size = 256
    model = CachedPixel()
    evaluate(model, args, epoch=0, batch_size=2, log_writer=None)

    assert len(model.cached) == 2
    root = tmp_path / "cache"
    torch.testing.assert_close(model.cached[0][0], torch.load(root / "00000.pt", weights_only=True))
    torch.testing.assert_close(model.cached[1][0], torch.load(root / "00002.pt", weights_only=True))
    image_folders = list((tmp_path / "pixel-eval").glob("epoch*"))
    assert len(image_folders) == 1
    assert len(list(image_folders[0].glob("*.png"))) == 4


class RandomSampler:
    latent_size = (2, 2, 2)

    def sample_dino_latent(self, labels):
        return torch.randn(len(labels), *self.latent_size)


def test_cache_matches_online_pixel_rng_order(tmp_path):
    args = cache_args(tmp_path)
    torch.manual_seed(args.seed)
    sampler = RandomSampler()
    expected = []
    for labels in (torch.tensor([0, 0, 1]), torch.tensor([1, 1, 1])):
        expected.append(sampler.sample_dino_latent(labels))
        torch.randn(3, 3, args.img_size, args.img_size)

    cache_raev2_latents(args, torch.device("cpu"), batch_size=3, sampler=RandomSampler())
    root = tmp_path / "cache"
    torch.testing.assert_close(torch.load(root / "00000.pt", weights_only=True), expected[0][0])
    torch.testing.assert_close(torch.load(root / "00003.pt", weights_only=True), expected[1][0])


def test_cache_validates_metadata_and_refuses_overwrite(tmp_path):
    args = cache_args(tmp_path)
    cache_raev2_latents(args, torch.device("cpu"), batch_size=2, sampler=FakeSampler())
    with pytest.raises(FileExistsError, match="must be empty"):
        cache_raev2_latents(args, torch.device("cpu"), batch_size=2, sampler=FakeSampler())

    args.latent_spec = {"stats": "different"}
    with pytest.raises(ValueError, match="latent_spec"):
        LatentCacheReader(args)
