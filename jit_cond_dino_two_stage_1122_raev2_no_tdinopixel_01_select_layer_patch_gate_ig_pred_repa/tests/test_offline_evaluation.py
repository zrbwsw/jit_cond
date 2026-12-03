from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from engine_jit import evaluate
from evaluation.evaluate_fdr6 import _load_images, _png_paths, _validate_images
from evaluation.vendor.fd_evaluator.frechet import FrechetAccumulator, frechet_distance
from offline_sample import _publish_text, get_offline_parser


class TinyGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.ema_params1 = [torch.zeros(1)]
        self.ema_params2 = [torch.zeros(1)]
        self.method_dino = "raev2"
        self.steps_dino = 100
        self.cfg_dino = 1.0
        self.cfg_interval_dino = (0.0, 1.0)
        self.method_pixel = "heun"
        self.steps_pixel = 1
        self.cfg_pixel = 2.0
        self.cfg_interval_pixel = (0.1, 1.0)

    def generate(self, labels):
        images = labels.float().view(-1, 1, 1, 1) / 2 - 1
        return images.expand(-1, 3, 4, 4) + self.weight


def test_evaluate_retains_offline_images_and_returns_directory(tmp_path):
    model = TinyGenerator()
    args = SimpleNamespace(output_dir=str(tmp_path), num_images=4, class_num=4, img_size=4)
    image_dir = evaluate(model, args, 7, batch_size=1, log_writer=None)
    assert image_dir is not None
    paths = sorted(tmp_path.glob("epoch7-*/[0-9]*.png"))
    assert [path.name for path in paths] == ["00000.png", "00001.png", "00002.png", "00003.png"]
    assert image_dir == str(next(tmp_path.glob("epoch7-*")))


def test_image_loading_is_numeric_and_checks_expected_count(tmp_path):
    for name, value in (("10", 10), ("2", 2), ("1", 1)):
        Image.fromarray(np.full((4, 4, 3), value, dtype=np.uint8)).save(tmp_path / f"{name}.png")
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(tmp_path / "3.tmp.png")
    assert [path.stem for path in _png_paths(tmp_path)] == ["1", "2", "10"]
    images = _load_images(tmp_path, expected_count=3)
    assert images.shape == (3, 4, 4, 3) and images.dtype == np.uint8
    assert images[:, 0, 0, 0].tolist() == [1, 2, 10]
    with pytest.raises(ValueError, match="expected 4 images, found 3"):
        _load_images(tmp_path, expected_count=4)
    with pytest.raises(ValueError, match="at least two"):
        _validate_images(images[:1], "test")


def test_frechet_statistics_and_known_one_dimensional_distance():
    features = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    accumulator = FrechetAccumulator(2)
    accumulator.update(features)
    mu, sigma = accumulator.finalize()
    np_features = features.numpy()
    np.testing.assert_allclose(mu, np_features.mean(axis=0))
    np.testing.assert_allclose(sigma, np.cov(np_features, rowvar=False))
    assert frechet_distance(np.array([0.0]), np.array([[1.0]]),
                            np.array([1.0]), np.array([[4.0]])) == pytest.approx(2.0)


def test_fdr6_catalogue_matches_fd_loss_components():
    catalogue = yaml.safe_load((Path(__file__).parent.parent /
                                "evaluation/vendor/fd_evaluator/catalogue.yaml").read_text())
    assert catalogue["bundles"]["fdr6"] == [
        "inception", "convnext", "dinov2_cls", "mae_cls", "siglip_cls", "clip_cls",
    ]
    assert {name: catalogue["extractors"][name]["norm_const"]
            for name in catalogue["bundles"]["fdr6"]} == {
        "inception": 1.68, "convnext": 56.87, "dinov2_cls": 14.19,
        "mae_cls": 0.04, "siglip_cls": 0.60, "clip_cls": 5.60,
    }


def test_offline_parser_and_atomic_completion_markers(tmp_path):
    args = get_offline_parser().parse_args([
        "--dino_stat_path", "stats", "--checkpoint", "checkpoint-80.pth",
    ])
    assert args.evaluate_gen
    destination = tmp_path / "image_dir.txt"
    _publish_text(destination, "/tmp/images\n")
    assert destination.read_text() == "/tmp/images\n"
    assert not (tmp_path / "image_dir.txt.incomplete").exists()
