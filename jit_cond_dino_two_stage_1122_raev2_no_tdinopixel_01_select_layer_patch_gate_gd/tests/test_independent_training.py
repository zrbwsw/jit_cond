import copy
from itertools import permutations
from pathlib import Path

import main_jit

import pytest
import torch
from PIL import Image
from torch import nn

import denoiser
from grounding_evaluation import ValGroundingProvider
from checkpoint_io import initialize_ema, latent_spec, read_checkpoint, resume_model, use_ema
from main_jit import get_args_parser, resolve_dino_pixel_time, validate_args
from util.misc import add_weight_decay, save_model


class TinyEncoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.embed_dim = 1024
        self.weight = nn.Parameter(torch.tensor(2.0))

    def encode(self, x):
        pooled = torch.nn.functional.adaptive_avg_pool2d(x.mean(1, keepdim=True), 16)
        return pooled.expand(-1, self.embed_dim, -1, -1) * self.weight


class TinyPixel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.2))
        self.calls = []

    def forward(self, z, t, y, grounding_tokens=None, grounding_mask=None):
        self.calls.append((grounding_tokens, grounding_mask))
        condition = grounding_tokens.mean((1, 2))
        if isinstance(grounding_mask, bool) and not grounding_mask:
            condition = torch.zeros_like(condition)
        elif grounding_mask is not None:
            condition = condition * grounding_mask.to(condition.dtype)
        return self.weight * z + condition[:, None, None, None]


@pytest.fixture
def args(tmp_path):
    stats_path = tmp_path / "stats.pt"
    torch.save({
        "mean": torch.zeros(1024, 16, 16),
        "var": torch.ones(1024, 16, 16),
    }, stats_path)
    args = get_args_parser().parse_args(["--dino_stat_path", str(stats_path)])
    args.output_dir = str(tmp_path)
    args.device = "cpu"
    args.class_num = 4
    args.label_drop_prob = args.grounding_drop_p = 0.0
    args.steps_pixel = 2
    args.latent_spec = latent_spec(args)
    return args


@pytest.fixture(autouse=True)
def tiny_models(monkeypatch):
    monkeypatch.setattr(denoiser, "DINOv3Lk7Encoder", TinyEncoder)
    from model_jit import JiT_models
    monkeypatch.setitem(JiT_models, "JiT-B/16", TinyPixel)


def batch():
    return torch.rand(3, 3, 256, 256) * 2 - 1, torch.tensor([0, 1, 2])


def test_clean_grounding_and_gradient(args):
    model = denoiser.Denoiser(args).train()
    images, labels = batch()
    loss, metrics = model(images, labels)
    loss.backward()
    tokens, mask = model.net.calls[0]
    assert tokens.shape == (3, 256, 1024)
    expected = model.dino_encoder.encode((images + 1.0) * 0.5)
    torch.testing.assert_close(tokens, expected.flatten(2).transpose(1, 2))
    assert mask.all()
    assert metrics["loss_pixel"] == pytest.approx(loss.item())
    assert model.net.weight.grad is not None
    assert model.dino_encoder.weight.grad is None
    initialize_ema(model)
    model.update_ema()
    assert model.method_dino == "raev2"
    assert model.steps_dino == 100
    assert model.cfg_dino == 1.0
    assert model.cfg_interval_dino == (0.0, 1.0)


def test_dino_encoder_normalizes_zero_to_one_images(tmp_path, monkeypatch):
    from stage1 import dinov3_k7_encoder

    class Backbone(nn.Module):
        embed_dim = 1024

        def get_intermediate_layers(self, x, n, **kwargs):
            self.normalized_input = x.clone()
            tokens = x.mean((1, 2, 3))[:, None, None].expand(-1, 256, self.embed_dim)
            return [tokens for _ in n]

    backbone = Backbone()
    monkeypatch.setattr(dinov3_k7_encoder, "load_dinov3_vit_l16", lambda *args, **kwargs: backbone)
    stats_path = tmp_path / "encoder_stats.pt"
    torch.save({"mean": torch.zeros(1024, 16, 16), "var": torch.ones(1024, 16, 16)}, stats_path)
    encoder = dinov3_k7_encoder.DINOv3Lk7Encoder(stat_path=str(stats_path))
    images01 = torch.rand(2, 3, 256, 256)
    latent = encoder.encode(images01)
    expected_input = (images01 - encoder.img_mean) / encoder.img_std
    torch.testing.assert_close(backbone.normalized_input, expected_input)
    expected_latent = expected_input.mean((1, 2, 3)) * 2
    torch.testing.assert_close(latent, expected_latent[:, None, None, None].expand(-1, 1024, 16, 16))


def test_dropout_masks_grounding(args):
    args.grounding_drop_p = 1.0
    model = denoiser.Denoiser(args).train()
    model(*batch())
    _, mask = model.net.calls[0]
    assert not mask.any()


def test_independent_pixel_masks(args):
    args.label_drop_prob = args.grounding_drop_p = 0.5
    model = denoiser.Denoiser(args).train()
    labels = torch.arange(128) % args.class_num
    torch.manual_seed(73)
    expected_labels = torch.rand(labels.shape) >= 0.5
    expected_grounding = torch.rand(labels.shape) >= 0.5
    torch.manual_seed(73)
    dropped_labels, grounding_drop = model.drop_pixel_condition(labels)
    grounding_keep = ~grounding_drop
    torch.testing.assert_close(dropped_labels, torch.where(expected_labels, labels, args.class_num))
    torch.testing.assert_close(grounding_keep, expected_grounding)
    assert set(zip(expected_labels.tolist(), grounding_keep.tolist())) == {
        (True, True), (False, True), (True, False), (False, False),
    }
    kept_labels, grounding_drop = model.eval().drop_pixel_condition(labels)
    torch.testing.assert_close(kept_labels, labels)
    assert not grounding_drop.any()


def test_generate_uses_conditional_and_unconditional_branches(args):
    model = denoiser.Denoiser(args).eval()
    model.steps_pixel = 1
    model.sample_dino_latent = lambda labels: torch.ones(
        len(labels), 1024, 16, 16, device=labels.device)
    images = model.generate(torch.tensor([0, 1]))
    assert images.shape == (2, 3, 256, 256)
    assert torch.isfinite(images).all()
    assert len(model.net.calls) == 2
    assert model.net.calls[0][1] is None
    assert model.net.calls[1][1] is False


def test_grounding_provider_loads_class_matched_clean_images(tmp_path):
    for class_name, colors in (("class0", [(0, 127, 255)]), ("class1", [(255, 0, 127), (0, 127, 255)])):
        (tmp_path / "val" / class_name).mkdir(parents=True)
        for index, color in enumerate(colors):
            Image.new("RGB", (256, 256), color).save(tmp_path / "val" / class_name / f"{index}.png")
    provider = ValGroundingProvider(tmp_path, 256, 2)
    images = provider.load_batch([0, 1, 1], [0, 0, 1])
    colors = torch.tensor([(0, 127, 255), (255, 0, 127), (0, 127, 255)], dtype=torch.float32)
    expected = colors[:, None, None, :].permute(0, 3, 1, 2).expand(-1, -1, 256, 256) / 127.5 - 1
    torch.testing.assert_close(images, expected)


def test_configure_and_generate_real_clean_grounding(args, tmp_path):
    for label in range(args.class_num):
        class_dir = tmp_path / "train" / f"class{label}"
        class_dir.mkdir(parents=True)
        for index in range(2):
            value = 0 if label == 1 else 255 if label == 2 else 127
            Image.new("RGB", (256, 256), (value, value, value)).save(class_dir / f"{index}.png")
    args.data_path = str(tmp_path)
    args.grounding_split = "train"
    args.num_images = 8
    args.gen_bsz = 2
    model = denoiser.Denoiser(args).eval()
    model.steps_pixel = 1
    main_jit.configure_grounding_dataset(model, args)
    images = model.generate(torch.tensor([1, 2]))
    clean_images = torch.stack((
        torch.full((3, 256, 256), -1.0), torch.full((3, 256, 256), 1.0)))
    expected = model._as_tokens(model.encode_grounding(clean_images))
    torch.testing.assert_close(model.net.calls[0][0], expected)
    assert model.net.calls[0][0] is model.net.calls[1][0]
    assert model.raev2_sampler is None
    assert model.method_dino == "realtrain"
    assert model.steps_dino == 0
    assert images.shape == (2, 3, 256, 256)


@pytest.mark.parametrize("positive, reference", list(permutations(("v_1_1", "v_0_1", "v_1_0", "v_0_0"), 2)))
def test_pixel_cfg_pair(args, positive, reference):
    args.cfg_branches_pixel = [positive, reference]
    model = denoiser.Denoiser(args).eval()
    labels = torch.tensor([1, 2])
    t = torch.tensor([0.0, 0.5]).view(2, 1, 1, 1)
    tokens = torch.ones(2, 4, 8)

    def predict(x, time, y, grounding_tokens=None, grounding_mask=None):
        assert grounding_tokens is tokens
        value = 2 * (y != args.class_num).float() + int(grounding_mask is not False)
        return value.view_as(x)

    model.net.forward = predict
    codes = {"v_1_1": 3, "v_0_1": 1, "v_1_0": 2, "v_0_0": 0}
    pos, ref = codes[positive], codes[reference]
    expected = torch.tensor([pos, ref + args.cfg_pixel * (pos - ref)]).view_as(t) / (1 - t)
    torch.testing.assert_close(model._velocity_pixel(torch.zeros_like(t), t, labels, tokens), expected)


def test_cfg_branches_must_be_distinct(args):
    args.cfg_branches_pixel = ["v_1_1", "v_1_1"]
    with pytest.raises(ValueError, match="two distinct"):
        validate_args(args)


def test_missing_raev2_sampling_config_fails_clearly(args):
    model = denoiser.Denoiser(args)
    with pytest.raises(ValueError, match="raev2_checkpoint and --raev2_config"):
        model.sample_dino_latent(torch.tensor([0]))
    args.condition_mode_pixel = "pred"
    with pytest.raises(ValueError, match="raev2_checkpoint and --raev2_config"):
        validate_args(args)


def test_clean_mode_does_not_require_raev2_sampling_config(args):
    args.online_eval = True
    validate_args(args)
    assert not args.raev2_checkpoint and not args.raev2_config


def test_default_experiment_directory_name(args, monkeypatch):
    args.output_dir = ""
    args.condition_mode_pixel = "clean"
    args.epochs = 80

    def stop_after_naming(_):
        raise RuntimeError("stop after naming")

    monkeypatch.setattr(main_jit, "initialize_run", stop_after_naming)
    with pytest.raises(RuntimeError, match="stop after naming"):
        main_jit.main(args)
    assert Path(args.output_dir).name == "stage1-dinov3l-k7-raev2-stage2-jitb-clean-4567-patch-gate-gd-e80"


def test_checkpoint_roundtrip(args):
    model = denoiser.Denoiser(args)
    initialize_ema(model)
    optimizer = torch.optim.AdamW(add_weight_decay(model), lr=1e-4)
    save_model(args, model, optimizer, epoch=3, epoch_name="last")
    checkpoint = read_checkpoint(Path(args.output_dir) / "checkpoint-last.pth")
    checkpoint["args"] = dict(vars(checkpoint["args"]))
    for key in ("condition_mode_pixel", "noise_beta_dino_pixel",
                "t_dino_pixel_left", "t_dino_pixel_right", "t_dino_pixel"):
        checkpoint["args"].pop(key)
    resumed = denoiser.Denoiser(args)
    resumed_optimizer = torch.optim.AdamW(add_weight_decay(resumed), lr=1e-4)
    resume_model(resumed, resumed_optimizer, checkpoint, args)
    assert args.start_epoch == 3
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key])
    torch.testing.assert_close(model.ema_params1, resumed.ema_params1)


def test_ema_restores_model_on_error(args):
    model = denoiser.Denoiser(args)
    initialize_ema(model)
    original = copy.deepcopy(model.state_dict())
    model.ema_params1[0].fill_(7)
    with pytest.raises(RuntimeError, match="probe"):
        with use_ema(model):
            raise RuntimeError("probe")
    for key, value in original.items():
        torch.testing.assert_close(value, model.state_dict()[key])


def test_official_raev2_sampling_config():
    from omegaconf import OmegaConf
    from configs.stage2 import Stage2Config

    import configs.stage2
    root = Path(configs.stage2.__file__).resolve().parents[2]
    path = root / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml"
    config = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(Stage2Config), OmegaConf.load(path)))
    assert config.sampler.num_steps == 100
    assert config.guidance.cfg.scale == 1.0
    assert config.guidance.ig.scale == 1.78
    assert config.guidance.ig.t_min == 0.1
    assert config.guidance.ig.t_max == 1.0
    assert tuple(config.misc.latent_size) == (1024, 16, 16)


def test_noised_grounding_matches_time_interpolation(args):
    args.condition_mode_pixel = "noised"
    model = denoiser.Denoiser(args).train()
    images, labels = batch()
    clean = model.encode_grounding(images)
    torch.manual_seed(123)
    tokens, t_d_p = model.prepare_grounding_pixel(images, labels)
    torch.manual_seed(123)
    expected_t = 0.75 + 0.25 * torch.rand(len(labels))
    expected = expected_t.view(-1, 1, 1, 1) * clean
    expected = expected + (1 - expected_t.view(-1, 1, 1, 1)) * torch.randn_like(clean)
    torch.testing.assert_close(t_d_p, expected_t)
    torch.testing.assert_close(tokens, expected.flatten(2).transpose(1, 2))
    _, metrics = model(images, labels)
    assert 0.75 <= metrics["t_d_p"] < 1


@pytest.mark.parametrize("mode", ["clean", "noised", "pred"])
def test_generation_uses_sampled_tokens_only(args, mode):
    args.condition_mode_pixel = mode
    model = denoiser.Denoiser(args).eval()
    model.steps_pixel = 1
    model.sample_dino_latent = lambda labels: torch.ones(
        len(labels), 1024, 16, 16, device=labels.device)
    model.generate(torch.tensor([0, 1]))
    assert len(model.net.calls) == 2
    assert model.net.calls[0][0] is model.net.calls[1][0]
    assert model.net.calls[1][1] is False


def test_pred_grounding_uses_teacher_prediction(args):
    args.condition_mode_pixel = "pred"
    args.raev2_checkpoint = "teacher"
    args.raev2_config = "teacher"
    model = denoiser.Denoiser(args).train()
    images, labels = batch()
    clean = model.encode_grounding(images)

    class Predictor:
        def predict_clean(self, z_cond, t_dino, batch_labels):
            torch.testing.assert_close(batch_labels, labels)
            self.t_dino = t_dino
            return z_cond * 0.5 + 0.25

    model.raev2_sampler = Predictor()
    torch.manual_seed(123)
    tokens, t_d_p = model.prepare_grounding_pixel(images, labels)
    torch.manual_seed(123)
    expected_t = 0.75 + 0.25 * torch.rand(len(labels))
    expected = expected_t.view(-1, 1, 1, 1) * clean
    expected = expected + (1 - expected_t.view(-1, 1, 1, 1)) * torch.randn_like(clean)
    expected = expected * 0.5 + 0.25
    torch.testing.assert_close(tokens, expected.flatten(2).transpose(1, 2))
    torch.testing.assert_close(t_d_p, expected_t)
    torch.testing.assert_close(model.raev2_sampler.t_dino, expected_t)


def test_raev2_predict_clean_uses_complementary_time_and_full_output():
    from raev2_latent_sampler import RAEv2LatentSampler

    sampler = RAEv2LatentSampler.__new__(RAEv2LatentSampler)
    sampler.device = torch.device("cpu")
    sampler.latent_size = (1024, 16, 16)

    class Model(nn.Module):
        def forward(self, x, t, **kwargs):
            self.t = t
            self.kwargs = kwargs
            return x + 1, x - 1

    sampler.model = Model()
    z_cond = torch.randn(2, 1024, 16, 16)
    t_dino = torch.tensor([0.75, 0.9])
    labels = torch.tensor([3, 4])
    prediction = sampler.predict_clean(z_cond, t_dino, labels)
    torch.testing.assert_close(prediction, z_cond + 1)
    torch.testing.assert_close(sampler.model.t, 1 - t_dino)
    torch.testing.assert_close(sampler.model.kwargs["context"], labels)
    assert sampler.model.kwargs["attn_mask"] is None


def test_l16_grounding_projection_matches_raev2():
    from model_jit import JiT_models

    with torch.device("meta"):
        model = JiT_models["JiT-L/16"](
            input_size=256, in_channels=3, num_classes=1000, grounding_dim=1024)
    assert model.hidden_size == 1024
    assert len(model.blocks) == 24
    assert model.num_heads == 16
    assert model.grounding_proj.in_features == 1024
    assert model.grounding_proj.out_features == 1024


def test_custom_dino_pixel_time_range(args):
    args.condition_mode_pixel = "noised"
    args.t_dino_pixel_left = 0.5
    args.t_dino_pixel_right = 0.75
    model = denoiser.Denoiser(args).train()
    images, labels = batch()
    clean = model.encode_grounding(images)
    torch.manual_seed(123)
    tokens, t_d_p = model.prepare_grounding_pixel(images, labels)
    torch.manual_seed(123)
    expected_t = 0.5 + 0.25 * torch.rand(len(labels))
    expected = expected_t.view(-1, 1, 1, 1) * clean
    expected = expected + (1 - expected_t.view(-1, 1, 1, 1)) * torch.randn_like(clean)
    torch.testing.assert_close(t_d_p, expected_t)
    torch.testing.assert_close(tokens, expected.flatten(2).transpose(1, 2))


def test_fixed_dino_pixel_time(args):
    args.condition_mode_pixel = "noised"
    args.t_dino_pixel = 0.5
    model = denoiser.Denoiser(args).train()
    images, labels = batch()
    clean = model.encode_grounding(images)
    torch.manual_seed(123)
    tokens, t_d_p = model.prepare_grounding_pixel(images, labels)
    torch.manual_seed(123)
    expected = 0.5 * clean + 0.5 * torch.randn_like(clean)
    torch.testing.assert_close(t_d_p, torch.full((len(labels),), 0.5))
    torch.testing.assert_close(tokens, expected.flatten(2).transpose(1, 2))


def test_dino_pixel_time_defaults_and_validation(args):
    resolve_dino_pixel_time(args)
    assert args.t_dino_pixel_left == 0.75
    assert args.t_dino_pixel_right == 1.0
    assert args.t_dino_pixel is None
    args.t_dino_pixel_left = 0.8
    args.t_dino_pixel_right = 0.75
    with pytest.raises(ValueError, match="t_dino_pixel_left"):
        resolve_dino_pixel_time(args)
    args.t_dino_pixel_left = 0.75
    args.t_dino_pixel = 1.5
    with pytest.raises(ValueError, match="t_dino_pixel must"):
        resolve_dino_pixel_time(args)
