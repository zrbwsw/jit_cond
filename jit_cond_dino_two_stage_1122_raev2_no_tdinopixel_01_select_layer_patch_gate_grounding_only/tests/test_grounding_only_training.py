import copy
from pathlib import Path

import main_jit

import pytest
import torch
from torch import nn

import denoiser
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

    def forward(self, z, t, *, grounding_tokens=None, grounding_mask=None):
        self.calls.append((grounding_tokens, grounding_mask))
        if grounding_tokens is None:
            return self.weight * z
        condition = grounding_tokens.mean((1, 2))
        if grounding_mask is not None:
            condition = condition * grounding_mask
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
    args.grounding_drop_p = 0.0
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


def test_dropout_masks_grounding(args):
    args.grounding_drop_p = 1.0
    model = denoiser.Denoiser(args).train()
    model(*batch())
    _, mask = model.net.calls[0]
    assert not mask.any()


def test_training_drops_only_grounding_per_sample(args):
    args.grounding_drop_p = 0.5
    model = denoiser.Denoiser(args)
    images, labels = batch()
    torch.manual_seed(73)
    expected = torch.rand(len(labels)) >= args.grounding_drop_p
    assert expected.any() and not expected.all()
    torch.manual_seed(73)
    loss1, _ = model(images, labels)
    torch.testing.assert_close(model.net.calls[-1][1], expected)
    torch.manual_seed(73)
    loss2, _ = model(images, labels.roll(1))
    torch.testing.assert_close(loss1, loss2)
    model.eval()(images, labels)
    assert model.net.calls[-1][1] is None


def test_generate_passes_true_labels_only_to_raev2(args):
    model = denoiser.Denoiser(args).eval()
    labels = torch.tensor([2, 0])
    sampled = []

    def sample(y):
        sampled.append(y.clone())
        return y.float().view(-1, 1, 1, 1).expand(-1, 1024, 16, 16)

    model.sample_dino_latent = sample
    images = model.generate(labels)
    assert len(sampled) == 1
    torch.testing.assert_close(sampled[0], labels)
    assert images.shape == (2, 3, 256, 256) and images.isfinite().all()
    grounded = [g for g, mask in model.net.calls if g is not None]
    assert len(grounded) == 3 and all(g is grounded[0] for g in grounded)
    assert sum(g is None for g, _ in model.net.calls) == 3


def test_fixed_grounding_decodes_without_class_labels(args, monkeypatch):
    from model_jit import JiT, JiT_models

    args.img_size = 8

    def small_jit(**kwargs):
        return JiT(patch_size=4, hidden_size=32, depth=2, num_heads=4,
                   in_context_len=2, in_context_start=1, **kwargs)

    args.grounding_layers = [1]
    monkeypatch.setitem(JiT_models, args.model, small_jit)
    model = denoiser.Denoiser(args).eval()
    # Activate the zero-initialized paths so both the prefix and grounding affect the RGB output.
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        model.net.final_layer.linear.weight.normal_(std=0.1)
        model.net.grounding_proj.weight.normal_(std=0.1)
        for block in model.net.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.1)
        tokens = torch.randn(2, 4, 1024)
        torch.manual_seed(127)
        decoded = model.generate(grounding_tokens=tokens)
        torch.manual_seed(127)
        torch.testing.assert_close(decoded, model.generate(torch.tensor([3, 1]), grounding_tokens=tokens),
                                   atol=0, rtol=0)
        torch.manual_seed(127)
        assert not torch.allclose(decoded, model.generate(grounding_tokens=tokens + 1))


@pytest.mark.parametrize("scale", [0.0, 1.0, 2.0])
def test_grounding_cfg_interval_and_direction(args, scale):
    args.cfg_pixel = scale
    args.interval_min_pixel, args.interval_max_pixel = 0.1, 0.8
    model = denoiser.Denoiser(args).eval()
    t = torch.tensor([0.0, 0.1, 0.5, 0.8, 1.0]).view(-1, 1, 1, 1)
    x = torch.full_like(t, 0.5)
    tokens = torch.full((len(t), 4, 8), 2.0)
    effective = torch.tensor([1.0, 1.0, scale, 1.0, 1.0]).view_as(t)
    expected = (0.2*x - x + effective*2.0) / (1 - t).clamp_min(args.t_eps)
    torch.testing.assert_close(model._velocity_pixel(x, t, tokens), expected)
    assert len(model.net.calls) == (1 if scale == 1.0 else 2)


def test_missing_raev2_sampling_config_fails_clearly(args):
    model = denoiser.Denoiser(args)
    with pytest.raises(ValueError, match="raev2_checkpoint and --raev2_config"):
        model.sample_dino_latent(torch.tensor([0]))
    args.online_eval = True
    with pytest.raises(ValueError, match="raev2_checkpoint and --raev2_config"):
        validate_args(args)
    args.online_eval = False
    args.condition_mode_pixel = "pred"
    with pytest.raises(ValueError, match="raev2_checkpoint and --raev2_config"):
        validate_args(args)


def test_default_experiment_directory_name(args, monkeypatch):
    args.output_dir = ""
    args.condition_mode_pixel = "pred"
    args.epochs = 80
    args.raev2_checkpoint = "teacher"
    args.raev2_config = "teacher"

    def stop_after_naming(_):
        raise RuntimeError("stop after naming")

    monkeypatch.setattr(main_jit, "initialize_run", stop_after_naming)
    with pytest.raises(RuntimeError, match="stop after naming"):
        main_jit.main(args)
    assert Path(args.output_dir).name == "stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-4567-patch-gate-grounding-only-e80"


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
    checkpoint["training_stage"] = "pixel_patch_gate"
    with pytest.raises(ValueError, match="another training stage"):
        resume_model(resumed, resumed_optimizer, checkpoint, args)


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
    assert model.net.calls[0][0] is not None and model.net.calls[1][0] is None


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
    model.grounding_drop_p = 1.0
    model(images, labels)
    assert not model.net.calls[-1][1].any()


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
            input_size=256, in_channels=3, grounding_dim=1024)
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
