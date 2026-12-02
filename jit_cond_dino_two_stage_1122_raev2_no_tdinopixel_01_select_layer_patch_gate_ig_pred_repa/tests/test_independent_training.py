import copy
from itertools import permutations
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
    hidden_size = 8

    def __init__(self, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.2))
        self.calls = []

    def forward(self, z, t, y, grounding_tokens=None, grounding_mask=None, repa_align_layer=None):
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
    args.repa_weight = 0.0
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
    assert Path(args.output_dir).name == "stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-ig-pred-4567-patch-gate-repa-e80"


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


@pytest.mark.parametrize(("scale", "lo", "hi"), [(1.78, 0.1, 1.0), (2.25, 0.25, 0.75), (1.0, 0.25, 0.75)])
def test_raev2_ig_pred_matches_official_single_forward(scale, lo, hi):
    from types import SimpleNamespace
    from configs.stage2 import Stage2Config
    from raev2_latent_sampler import RAEv2LatentSampler
    from stage2.models.DDT import DiTwDDTHeadIG
    from utils.guidance_utils import forward_with_internalguidance

    torch.manual_seed(27)
    sampler = RAEv2LatentSampler.__new__(RAEv2LatentSampler)
    sampler.device = torch.device("cpu")
    sampler.latent_size = (4, 4, 4)
    sampler.config = Stage2Config()
    sampler.config.transport.prediction = "x"
    ig = sampler.config.guidance.ig
    ig.scale, ig.t_min, ig.t_max = scale, lo, hi
    sampler.model = DiTwDDTHeadIG(input_size=4, in_channels=4, hidden_size=[32, 32],
                                  depth=[2, 1], num_heads=[4, 4], base_model_depth=1,
                                  cond_arch=SimpleNamespace(num_t_tokens=1, num_c_tokens=1)).eval()
    with torch.no_grad():
        # Both prediction heads are zero-initialized in a fresh DDT.
        for head in (sampler.model.final_layer, sampler.model.base_final_layer):
            nn.init.normal_(head.linear.weight, std=0.05)
    t_dino = torch.tensor([1.0, 0.95, 0.9, 0.75, 0.5, 0.25, 0.0])
    labels = torch.arange(len(t_dino))
    z_cond = torch.randn(len(labels), *sampler.latent_size, requires_grad=True)
    calls = []
    hook = sampler.model.register_forward_hook(
        lambda _, inputs, kwargs, outputs: calls.append((inputs, kwargs, outputs)), with_kwargs=True)
    prediction = sampler.predict_clean(z_cond, t_dino, labels)
    hook.remove()
    assert len(calls) == 1 and not prediction.requires_grad
    (x, t), kwargs, (full, base) = calls[0]
    torch.testing.assert_close(x, z_cond)
    torch.testing.assert_close(t, 1 - t_dino)
    torch.testing.assert_close(kwargs["context"], labels)
    assert not torch.equal(full, base)
    inside = (t >= lo) & (t <= hi)
    assert torch.equal(prediction[~inside], full[~inside])
    if scale == 1.0:
        assert torch.equal(prediction, full)
    else:
        torch.testing.assert_close(prediction[inside], base[inside] + scale * (full[inside] - base[inside]))
    # The official sampler accepts a doubled input; its pure-IG wrapper runs only the first half.
    with torch.no_grad():
        reference = forward_with_internalguidance(
            sampler.model, torch.cat([x, x]), torch.cat([t, t]), scale, (lo, hi),
            context=torch.cat([labels, labels]), attn_mask=None)
    torch.testing.assert_close(prediction, reference[:len(labels)])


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

def test_ig_pred_with_repa_trains_and_resumes_without_teacher_at_sampling(args, monkeypatch):
    from model_jit import JiT, JiT_models
    from torch.nn import functional as F

    class Teacher(nn.Module):
        def __init__(self, weights_path):
            super().__init__()
            self.basis = nn.Parameter(torch.randn(768))

        def forward(self, clean, patch_size):
            self.clean = clean
            rgb = F.avg_pool2d(clean, patch_size).flatten(2).transpose(1, 2)
            self.target = rgb.mean(-1, keepdim=True) + self.basis
            return self.target

    class DDT:
        def predict_clean(self, z, t, y):
            self.labels = y
            return z

    def tiny_jit(**kwargs):
        return JiT(hidden_size=32, depth=8, num_heads=4, patch_size=2, bottleneck_dim=8,
                   in_context_len=2, in_context_start=4, **kwargs)

    monkeypatch.setattr(denoiser, "REPATeacher", Teacher)
    monkeypatch.setitem(JiT_models, args.model, tiny_jit)
    args.img_size = 32
    args.condition_mode_pixel = "pred"
    args.raev2_checkpoint = args.raev2_config = "synthetic"
    args.repa_weight = 0.5
    resolve_dino_pixel_time(args)
    model = denoiser.Denoiser(args).train()
    model.raev2_sampler = DDT()
    model.grounding_drop_p = model.label_drop_prob = 1.0
    images, labels = torch.rand(2, 3, 32, 32) * 2 - 1, torch.tensor([0, 1])
    student, projected, block_output = [], [], []
    model.net.blocks[7].register_forward_hook(lambda _, inputs, out: block_output.append(out.detach()))
    model.repa_projection.register_forward_pre_hook(lambda _, inputs: student.append(inputs[0].detach()))
    model.repa_projection.register_forward_hook(lambda _, inputs, out: projected.append(out.detach()))
    with torch.compiler.set_stance("force_eager"):
        loss, metrics = model(images, labels)
        loss.backward()
    torch.testing.assert_close(model.raev2_sampler.labels, labels)
    torch.testing.assert_close(model.repa_encoder.clean, (images + 1) / 2)
    assert student[0].shape == (2, 256, 32) and projected[0].shape == (2, 256, 768)
    torch.testing.assert_close(student[0], block_output[0][:, 2:])
    cosine = (1 - F.cosine_similarity(projected[0], model.repa_encoder.target, dim=-1)).mean().item()
    assert metrics["cos_loss"] == pytest.approx(cosine)
    assert loss.item() == pytest.approx(metrics["loss_pixel"] + 0.5 * cosine)
    assert model.repa_projection[0].weight.grad.abs().sum() > 0
    assert model.net.x_embedder.proj2.weight.grad.abs().sum() > 0
    assert not model.repa_encoder.training and model.repa_encoder.basis.grad is None

    optimizer = torch.optim.AdamW(add_weight_decay(model), lr=1e-4)
    initialize_ema(model)
    optimizer.step()
    model.update_ema()
    save_model(args, model, optimizer, epoch=1, epoch_name="last")
    checkpoint = read_checkpoint(Path(args.output_dir) / "checkpoint-last.pth")
    assert not any(k.startswith("repa_encoder.") for k in checkpoint["model"])
    for key in ("model", "model_ema1", "model_ema2"):
        assert "repa_projection.0.weight" in checkpoint[key]
    resumed = denoiser.Denoiser(args)
    resumed_optimizer = torch.optim.AdamW(add_weight_decay(resumed), lr=1e-4)
    resume_model(resumed, resumed_optimizer, checkpoint, args)
    torch.testing.assert_close(resumed.repa_projection[0].weight, model.repa_projection[0].weight)
    torch.testing.assert_close(resumed.ema_params1, model.ema_params1)

    args.evaluate_gen = True

    def unexpected_teacher(**kwargs):
        pytest.fail("generation loaded the training-only REPA teacher")

    monkeypatch.setattr(denoiser, "REPATeacher", unexpected_teacher)
    sampling = denoiser.Denoiser(args).eval()
    resume_model(sampling, None, checkpoint, args)
    sampling.repa_projection.register_forward_hook(
        lambda *_: pytest.fail("generation ran the training-only projection"))
    with use_ema(sampling), torch.compiler.set_stance("force_eager"):
        rgb = sampling.generate(labels, grounding_tokens=torch.randn(2, 256, 1024))
    assert rgb.shape == images.shape and rgb.isfinite().all()


def test_repa_recipe_defaults():
    opts = get_args_parser().parse_args(["--dino_stat_path", "stats"])
    assert (opts.repa_weight, opts.repa_align_layer) == (0.5, 8)
