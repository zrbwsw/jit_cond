import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

import train_fd
from stage2.fd import engine, reference
from stage2.fd.evaluation import generated_collection
from stage2.fd.generator import OneStepDDT
from stage2.fd.losses import distance, prepare_reference
from stage2.fd.moments import Sums, covariance, features
from stage2.models.DDT import DiTwDDTHeadIG
from stage2.transport.transport import Transport


def tiny_ddt():
    model = DiTwDDTHeadIG(
        input_size=2,
        in_channels=4,
        hidden_size=[32, 32],
        depth=[2, 1],
        num_heads=[4, 4],
        base_model_depth=1,
        cond_arch=SimpleNamespace(num_t_tokens=4, num_c_tokens=8),
    )
    with torch.no_grad():
        model.final_layer.linear.weight.normal_(std=0.03)
        model.base_final_layer.linear.weight.normal_(std=0.03)
    return model


@pytest.mark.parametrize("scale", [1.0, 1.78])
def test_one_nfe_matches_official_endpoint(scale):
    ddt = tiny_ddt().eval()
    noise, y = torch.randn(3, 4, 2, 2), torch.tensor([2, 7, 4])
    t = torch.ones(3)
    full, base = ddt(noise, t, context=y, attn_mask=None)
    pred = base + scale * (full - base)
    step = noise - Transport(prediction="x").convert_model_pred(pred, noise, t)
    calls = []
    ddt.register_forward_pre_hook(lambda _, args: calls.append(args))
    actual = OneStepDDT(ddt, scale)(noise, y)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][1], t)
    torch.testing.assert_close(actual, step)
    actual.sum().backward()
    assert ddt.base_final_layer.linear.weight.requires_grad == (scale != 1)
    assert ddt.final_layer.linear.weight.grad.norm() > 0


def test_population_fd_gradient_and_views():
    torch.manual_seed(9)
    z = torch.randn(3, 4, 2, 2, requires_grad=True)
    views = features(z, 4)
    torch.testing.assert_close(views["global"], z.mean((2, 3)))
    torch.testing.assert_close(views["patch"], z.permute(0, 2, 3, 1).reshape(-1, 4))
    sampled = features(z, 2)["patch"].reshape(3, 2, 4)
    assert (sampled[:, 0] != sampled[:, 1]).any(-1).all()
    x = torch.randn(16, 4, dtype=torch.double)
    acc = Sums(4, "cpu")
    acc.add(x[:3])
    acc.add(x[3:])
    mu, m2 = acc.finish()
    cov = covariance(mu, m2)
    torch.testing.assert_close(cov, torch.cov(x.T, correction=0))
    ref = prepare_reference(mu, cov, 1e-6)
    assert distance(mu, cov, ref, 1e-6).item() == pytest.approx(0, abs=1e-12)
    torch.testing.assert_close(distance(mu + 2, cov, ref, 1e-6), mu.new_tensor(16.0))
    assert distance(mu, 2 * cov, ref, 1e-6) > 0

    def loss(y):
        m = y.mean(0)
        return distance(m, covariance(m, y.T @ y / len(y)), ref, 1e-6)

    assert torch.autograd.gradcheck(loss, (torch.randn_like(x).requires_grad_(),))
    with pytest.raises(FloatingPointError):
        prepare_reference(mu, -torch.eye(4), 1e-6)


def test_encoder_only_matches_released_rae_encode(tmp_path, monkeypatch):
    import encoders.vision_encoder as vision
    from stage1.rae import RAE

    class Tokens(nn.Module):
        patch_size = 16
        hidden_size = 1024

        def forward(self, rgb255):
            patch = torch.nn.functional.avg_pool2d(rgb255.mean(1, keepdim=True), 16)
            return patch.flatten(2).transpose(1, 2).expand(-1, -1, 1024)

    monkeypatch.setattr(vision, "create_encoder", lambda *args, **kwargs: Tokens())
    # Avoid downloading a decoder in the independent official RAE construction.
    monkeypatch.setattr("stage1.rae._load_decoder", lambda *args: nn.Identity())
    import stage1.rae

    monkeypatch.setattr(stage1.rae, "create_encoder", vision.create_encoder)
    stats = tmp_path / "stats.pt"
    torch.save({"mean": torch.randn(1024, 16, 16), "var": torch.rand(1024, 16, 16)}, stats)
    original = RAE(encoder_name=reference.ENCODER, normalization_stat_path=str(stats)).eval()
    offline = reference.make_encoder(stats, torch.device("cpu"))
    x = torch.rand(2, 3, 256, 256)
    torch.testing.assert_close(offline.encode(x), original.encode(x))
    assert not hasattr(offline, "decoder")


def test_e3_workflow_resume_fresh_fd_and_export(tmp_path, monkeypatch):
    torch.manual_seed(18)
    device = torch.device("cpu")
    # Use all real entry points and real DDT blocks with a small latent shape.
    spec_file = tmp_path / "model.yaml"
    recipe = OmegaConf.load(train_fd.ROOT / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml")
    recipe.stage_2.params.update(
        dict(
            input_size=2,
            in_channels=4,
            hidden_size=[32, 32],
            depth=[2, 1],
            num_heads=[4, 4],
            base_model_depth=1,
        )
    )
    recipe.misc.latent_size = [4, 2, 2]
    OmegaConf.save(recipe, spec_file)
    base = tiny_ddt()
    ckpt = tmp_path / "base.pt"
    torch.save({"ema": base.state_dict(), "model": {}}, ckpt)
    cfg = OmegaConf.load(train_fd.DEFAULT_CONFIG)
    cfg.merge_with(
        dict(
            model_config=str(spec_file),
            patches=2,
            warm_images=16,
            global_batch=8,
            steps=3,
            warmup=1,
            save_every=1,
            eval_every=1,
            eval_images=12,
            inference_batch_per_rank=4,
        )
    )
    cfg_file = tmp_path / "cfg.yaml"
    OmegaConf.save(cfg, cfg_file)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["train_fd.py", *map(str, args)])
        train_fd.main()

    # Isolate external ImageNet and DINO resources only.
    class Images:
        classes = [str(i) for i in range(1000)]
        targets = list(range(24))

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, i):
            x = torch.arange(16, dtype=torch.float32).view(4, 2, 2) / 17
            return x * (1 + i * 0.04) + i / 24, i

    class Identity:
        def encode(self, x):
            return x

    monkeypatch.setattr(reference.datasets, "ImageFolder", lambda *a, **kw: Images())
    monkeypatch.setattr(reference, "make_encoder", lambda *a: Identity())
    monkeypatch.setattr(reference, "SHAPE", (4, 2, 2))
    ref = tmp_path / "ref"
    cli(
        "reference",
        "--data",
        tmp_path,
        "--norm-stats",
        spec_file,
        "--workers",
        0,
        "--config",
        cfg_file,
        "--reference",
        ref,
    )
    assert int(np.load(ref / "patch.npz")["count"]) == 48
    meta = json.loads((ref / "metadata.json").read_text())
    assert meta["images"] == 24
    common = ["--config", cfg_file, "--reference", ref]
    uninterrupted = tmp_path / "full"
    cli("train", "--pretrained", ckpt, "--output", uninterrupted, *common)
    full = torch.load(uninterrupted / "last.pt", weights_only=True)
    # Interrupt after an atomic checkpoint; restoring must reproduce every subsequent update.
    orig = engine.save_training

    def interrupt(*args):
        orig(*args)
        raise InterruptedError

    resumed = tmp_path / "interrupted"
    monkeypatch.setattr(engine, "save_training", interrupt)
    with pytest.raises(InterruptedError):
        cli("train", "--pretrained", ckpt, "--output", resumed, *common)
    monkeypatch.setattr(engine, "save_training", orig)
    cli("train", "--resume", resumed / "last.pt", "--output", resumed, *common)
    result = torch.load(resumed / "last.pt", weights_only=True)
    for key in ("model", "moments", "optimizer", "scheduler"):
        torch.testing.assert_close(result[key], full[key], atol=0, rtol=0)
    assert not full["moments"]["patch"][0].requires_grad
    assert not torch.equal(base.final_layer.linear.weight, full["model"]["final_layer.linear.weight"])
    export = resumed / "generator.pt"
    cli("eval", "--checkpoint", export, "--reference", ref, "--count", 12, "--batch", 4)
    output = tmp_path / "samples"
    cli("sample", "--checkpoint", export, "--labels", 17, 203, "--output", output)
    shard = torch.load(next(output.glob("*.pt")), weights_only=True)
    assert shard["labels"].tolist() == [17, 203] and shard["latents"].shape == (2, 4, 2, 2)
    assert shard["norm_sha256"] == meta["norm_sha256"]
    _, protocol = train_fd.load_generator(export, device)
    assert protocol["config"]["ig_scale"] == 1.0


def test_warm_start_uses_fresh_one_step_moments():
    model = OneStepDDT(tiny_ddt()).eval()
    spec = {"shape": [4, 2, 2], "classes": 1000}
    moments, _ = generated_collection(model, spec, torch.device("cpu"), 8, 4, 2, 123)
    rng = torch.Generator().manual_seed(123)
    batches = []
    with torch.no_grad():
        for begin in (0, 4):
            x = torch.randn(4, 4, 2, 2, generator=rng)
            batches.append(features(model(x, torch.arange(begin, begin + 4)), 2, rng))
    for key in moments:
        f = torch.cat([b[key] for b in batches]).double()
        torch.testing.assert_close(moments[key], (f.mean(0), f.T @ f / len(f)))
