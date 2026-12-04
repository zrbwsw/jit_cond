from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import shutil

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import train_fd
from generator import RAEV2, ROOT, generate_latent, load_ddt, load_decoder, read_config
from image_fd import Judge, collect, update
from stage1.rae import RAE, _load_decoder
from stage2.transport import create_sampler, create_transport
from utils.guidance_utils import get_model_forward_fn
from utils.model_utils import instantiate_from_config


class TinyJudge(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.8, 1.2, 1.1]))

    def forward(self, x):
        return x.mean((2, 3)) * self.weight, None


def judges(device):
    return {k: Judge(TinyJudge().to(device), torch.tensor([.2, .3, .4], dtype=torch.float64, device=device),
                     torch.eye(3, dtype=torch.float64, device=device), 0.9, 17)
            for k in ("siglip2", "inception", "mae")}


def tiny_config(tmp, config="ddt-xl-k7-1nfe.yaml"):
    torch.manual_seed(79)
    arch = read_config(ROOT / "configs" / config)
    arch.misc.latent_size, arch.misc.num_classes = [4, 2, 2], 3
    arch.stage_2.params.update(input_size=2, in_channels=4, hidden_size=[32, 32], depth=[2, 1],
                               num_heads=[4, 4], base_model_depth=1, num_classes=3)
    code = json.loads((RAEV2 / arch.stage_1.params["decoder_config_path"] / "config.json").read_text())
    code.update(decoder_hidden_size=16, decoder_intermediate_size=32,
                decoder_num_attention_heads=4, decoder_num_hidden_layers=1)
    (tmp / "config.json").write_text(json.dumps(code))
    arch.stage_1.params.update(decoder_config_path=str(tmp), decoder_patch_size=2)
    ddt = instantiate_from_config(replace(arch.stage_2, ckpt=None))
    with torch.no_grad():
        ddt.final_layer.linear.weight.normal_(std=.04)
        ddt.base_final_layer.linear.weight.normal_(std=.04)
    torch.save({"ema": ddt.state_dict(), "model": {}}, tmp / "weights.pt")
    dec = _load_decoder(str(tmp), 4, 2, 4)
    torch.save(dec.state_dict(), tmp / "decoder.pt")
    torch.save(dict(mean=torch.ones(4, 2, 2) * 0.1, var=torch.ones(4, 2, 2) * 2), tmp / "stats.pt")
    return arch, dec


@pytest.mark.parametrize("config", ["ddt-xl-k7-1nfe.yaml", "ddt-xl-k7-1nfe-ig1.78.yaml"])
def test_one_step_decode_and_latent_gradient(tmp_path, config):
    arch, base_decoder = tiny_config(tmp_path, config)
    model = load_ddt(arch, tmp_path / "weights.pt", "cpu")
    eps, labels = torch.randn(6, 4, 2, 2), torch.arange(6) % 3
    batches = []
    hook = model.register_forward_pre_hook(lambda _model, args: batches.append(len(args[0])))
    g = generate_latent(model, eps, labels)
    hook.remove()
    assert batches == [len(labels)]
    fn, kwargs = get_model_forward_fn(model, arch.guidance)
    transport = create_transport(arch.transport, time_dist_shift=8.0)
    sampler = create_sampler(transport, arch.guidance).sample_ode(num_steps=1)
    sampler_eps, context = eps, labels
    if arch.guidance.use_ig:
        sampler_eps = torch.cat([eps, eps])
        context = torch.cat([labels, torch.full_like(labels, arch.misc.num_classes)])
    expected = sampler(sampler_eps, fn, context=context, attn_mask=None, **kwargs)[-1][:len(labels)]
    torch.testing.assert_close(g, expected, atol=3e-7, rtol=1e-5)
    decoder = load_decoder(arch, tmp_path / "decoder.pt", tmp_path / "stats.pt", "cpu")
    # Official RAE.decode with the same weights, latent units and tensor layout.
    baseline = RAE.__new__(RAE)
    nn.Module.__init__(baseline)
    baseline.decoder = base_decoder.eval()
    baseline.do_normalization, baseline.eps = True, 1e-5
    baseline.latent_mean, baseline.latent_var = decoder.latent_mean, decoder.latent_var
    rgb = decoder.decode(g)
    assert rgb.shape == (6, 3, 4, 4)
    torch.testing.assert_close(rgb, baseline.decode(g))
    js = judges("cpu")
    collect(model, decoder, js, [4, 2, 2], 3, torch.device("cpu"), 17, 4, 90, warm=True)
    f = js["siglip2"].net(rgb.clamp(0, 1))[0]
    loss = js["siglip2"].distance(*js["siglip2"].queue.build_feats_stats(f))
    grad = torch.autograd.grad(loss, g, retain_graph=True)[0]
    loss.backward()
    assert grad.isfinite().all() and grad.norm() > 0
    assert model.final_layer.linear.weight.grad.norm() > 0
    assert not any(p.grad is not None for p in decoder.parameters())
    assert all(p.grad is None for j in js.values() for p in j.net.parameters())
    if arch.guidance.use_ig:
        base_grad = model.base_final_layer.linear.weight.grad
        assert base_grad.isfinite().all() and base_grad.norm() > 0
    else:
        assert not any(p.requires_grad for p in model.base_final_layer.parameters())


def test_resume_exact_and_fresh_is_independent(tmp_path, monkeypatch):
    arch, _ = tiny_config(tmp_path)
    cfg = OmegaConf.load(ROOT / "configs/image_sim.yaml")
    cfg.merge_with(dict(global_batch=4, steps=2, warmup=1, beta=.9, warm_images=17,
                        inference_batch_per_rank=3, save_every=1, sample_every=0, eval_every=1, eval_images=8))
    for j in cfg.judges.values():
        np.savez(tmp_path / j.stats, mu=np.zeros(3), sigma=np.eye(3))
    args = SimpleNamespace(output=tmp_path / "first", resume=None, config=tmp_path / "config.json",
                           decoder=tmp_path / "decoder.pt", norm_stats=tmp_path / "stats.pt",
                           stats_dir=tmp_path, weights=tmp_path / "weights.pt")
    monkeypatch.setattr(train_fd, "make_judges", lambda cfg, path, device: judges(device))
    save_run = train_fd.save_run

    def save_and_copy(*args):
        save_run(*args)
        if args[-2] == 1:
            shutil.copyfile(args[0] / "last.pt", tmp_path / "first-step.pt")
        if args[-2] == 3:
            shutil.copyfile(args[0] / "last.pt", tmp_path / "extended-step-3.pt")
    monkeypatch.setattr(train_fd, "save_run", save_and_copy)
    train_fd.train(args, cfg, arch, torch.device("cpu"))
    before = torch.load(args.output / "last.pt", weights_only=True)
    args.output, args.resume = tmp_path / "continued", tmp_path / "first-step.pt"
    train_fd.train(args, cfg, arch, torch.device("cpu"))
    after = torch.load(args.output / "last.pt", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "moments", "step"):
        torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    for old, new in zip(before["rng"], after["rng"]):
        assert torch.equal(old["torch"], new["torch"])
        assert old["python"] == new["python"] and old["numpy"] == new["numpy"]
    assert all(q["_ema_count"].item() == 17 for q in after["moments"].values())
    # RAEv2's unmodified public loader must accept the standalone export.
    exported = instantiate_from_config(replace(arch.stage_2, ckpt=str(args.output / "ddt-step-000002.pt")))
    torch.testing.assert_close(exported.state_dict(), after["model"])

    # Extend an exhausted schedule, then interrupt and resume inside the extension.
    cfg.steps = 5
    args.output, args.resume = tmp_path / "extended", tmp_path / "first" / "last.pt"
    train_fd.train(args, cfg, arch, torch.device("cpu"))
    rows = [json.loads(line) for line in (args.output / "metrics.jsonl").read_text().splitlines()]
    extension = next(row for row in rows if row.get("event") == "extend_schedule")
    step3 = next(row for row in rows if row.get("step") == 3 and "lr" in row)
    assert extension["previous_lr"] == 0
    assert step3["lr"] == extension["next_lr"] == cfg.lr * train_fd.lr_scale(2, 5, 1)
    extended = torch.load(args.output / "last.pt", weights_only=True)
    assert next(iter(extended["optimizer"]["state"].values()))["step"].item() == 5
    assert not torch.equal(extended["model"]["final_layer.linear.weight"], after["model"]["final_layer.linear.weight"])
    args.output, args.resume = tmp_path / "extended-resume", tmp_path / "extended-step-3.pt"
    train_fd.train(args, cfg, arch, torch.device("cpu"))
    continued = torch.load(args.output / "last.pt", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "moments", "step"):
        torch.testing.assert_close(extended[key], continued[key], rtol=0, atol=0)


def test_table3_ema_and_unclipped_resume(tmp_path, monkeypatch):
    arch, _ = tiny_config(tmp_path)
    cfg = OmegaConf.load(ROOT / "configs/table3_imf_h200.yaml")
    assert (cfg.global_batch, cfg.steps, cfg.warmup, cfg.lr, cfg.grad_clip) == (1024, 125000, 6250, 1e-6, 0)
    cfg.merge_with(dict(global_batch=4, steps=4, warmup=1, warm_images=17, warm_batch_per_rank=4,
                        save_every=2, export_every=4, sample_every=0, compile_ddt=False))
    for j in cfg.judges.values():
        np.savez(tmp_path / j.stats, mu=np.zeros(3), sigma=np.eye(3))
    args = SimpleNamespace(output=tmp_path / "table3", resume=None, config=tmp_path / "config.json",
                           decoder=tmp_path / "decoder.pt", norm_stats=tmp_path / "stats.pt",
                           stats_dir=tmp_path, weights=tmp_path / "weights.pt")
    monkeypatch.setattr(train_fd, "make_judges", lambda cfg, path, device: judges(device))
    save = train_fd.save_run

    def save_midpoint(*values):
        save(*values)
        if values[-2] == 2:
            shutil.copyfile(values[0] / "last.pt", tmp_path / "mid.pt")

    monkeypatch.setattr(train_fd, "save_run", save_midpoint)
    train_fd.train(args, cfg, arch, torch.device("cpu"))
    rows = [json.loads(line) for line in (args.output / "metrics.jsonl").read_text().splitlines()]
    assert next(row for row in rows if row.get("step") == 1)["lr"] == 0.0
    original = args.output
    args.resume, args.output = tmp_path / "mid.pt", tmp_path / "resumed-table3"
    train_fd.train(args, cfg, arch, torch.device("cpu"))
    for half in cfg.ema_halflife_kimg:
        name = f"ddt-edm{half}-step-000004.pt"
        expected = torch.load(original / name, weights_only=True)
        actual = torch.load(args.output / name, weights_only=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        instantiate_from_config(replace(arch.stage_2, ckpt=str(args.output / name)))


class ToyDDT(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(3, 3, 1)
        self.base = nn.Conv2d(3, 3, 1)
        self.ig_scale = 1.78

    def forward(self, x, t, context, attn_mask):
        return self.layer(x), self.base(x)


class ToyDecoder(nn.Module):
    def decode(self, z):
        return z.sigmoid()


def global_update(rank, size):
    torch.manual_seed(24)
    net = ToyDDT()
    js = judges("cpu")
    for j in js.values():
        j.queue.m2_ema.copy_(torch.eye(3))
    batch = torch.randn(8, 3, 4, 4).chunk(size)[rank]
    opt = torch.optim.SGD(net.parameters(), lr=.01)
    wrapper = DistributedDataParallel(net) if size > 1 else net
    cfg = SimpleNamespace(fd_eps=.01, grad_clip=1.0, ddp_loss_scale="world", checkpoint_activations=True)
    for _ in range(2):
        vals = update(wrapper, ToyDecoder(), js, batch, torch.zeros(len(batch), dtype=torch.long), opt, cfg)
    return vals["fd_mae"], net.layer.weight.grad.detach(), net.layer.weight.detach(), net.base.weight.detach()


def worker(rank, rendezvous, expected):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=Path(rendezvous).as_uri())
    try:
        torch.testing.assert_close(global_update(rank, 2), expected, rtol=2e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


def test_ddp_matches_single_global_batch(tmp_path):
    expected = global_update(0, 1)
    mp.spawn(worker, args=(str(tmp_path / "store"), expected), nprocs=2)
