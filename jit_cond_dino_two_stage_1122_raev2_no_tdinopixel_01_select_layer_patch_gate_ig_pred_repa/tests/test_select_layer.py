from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from checkpoint_io import load_branch
from model_jit import JiT, JiT_models


@pytest.mark.parametrize("layers", [None, [1, 4, 10]])
def test_adaln_inputs_at_each_depth(layers):
    torch.manual_seed(19)
    kwargs = {} if layers is None else {"grounding_layers": layers}
    model = JiT(input_size=8, patch_size=4, hidden_size=32, depth=12, num_heads=4,
                bottleneck_dim=8, num_classes=3, grounding_dim=8,
                in_context_len=2, in_context_start=4, **kwargs).eval()
    seen = []
    inputs = []
    gate_inputs = []
    selected = set([4, 5, 6, 7] if layers is None else layers)
    for i, block in enumerate(model.blocks):
        block.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach()))
        assert (block.grounding_gate is not None) == (i in selected)
        if i in selected:
            block.grounding_gate.register_forward_pre_hook(lambda module, args: gate_inputs.append(args[0].detach()))
    for layer in [*model.blocks, model.final_layer]:
        layer.adaLN_modulation.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        model.grounding_proj.weight.normal_()
        for block in model.blocks:
            # Activate the otherwise zero-initialized attention residual so each layer sees new patches.
            block.adaLN_modulation[-1].bias[64:96].fill_(0.5)
        x, t, y = torch.randn(3, 3, 8, 8), torch.rand(3), torch.tensor([0, 2, 1])
        g = torch.randn(3, 4, 8)
        c = model.t_embedder(t) + model.y_embedder(y)
        keep = torch.tensor([True, True, False])
        semantic = model.grounding_proj(g) * keep[:, None, None]
        model(x, t, y, grounding_tokens=g, grounding_mask=keep)
        assert len(seen) == 13
        assert len(gate_inputs) == len(selected)
        for i, condition in enumerate(seen[:-1]):
            if i in selected:
                prefix_len = 2 if i >= 4 else 0
                pooled = inputs[i][:, prefix_len:].mean(1)
                torch.testing.assert_close(gate_inputs.pop(0), pooled)
                first, _, second, _ = model.blocks[i].grounding_gate
                scale = second(F.silu(first(pooled))).sigmoid()
                assert scale.shape == (3, 1) and not torch.allclose(scale[0], scale[1])
                patch = c[:, None] + scale[:, None] * semantic
                expected = torch.cat((c[:, None].expand(-1, 2, -1), patch), 1) if i >= 4 else patch
            else:
                expected = c
            torch.testing.assert_close(condition, expected)
        torch.testing.assert_close(seen[-1], c)

        seen.clear()
        model(x, t, y, grounding_tokens=g, grounding_mask=False)
        assert not gate_inputs
        assert len(seen) == 13
        for condition in seen:
            torch.testing.assert_close(condition, c)


def test_gate_gradients_on_a_256_patch_grid():
    torch.manual_seed(29)
    model = JiT(input_size=32, patch_size=2, hidden_size=32, depth=2, num_heads=4,
                bottleneck_dim=8, num_classes=3, grounding_dim=8, grounding_layers=[0, 1],
                in_context_len=2, in_context_start=1)
    # The baseline initializes both the RGB readout and grounding path to zero.
    # Activate them to test the end-to-end gradient after they have started learning.
    with torch.no_grad():
        model.grounding_proj.weight.normal_(std=0.1)
        model.final_layer.linear.weight.normal_(std=0.1)
        for block in model.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.1)
    x = torch.randn(2, 3, 32, 32)
    grounding = torch.randn(2, 256, 8, requires_grad=True)
    with torch.compiler.set_stance("force_eager"):
        output = model(x, torch.tensor([0.2, 0.8]), torch.tensor([0, 1]), grounding, torch.tensor([True, False]))
        output.square().mean().backward()
    for block in model.blocks:
        for param in block.grounding_gate.parameters():
            assert param.grad is not None and param.grad.isfinite().all() and param.grad.abs().sum() > 0
    assert grounding.grad[0].abs().sum() > 0
    assert torch.count_nonzero(grounding.grad[1]) == 0


@pytest.mark.parametrize("layers", [[-1], [12], [4, 4]])
def test_invalid_indices(layers):
    with pytest.raises(ValueError, match="grounding_layers"):
        JiT(depth=12, grounding_layers=layers)


@pytest.mark.parametrize(("model_name", "width"), [("JiT-B/16", 768), ("JiT-L/16", 1024)])
def test_gate_dimensions(model_name, width):
    with torch.device("meta"):
        model = JiT_models[model_name](grounding_dim=1024)
    gate_params = [p for name, p in model.named_parameters() if ".grounding_gate." in name]
    assert sum(p.numel() for p in gate_params) == 4 * (width + 1) ** 2
    for i in [4, 5, 6, 7]:
        gate = model.blocks[i].grounding_gate
        assert gate[0].weight.shape == (width, width) and gate[2].weight.shape == (1, width)


@pytest.mark.parametrize("weights", ["model", "ema1"])
def test_initialize_from_ungated_weights(weights):
    model = JiT(input_size=8, patch_size=4, hidden_size=32, depth=1, num_heads=4,
                grounding_layers=[0], grounding_dim=8, in_context_len=0)
    args = SimpleNamespace(model="tiny", img_size=8, class_num=1000,
                           t_dino_pixel_left=0.75, t_dino_pixel_right=1.0)
    gates = {k: v.clone() for k, v in model.state_dict().items() if ".grounding_gate." in k}
    backbone = {"net." + k: torch.zeros_like(v) for k, v in model.state_dict().items() if k not in gates}
    ema = {"net." + k: torch.full_like(p, 0.25) for k, p in model.named_parameters()
           if p.requires_grad and k not in gates}
    checkpoint = {"args": vars(args), "model": backbone, "model_ema1": ema}
    load_branch(SimpleNamespace(net=model), checkpoint, "net", weights, args)
    for k, v in model.state_dict().items():
        key = "net." + k
        expected = gates[k] if k in gates else (ema.get(key, backbone[key]) if weights == "ema1" else backbone[key])
        torch.testing.assert_close(v, expected)


@pytest.mark.parametrize("layer", [1, 2])
def test_repa_returns_post_block_image_features(layer):
    model = JiT(input_size=8, patch_size=4, hidden_size=32, depth=2, num_heads=4,
                grounding_layers=[0, 1], grounding_dim=8, in_context_len=2, in_context_start=1)
    saved = []
    model.blocks[layer - 1].register_forward_hook(lambda _, inputs, out: saved.append(out))
    x, t, labels = torch.randn(2, 3, 8, 8), torch.rand(2), torch.tensor([0, 1])
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        rgb, features = model(x, t, labels, repa_align_layer=layer)
        torch.testing.assert_close(rgb, model(x, t, labels))
        assert features.shape == (2, 4, 32)
        torch.testing.assert_close(features, saved[0][:, -4:, :])
        with pytest.raises(ValueError, match="repa_align_layer"):
            model(x, t, labels, repa_align_layer=3)
