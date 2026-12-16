"""CPU-only checks for selected-layer grounding and the RAEv2/PixelDiT2 interface."""
import pytest
import torch

from pixeldit2_c2i import PixelDiT2


def test_h32_shape_context_and_grounding_layers():
    with torch.device("meta"):
        net = PixelDiT2()
    assert (net.hidden_size, net.num_heads, net.depth) == (1280, 16, 32)
    assert (net.patch_size, net.in_context_start, net.in_context_len) == (16, 8, 32)
    assert net.grounding_layers == frozenset(range(4, 8))
    assert sum(block.grounding_gate is not None for block in net.patch_blocks) == 4
    assert all((block.grounding_gate is not None) == (i in range(4, 8))
               for i, block in enumerate(net.patch_blocks))
    assert net.grounding_proj.weight.shape == (1280, 1024)
    assert not hasattr(net, "t_dino_embedder")


def test_patch_condition_and_repa_features():
    torch.manual_seed(10)
    net = PixelDiT2(hidden_size=16, num_heads=2, depth=9, proj_dropout=0.0,
                    grounding_layers=[7, 8]).eval()
    x = torch.randn(1, 3, 256, 256)
    t = torch.tensor([0.25])
    y = torch.tensor([42])
    tokens = torch.randn(1, 256, 1024)

    block_outputs = []
    handles = [block.register_forward_hook(lambda m, args, out: block_outputs.append(out))
               for block in net.patch_blocks[7:9]]
    try:
        with torch.no_grad():
            rgb, features = net(x, t, y, tokens, repa_align_layer=8)
            assert rgb.shape == x.shape
            assert block_outputs[0].shape == (1, 256, 16)
            assert block_outputs[1].shape == (1, 288, 16)
            torch.testing.assert_close(features, block_outputs[0])
            _, next_features = net(x, t, y, tokens, repa_align_layer=9)
            torch.testing.assert_close(next_features, block_outputs[-1][:, 32:])
    finally:
        for handle in handles:
            handle.remove()
    with pytest.raises(ValueError, match="grounding_tokens"):
        net(x, t, y, tokens[:, :-1])


def test_per_sample_grounding_mask_reaches_only_selected_adaln():
    net = PixelDiT2(hidden_size=16, num_heads=2, depth=2, in_context_start=1,
                    grounding_layers=[1]).eval()
    x = torch.zeros(2, 3, 256, 256)
    t, y = torch.tensor([0.2, 0.8]), torch.tensor([42, 1000])
    tokens = torch.ones(2, 256, 1024)
    selected_inputs, selected_conditions, gate_inputs = [], [], []
    other_conditions, final_conditions = [], []
    hooks = [
        net.patch_blocks[1].register_forward_pre_hook(lambda _, args: selected_inputs.append(args[0])),
        net.patch_blocks[1].register_forward_pre_hook(lambda _, args: selected_conditions.append(args[1])),
        net.patch_blocks[1].grounding_gate.register_forward_pre_hook(lambda _, args: gate_inputs.append(args[0])),
        net.patch_blocks[0].register_forward_pre_hook(lambda _, args: other_conditions.append(args[1])),
        net.final_layer.adaLN_modulation.register_forward_pre_hook(lambda _, args: final_conditions.append(args[0])),
    ]
    try:
        with torch.no_grad():
            net(x, t, y, tokens, skip_grounding_mask=torch.tensor([True, False]))
            net(x, t, y, skip_grounding=True)
            net(x, t, y, tokens)
    finally:
        for hook in hooks:
            hook.remove()

    mixed, null, grounded = selected_conditions
    torch.testing.assert_close(mixed[0], null[0])
    torch.testing.assert_close(mixed[1], grounded[1])
    assert not torch.allclose(grounded[0], null[0])
    for block_input, gate_input in zip(selected_inputs, gate_inputs):
        torch.testing.assert_close(gate_input, block_input[:, 32:].mean(dim=1))
    for condition in other_conditions[1:]:
        torch.testing.assert_close(condition, other_conditions[0])
    for condition in final_conditions:
        torch.testing.assert_close(condition, null[:, 32:])


@torch.no_grad()
def test_all_patch_adalns_receive_grounding_including_final():
    net = PixelDiT2(hidden_size=16, num_heads=2, grounding_layers=range(32), grounding_final=True).eval()
    x = torch.randn(2, 3, 256, 256)
    t, y = torch.tensor([0.25, 0.75]), torch.tensor([42, 1000])
    tokens = torch.randn(2, 256, 1024)
    layers = [*net.patch_blocks, net.final_layer]
    assert len({id(layer.grounding_gate) for layer in layers}) == 33
    inputs = []
    hooks = [layer.register_forward_pre_hook(lambda _, args: inputs.append(args[:2])) for layer in layers]
    try:
        net(x, t, y, tokens, skip_grounding_mask=torch.tensor([True, False]))
        net(x, t, y, skip_grounding=True)
    finally:
        for hook in hooks:
            hook.remove()

    base = (net.t_embedder(t) + net.y_embedder(y).reshape(2, 16)).unsqueeze(1)
    grounding = net.grounding_proj(tokens)
    assert len(inputs) == 2 * len(layers)
    for i, layer in enumerate(layers):
        states, mixed = inputs[i]
        _, null = inputs[len(layers) + i]
        prefix = net.in_context_len if net.in_context_start <= i < net.depth else 0
        scale = layer.grounding_gate(states[:, prefix:].mean(1)).unsqueeze(1)
        expected = torch.nn.functional.silu(base + scale * grounding)
        torch.testing.assert_close(null, torch.nn.functional.silu(base).expand_as(null))
        torch.testing.assert_close(mixed[0], null[0])
        torch.testing.assert_close(mixed[1, :prefix], null[1, :prefix])
        torch.testing.assert_close(mixed[1, prefix:], expected[1])
        assert not torch.allclose(mixed[1, prefix:], null[1, prefix:])


@pytest.mark.parametrize("layers", [[-1], [32], [4, 4]])
def test_invalid_grounding_layers(layers):
    with torch.device("meta"), pytest.raises(ValueError, match="grounding_layers"):
        PixelDiT2(grounding_layers=layers)
