import pytest
import torch

from model_jit import JiT


@pytest.mark.parametrize("layers", [None, [1, 4, 10]])
def test_adaln_inputs_at_each_depth(layers):
    # A nonzero projection makes the image-patch signal distinguishable from t+y.
    kwargs = {} if layers is None else {"grounding_layers": layers}
    model = JiT(input_size=8, patch_size=4, hidden_size=32, depth=12, num_heads=4,
                bottleneck_dim=8, num_classes=3, grounding_dim=8,
                in_context_len=2, in_context_start=4, **kwargs).eval()
    seen = []
    for layer in [*model.blocks, model.final_layer]:
        layer.adaLN_modulation.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        model.grounding_proj.weight.normal_()
        x, t, y = torch.randn(2, 3, 8, 8), torch.rand(2), torch.tensor([0, 2])
        g = torch.randn(2, 4, 8)
        c = model.t_embedder(t) + model.y_embedder(y)
        keep = torch.tensor([True, False])
        patch = c[:, None] + model.grounding_proj(g) * keep[:, None, None]
        model(x, t, y, grounding_tokens=g, grounding_mask=keep)
        assert len(seen) == 13
        for i, condition in enumerate(seen[:-1]):
            if i in ([4, 5, 6, 7] if layers is None else layers):
                expected = torch.cat((c[:, None].expand(-1, 2, -1), patch), 1) if i >= 4 else patch
            else:
                expected = c
            torch.testing.assert_close(condition, expected)
        torch.testing.assert_close(seen[-1], c)

        seen.clear()
        model(x, t, y, grounding_tokens=g, grounding_mask=False)
        assert len(seen) == 13
        for condition in seen:
            torch.testing.assert_close(condition, c)


@pytest.mark.parametrize("layers", [[-1], [12], [4, 4]])
def test_invalid_indices(layers):
    with pytest.raises(ValueError, match="grounding_layers"):
        JiT(depth=12, grounding_layers=layers)
