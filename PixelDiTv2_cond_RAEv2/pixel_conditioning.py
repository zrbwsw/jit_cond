"""Independent Pixel conditioning dropout and velocity-space CFG for the RAEv2 experiments."""
from argparse import ArgumentTypeError


CFG_BRANCHES = {
    "v_1_1": (True, True),
    "v_0_1": (False, True),
    "v_1_0": (True, False),
    "v_0_0": (False, False),
}


def probability(value):
    p = float(value)
    if not 0 <= p <= 1:
        raise ArgumentTypeError("dropout probability must be within [0, 1]")
    return p


def add_pixel_conditioning_args(parser):
    parser.add_argument('--grounding_drop_p', type=probability, default=0.1,
                        help='Probability of dropping grounding, independently of the label')
    parser.add_argument('--cfg_branches_pixel', nargs=2, choices=CFG_BRANCHES,
                        default=['v_1_1', 'v_0_0'], metavar=('POSITIVE', 'REFERENCE'),
                        help='Two distinct Pixel velocities, ordered positive then reference')


def validate_cfg_branches(branches):
    if len(branches) != 2 or branches[0] == branches[1] or any(b not in CFG_BRANCHES for b in branches):
        raise ValueError('--cfg_branches_pixel requires two distinct branches from ' + ', '.join(CFG_BRANCHES))


class PixelConditioningMixin:
    """The backbone supplies _predict_pixel(x, t, labels, tokens, use_grounding)."""

    def __init__(self, args):
        super().__init__()
        self.num_classes = args.class_num
        self.label_drop_prob = args.label_drop_prob
        self.grounding_drop_p = args.grounding_drop_p
        self.cfg_branches_pixel = tuple(args.cfg_branches_pixel)
        self.cfg_pixel = args.cfg_pixel
        self.cfg_interval_pixel = (args.interval_min_pixel, args.interval_max_pixel)
        self.t_eps = args.t_eps

    def drop_pixel_condition(self, labels):
        """Return Pixel labels and a per-sample grounding-drop mask."""
        import torch

        if not self.training:
            return labels, torch.zeros_like(labels, dtype=torch.bool)
        class_drop = torch.rand(labels.shape, device=labels.device) < self.label_drop_prob
        grounding_drop = torch.rand(labels.shape, device=labels.device) < self.grounding_drop_p
        return torch.where(class_drop, self.num_classes, labels), grounding_drop

    def _velocity_pixel(self, x, t, labels, grounding_tokens):
        import torch

        denominator = (1 - t).clamp_min(self.t_eps)
        null_labels = torch.full_like(labels, self.num_classes)

        def velocity(branch):
            use_label, use_grounding = CFG_BRANCHES[branch]
            prediction = self._predict_pixel(x, t.flatten(), labels if use_label else null_labels,
                                             grounding_tokens, use_grounding)
            return (prediction - x) / denominator

        positive_branch, reference_branch = self.cfg_branches_pixel
        positive = velocity(positive_branch)
        reference = velocity(reference_branch)
        low, high = self.cfg_interval_pixel
        inside = (t < high) & ((low <= 0) | (t > low))
        scale = torch.where(inside, self.cfg_pixel, 1.0)
        return reference + scale * (positive - reference)
