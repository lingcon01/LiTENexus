import torch
import torch.nn as nn
import torch.nn.functional as F


def get_mask(attn: torch.Tensor, ratio: float = 0.1):
    """
    Keep attention scores strictly above the specified quantile.

    Args:
        attn (Tensor): Attention scores of shape [N, 1].
        ratio (float): Quantile cutoff. For example, 0.1 selects the 10th percentile.

    Returns:
        Tensor: A boolean mask of shape [N, 1] with True for retained scores.
    """
    threshold = torch.quantile(attn, ratio)  # Compute the cutoff over all scores.
    mask = attn > threshold  # Exclude ties at the cutoff.

    return mask


class VecNorm(nn.Module):
    def __init__(self, hidden_channels, norm_type="norm"):
        super(VecNorm, self).__init__()

        self.hidden_channels = hidden_channels
        self.eps = 1e-12

        self.dist_norm = nn.LayerNorm(hidden_channels)

        if norm_type == "norm":
            self.norm = self.vec_norm
        else:
            self.norm = self.none_norm

        self.reset_parameters()

    def reset_parameters(self):
        self.dist_norm.reset_parameters()

    def none_norm(self, vec):
        return vec

    def vec_norm(self, vec: torch.Tensor, eps: float) -> torch.Tensor:

        dist = torch.norm(vec, dim=1, keepdim=True)

        if (dist == 0).all():
            return torch.zeros_like(vec)

        dist = dist.clamp(min=eps)
        radial = vec / dist

        min_val = torch.min(dist, dim=-1, keepdim=True)[0]
        max_val = torch.max(dist, dim=-1, keepdim=True)[0]
        dist_norm = (dist - min_val) / (max_val - min_val).clamp(min=eps)

        norm_vec = dist_norm * radial

        return norm_vec

    def forward(self, vec):

        vec = self.norm(vec, self.eps)

        return vec


class ShiftedSoftplus(torch.nn.Module):
    def __init__(self):
        super(ShiftedSoftplus, self).__init__()
        self.shift = torch.log(torch.tensor(2.0)).item()

    def forward(self, x):
        return F.softplus(x) - self.shift


class AtomicScaleShiftBlock(torch.nn.Module):
    def __init__(self, scale, shift, num_elements):
        super().__init__()
        self.register_buffer(
            "scale", torch.ones((1, 4), dtype=torch.float32) * scale
        )
        self.register_buffer(
            "shift", torch.ones((1, 4), dtype=torch.float32) * shift
        )

    def forward(self, x, node_feats):
        a = torch.sum(self.scale * node_feats, dim=-1)
        b = torch.sum(self.shift * node_feats, dim=-1)

        return a * x + b

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(scale={self.scale:.6f}, shift={self.shift:.6f})"
        )
