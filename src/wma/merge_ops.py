"""Standard merge operations as plain tensor functions.

These are tools an agent may call, not the method. All take and return
float32 tensors of a single parameter; apply them per tensor.
"""
import torch


def avg(tensors, weights=None):
    """Weighted average of tensors."""
    if weights is None:
        weights = [1.0 / len(tensors)] * len(tensors)
    out = torch.zeros_like(tensors[0])
    for t, w in zip(tensors, weights):
        out += w * t
    return out


def task_arithmetic(base, deltas, scales=1.0):
    """base + sum_i scale_i * delta_i."""
    if not isinstance(scales, (list, tuple)):
        scales = [scales] * len(deltas)
    out = base.clone()
    for d, s in zip(deltas, scales):
        out += s * d
    return out


def trim_topk(delta, density):
    """Keep the top `density` fraction of entries by magnitude, zero the rest."""
    if density >= 1.0:
        return delta.clone()
    n = delta.numel()
    k = int(round((1.0 - density) * n))
    if k <= 0:
        return delta.clone()
    if k >= n:
        return torch.zeros_like(delta)
    thresh = delta.abs().flatten().kthvalue(k).values
    return torch.where(delta.abs() > thresh, delta, torch.zeros_like(delta))


def ties(deltas, density=0.2):
    """TIES merge of deltas: trim, elect sign, disjoint mean. Returns merged delta."""
    trimmed = [trim_topk(d, density) for d in deltas]
    stacked = torch.stack(trimmed)
    sign = torch.sign(stacked.sum(0))
    agree = (torch.sign(stacked) == sign.unsqueeze(0)) & (stacked != 0)
    num = (stacked * agree).sum(0)
    den = agree.sum(0).clamp(min=1)
    return num / den


def dare(delta, p=0.9, seed=0):
    """DARE: randomly drop a fraction p of delta entries, rescale the rest by 1/(1-p)."""
    g = torch.Generator().manual_seed(seed)
    keep = (torch.rand(delta.shape, generator=g) >= p).to(delta.dtype)
    return delta * keep / (1.0 - p)


def slerp(a, b, t, eps=1e-8):
    """Spherical interpolation between two tensors (flattened); falls back to lerp."""
    af, bf = a.flatten(), b.flatten()
    an, bn = af / (af.norm() + eps), bf / (bf.norm() + eps)
    dot = torch.clamp((an * bn).sum(), -1.0, 1.0)
    if dot.abs() > 0.9995:
        return (1 - t) * a + t * b
    omega = torch.acos(dot)
    so = torch.sin(omega)
    out = (torch.sin((1 - t) * omega) / so) * af + (torch.sin(t * omega) / so) * bf
    return out.reshape(a.shape)
