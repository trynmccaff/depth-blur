"""Five-component circular separable convolution bokeh kernel.

Implements Olli Niemitalo's 5-component equiripple complex-Gaussian approximation
to an isotropic circular bokeh disc (transition bandwidth 0.2, stopband ripple
~1/250), evaluated via pixel-footprint integration for alias-free subpixel and
small-radius rendering and executed as separable 1D horizontal/vertical passes
in PyTorch (MPS or CPU).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

# Olli Niemitalo's 5-component equiripple complex Gaussian disc kernel
# (phaseGaussParallelOpti.cpp / kernel-optimizer PRESETS[5], transition = 0.2).
# Each tuple is (b, c, A, B), where the 2D radial profile is:
#   K(r) = sum_u exp(-b_u * (r/R)^2) * (A_u * cos(c_u * (r/R)^2) + B_u * sin(c_u * (r/R)^2))
# and the separable 1D complex kernel is:
#   h_u(t) = exp((-b_u + i * c_u) * (t/R)^2)
COMPONENTS_5: tuple[tuple[float, float, float, float], ...] = (
    (4.892608, 1.685979, -22.356787, 85.912460),
    (4.711870, 4.998496, 35.918936, -28.875618),
    (4.052795, 8.244168, -13.212253, -1.578428),
    (2.929212, 11.900859, 0.507991, 1.816328),
    (1.512961, 16.116382, 0.138051, -0.010000),
)

# Support multiplier relative to bokeh radius R. The disc transitions from 1 at
# r/R = 1.0 to 0 at r/R = 1.2; 1.45 captures the decaying complex tails cleanly
# so the 5 components cancel to ~1/250 outside the disc.
KERNEL_SUPPORT = 1.45

# Sub-samples per pixel interval [t - 0.5, t + 0.5] for pixel-footprint integration.
SUBSAMPLES_PER_TAP = 16


@lru_cache(maxsize=256)
def build_1d_kernels(radius_key: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Build 1D real/imag separable kernels and exact 2D DC normalization factor.

    Args:
        radius_key: Radius quantized to 1/16 px (``round(radius * 16)``).

    Returns:
        Tuple ``(p, q, norm)`` where ``p`` and ``q`` have shape ``(5, K)``
        (float32) and ``norm`` is the exact 2D discrete kernel sum so that
        dividing the combined output by ``norm`` yields DC gain == 1.0.
    """
    radius = radius_key / 16.0
    # The transition band runs from r/r_eff = 1.0 to 1.2 (50% contour at 1.1),
    # so scaling by 1/1.1 aligns `radius` with the visual 50% bokeh disc radius.
    r_eff = radius / 1.1
    half = max(1, int(math.ceil(r_eff * KERNEL_SUPPORT + 0.5)))
    taps = np.arange(-half, half + 1, dtype=np.float64)

    # Midpoint quadrature over each pixel footprint [t - 0.5, t + 0.5]
    offsets = (np.arange(SUBSAMPLES_PER_TAP, dtype=np.float64) + 0.5) / SUBSAMPLES_PER_TAP - 0.5
    x = (taps[:, None] + offsets[None, :]) / r_eff  # (K, SUBSAMPLES)
    x2 = x * x

    p_list = []
    q_list = []
    norm = 0.0

    for b, c, A, B in COMPONENTS_5:
        env = np.exp(-b * x2)
        phase = c * x2
        p_u = (env * np.cos(phase)).mean(axis=1)
        q_u = (env * np.sin(phase)).mean(axis=1)

        s_re = float(p_u.sum())
        s_im = float(q_u.sum())
        # 2D sum of h_u(x) * h_u(y) is (s_re + i * s_im)^2
        sum_2d_re = s_re * s_re - s_im * s_im
        sum_2d_im = 2.0 * s_re * s_im
        norm += A * sum_2d_re + B * sum_2d_im

        p_list.append(p_u)
        q_list.append(q_u)

    p = np.stack(p_list, axis=0).astype(np.float32)
    q = np.stack(q_list, axis=0).astype(np.float32)
    return p, q, float(norm)


def circular_convolve(
    tensor: torch.Tensor,
    radius: float,
    pad_mode: str = "replicate",
) -> torch.Tensor:
    """Convolve a ``(C, H, W)`` float32 tensor with a 5-component circular disc kernel.

    Runs via 1D separable horizontal and vertical convolutions using real float32
    operations for full Apple Silicon MPS and CPU compatibility.

    Args:
        tensor: Input tensor of shape ``(C, H, W)``, float32.
        radius: Disc bokeh radius in pixels. Radii <= 0.15 return ``tensor`` unchanged.
        pad_mode: Padding mode for ``torch.nn.functional.pad`` (``'replicate'`` or ``'constant'``).

    Returns:
        Convolved tensor of shape ``(C, H, W)``.
    """
    if radius <= 0.15:
        return tensor

    radius_key = max(3, int(round(radius * 16.0)))
    p_np, q_np, norm = build_1d_kernels(radius_key)

    device = tensor.device
    dtype = tensor.dtype
    C, H, W = tensor.shape
    K = p_np.shape[1]
    half = K // 2

    # If the kernel is larger than the image dimension, fall back to constant/replicate safely.
    # PyTorch replicate pad works for arbitrary pad sizes on 4D tensors.
    x = tensor.unsqueeze(1)  # (C, 1, H, W)
    if pad_mode == "replicate":
        x_pad_h = F.pad(x, (half, half, 0, 0), mode="replicate")
    else:
        x_pad_h = F.pad(x, (half, half, 0, 0), mode="constant", value=0.0)

    p_all = torch.from_numpy(p_np).to(device=device, dtype=dtype)  # (5, K)
    q_all = torch.from_numpy(q_np).to(device=device, dtype=dtype)  # (5, K)

    acc = torch.zeros_like(tensor)

    # Loop over the 5 complex components to keep peak MPS memory low on 8 GB Macs.
    for u, (_, _, A, B) in enumerate(COMPONENTS_5):
        p_h = p_all[u].view(1, 1, 1, K)
        q_h = q_all[u].view(1, 1, 1, K)
        p_v = p_all[u].view(1, 1, K, 1)
        q_v = q_all[u].view(1, 1, K, 1)

        # Horizontal pass: (C, 1, H, W)
        h_re = F.conv2d(x_pad_h, p_h)
        h_im = F.conv2d(x_pad_h, q_h)

        # Vertical pad & pass
        if pad_mode == "replicate":
            h_re_pad = F.pad(h_re, (0, 0, half, half), mode="replicate")
            h_im_pad = F.pad(h_im, (0, 0, half, half), mode="replicate")
        else:
            h_re_pad = F.pad(h_re, (0, 0, half, half), mode="constant", value=0.0)
            h_im_pad = F.pad(h_im, (0, 0, half, half), mode="constant", value=0.0)

        v_re = F.conv2d(h_re_pad, p_v) - F.conv2d(h_im_pad, q_v)
        v_im = F.conv2d(h_re_pad, q_v) + F.conv2d(h_im_pad, p_v)

        acc.add_(v_re.squeeze(1), alpha=A)
        acc.add_(v_im.squeeze(1), alpha=B)

    acc.div_(norm)
    return acc
