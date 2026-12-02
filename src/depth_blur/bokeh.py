"""Depth-layered bokeh renderer using 5-component circular separable convolution.

Renders physically plausible lens blur in linear light with back-to-front depth
layering, occluder-aware normalized convolution, and discontinuity rim protection
to avoid halos around hair and foreground silhouettes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .kernel import circular_convolve


@dataclass
class RenderStats:
    """Summary of the bokeh rendering pass."""

    num_bg_layers: int
    num_fg_layers: int
    max_bg_radius_px: float
    max_fg_radius_px: float
    device: str


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB values in [0, 1] to linear light."""
    return torch.where(
        srgb <= 0.04045,
        srgb / 12.92,
        torch.pow(torch.clamp((srgb + 0.055) / 1.055, min=0.0), 2.4),
    )


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Convert linear light values in [0, 1] to sRGB."""
    x = torch.clamp(linear, 0.0, 1.0)
    return torch.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * torch.pow(torch.clamp(x, min=1e-12), 1.0 / 2.4) - 0.055,
    )


def _allocate_radii(max_r: float, max_layers: int) -> list[float]:
    """Allocate monotonically increasing positive blur radii from small to ``max_r``.

    Uses finer linear spacing near the focal plane (where blur transitions are
    most visible) and geometric spacing for larger bokeh discs.
    """
    if max_r <= 0.35 or max_layers <= 0:
        return []
    if max_layers == 1:
        return [float(max_r)]

    # Smooth quadratic-plus-linear ramp from ~1.0 px (or max_r/n) up to max_r
    n = max(1, max_layers)
    t = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)[1:]  # exclude 0 (in-focus layer)
    # Blend linear and power curve so small radii get finer resolution
    radii = max_r * (0.22 * t + 0.78 * (t**1.85))
    # Ensure strict monotonic separation >= 0.4 px
    cleaned: list[float] = []
    for r in radii:
        rf = float(r)
        if not cleaned or rf - cleaned[-1] >= 0.4:
            cleaned.append(rf)
    if cleaned[-1] < max_r * 0.98:
        cleaned[-1] = float(max_r)
    return cleaned


def _build_layer_centers(
    coc: np.ndarray,
    num_layers: int = 16,
) -> tuple[list[float], list[float], list[float]]:
    """Build signed CoC layer centers ordered strictly back-to-front.

    Returns:
        ``(centers, bg_radii, fg_radii)`` where ``centers`` is strictly decreasing
        (positive background -> 0.0 in-focus -> negative foreground).
    """
    max_bg = float(max(0.0, np.percentile(coc, 99.8)))
    max_fg = float(max(0.0, -np.percentile(coc, 0.2)))

    # Clamp extreme outliers smoothly while ensuring max actual values are represented
    actual_max_bg = float(max(0.0, coc.max()))
    actual_max_fg = float(max(0.0, -coc.min()))
    max_bg = max(max_bg, min(actual_max_bg, max_bg * 1.15 + 1.0)) if actual_max_bg > 0.35 else 0.0
    max_fg = max(max_fg, min(actual_max_fg, max_fg * 1.15 + 1.0)) if actual_max_fg > 0.35 else 0.0

    # Split layer budget proportionally between background and foreground
    budget = max(3, num_layers - 1)  # reserve 1 slot for the 0.0 in-focus layer
    if max_bg > 0.35 and max_fg > 0.35:
        fg_share = max(2, min(budget - 2, int(round(budget * (max_fg / (max_bg + max_fg))))))
        bg_share = budget - fg_share
    elif max_bg > 0.35:
        bg_share, fg_share = budget, 0
    elif max_fg > 0.35:
        bg_share, fg_share = 0, budget
    else:
        bg_share, fg_share = 0, 0

    bg_radii = _allocate_radii(max_bg, bg_share)
    fg_radii = _allocate_radii(max_fg, fg_share)

    # Back-to-front order: largest positive (farthest) -> 0.0 (focus) -> most negative (closest)
    centers = [float(r) for r in reversed(bg_radii)] + [0.0] + [-float(r) for r in fg_radii]
    return centers, bg_radii, fg_radii


def _compute_tent_weights(coc: torch.Tensor, centers: list[float]) -> torch.Tensor:
    """Compute linear tent (partition-of-unity) weights across decreasing layer centers.

    Args:
        coc: Signed CoC map ``(H, W)`` on target device.
        centers: Strictly decreasing list of ``L`` signed CoC centers.

    Returns:
        Weight tensor of shape ``(L, H, W)`` summing to 1.0 at every pixel.
    """
    L = len(centers)
    H, W = coc.shape
    weights = torch.zeros((L, H, W), device=coc.device, dtype=coc.dtype)

    if L == 1:
        weights[0].fill_(1.0)
        return weights

    for i, c in enumerate(centers):
        w = torch.zeros((H, W), device=coc.device, dtype=coc.dtype)
        # Left neighbor (farther, larger signed CoC): centers[i - 1] > c
        if i == 0:
            w = torch.where(coc >= c, torch.ones_like(w), w)
        else:
            c_far = centers[i - 1]
            span = max(c_far - c, 1e-5)
            in_far = (coc >= c) & (coc <= c_far)
            w = torch.where(in_far, (c_far - coc) / span, w)

        # Right neighbor (closer, smaller signed CoC): centers[i + 1] < c
        if i == L - 1:
            w = torch.where(coc <= c, torch.ones_like(w), w)
        else:
            c_near = centers[i + 1]
            span = max(c - c_near, 1e-5)
            in_near = (coc < c) & (coc >= c_near)
            w = torch.where(in_near, (coc - c_near) / span, w)

        weights[i] = w

    # Renormalize defensively for floating-point exactness
    w_sum = weights.sum(dim=0, keepdim=True).clamp(min=1e-6)
    return weights / w_sum


def _occlusion_rim_mask(coc: torch.Tensor, jump_threshold: float = 3.0) -> torch.Tensor:
    """Detect 1-px background rim pixels adjacent to a sharper/closer occluder.

    At high-contrast occlusion edges (e.g. hair over bright sky), the 1-px pixel
    immediately outside the silhouette often mixes foreground and background RGB.
    Down-weighting these rim pixels during background color gathering prevents
    foreground colors from bleeding into the background bokeh.
    """
    x = coc.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    # Minimum CoC (closest neighbor) in 3x3 neighborhood
    min_nb = -F.max_pool2d(-F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    jump = (x - min_nb).squeeze(0).squeeze(0)
    # Soft ramp from 0 at jump <= threshold to 1 at jump >= 2 * threshold
    return torch.clamp((jump - jump_threshold) / max(jump_threshold, 1e-3), 0.0, 1.0)


def _expand_highlights(img_lin: torch.Tensor, boost: float) -> torch.Tensor:
    """Optionally boost near-clipping SDR highlights so bokeh balls pop naturally."""
    if boost <= 0.0:
        return img_lin
    luma = 0.2126 * img_lin[0] + 0.7152 * img_lin[1] + 0.0722 * img_lin[2]
    excess = torch.clamp((luma - 0.80) / 0.20, 0.0, 1.0)
    gain = 1.0 + boost * 3.0 * (excess**2)
    return img_lin * gain.unsqueeze(0)


def _compress_highlights(img_lin: torch.Tensor, boost: float) -> torch.Tensor:
    """Soft-compress boosted HDR highlights back into [0, 1] linear display range."""
    if boost <= 0.0:
        return torch.clamp(img_lin, 0.0, 1.0)
    # Smooth shoulder above 0.85 preserving lower tones 1:1
    knee = 0.85
    headroom = 1.0 - knee
    above = torch.clamp(img_lin - knee, min=0.0)
    compressed = knee + headroom * (above / (above + headroom))
    return torch.where(img_lin > knee, compressed, torch.clamp(img_lin, 0.0, 1.0))


@torch.inference_mode()
def render_bokeh(
    image_rgb: np.ndarray,
    signed_coc: np.ndarray,
    device: torch.device,
    num_layers: int = 16,
    highlight_boost: float = 0.0,
) -> tuple[np.ndarray, RenderStats]:
    """Render depth-dependent circular bokeh via back-to-front layered convolution.

    Args:
        image_rgb: Input uint8 RGB image of shape ``(H, W, 3)``.
        signed_coc: Signed Circle of Confusion map ``(H, W)`` in pixels
            (positive = background, 0 = in focus, negative = foreground).
        device: PyTorch device (``mps``, ``cuda``, or ``cpu``).
        num_layers: Target number of depth layers across the CoC range.
        highlight_boost: Optional SDR highlight bloom boost (0.0 = strict linear,
            0.3-1.0 = stronger bright bokeh highlights).

    Returns:
        ``(output_rgb_uint8, RenderStats)``.
    """
    centers, bg_radii, fg_radii = _build_layer_centers(signed_coc, num_layers=num_layers)

    img_t = torch.from_numpy(image_rgb).to(device=device, dtype=torch.float32) / 255.0
    img_lin = srgb_to_linear(img_t.permute(2, 0, 1))  # (3, H, W)
    img_work = _expand_highlights(img_lin, highlight_boost)

    coc_t = torch.from_numpy(signed_coc).to(device=device, dtype=torch.float32)
    weights = _compute_tent_weights(coc_t, centers)  # (L, H, W)

    # Down-weight 1-px discontinuity rim pixels when gathering background colors
    rim_mask = _occlusion_rim_mask(coc_t, jump_threshold=3.0)  # (H, W) in [0, 1]
    clean_bg_factor = 1.0 - 0.85 * rim_mask

    L = len(centers)
    H, W = coc_t.shape

    # Cumulative visibility V_l = sum_{j <= l} w_j (pixels at or behind layer l).
    # Maintained incrementally as we composite strictly back-to-front.
    cum_vis = torch.zeros((H, W), device=device, dtype=torch.float32)
    accum = img_work.clone()
    has_bg = False

    used_bg = 0
    used_fg = 0
    eps = 1e-4

    for i, center_r in enumerate(centers):
        w_l = weights[i]  # (H, W)
        cum_vis = torch.clamp(cum_vis + w_l, 0.0, 1.0)

        # Skip layers with negligible pixel support (except the in-focus layer)
        mass = float(w_l.sum().item())
        radius = abs(center_r)
        if mass < 1.0 and radius > 0.15:
            continue

        if center_r > 0.15:
            used_bg += 1
        elif center_r < -0.15:
            used_fg += 1

        if radius <= 0.15:
            # In-focus layer: zero blur, exact sharp pixels composited cleanly over background.
            alpha = torch.clamp(w_l / torch.clamp(cum_vis, min=eps), 0.0, 1.0)
            accum = accum * (1.0 - alpha.unsqueeze(0)) + img_work * alpha.unsqueeze(0)
            has_bg = True
            continue

        # For background layers, exclude 1-px mixed foreground-rim pixels from color gathering
        # while still falling back gracefully if an entire tiny region is rim pixels.
        if center_r > 0.0:
            w_color = w_l * clean_bg_factor
        else:
            w_color = w_l

        # Pack [premultiplied R, G, B, color_weight, layer_weight, cum_vis] into one 6-channel pass
        premult_rgb = img_work * w_color.unsqueeze(0)  # (3, H, W)
        packed = torch.cat(
            [
                premult_rgb,
                w_color.unsqueeze(0),
                w_l.unsqueeze(0),
                cum_vis.unsqueeze(0),
            ],
            dim=0,
        )  # (6, H, W)

        blurred = circular_convolve(packed, radius=radius, pad_mode="replicate")

        # Clamp tiny negative stopband ripples (~0.003) from the 5-component equiripple kernel
        b_rgb = torch.clamp(blurred[0:3], min=0.0)
        b_w_color = torch.clamp(blurred[3], min=0.0)
        b_w_layer = torch.clamp(blurred[4], min=0.0)
        b_vis = torch.clamp(blurred[5], min=0.0)

        # Normalized layer color (free of occluder color bleed and edge darkening)
        valid_color = b_w_color > 1e-3
        layer_rgb = b_rgb / torch.clamp(b_w_color.unsqueeze(0), min=1e-3)

        if not has_bg:
            # Farthest populated background layer initializes the canvas wherever reached
            cov = torch.clamp(b_w_color / 0.05, 0.0, 1.0)
            accum = accum * (1.0 - cov.unsqueeze(0)) + layer_rgb * cov.unsqueeze(0)
            has_bg = True
        else:
            # Occluder-corrected coverage alpha:
            #   - Next to closer occluders: b_w_layer / b_vis -> 1.0 (no background leak or dark halo)
            #   - Over farther background: b_vis == 1.0 -> alpha == b_w_layer (soft circular bokeh edge)
            #   - Foreground over sharp subject: b_vis == 1.0 -> alpha == b_w_layer (translucent fg bokeh)
            raw_alpha = torch.clamp(b_w_layer / torch.clamp(b_vis, min=0.02), 0.0, 1.0)
            # Suppress noisy ratios where visibility or color weight is vanishingly small
            conf = torch.clamp(b_vis / 0.04, 0.0, 1.0) * torch.clamp(b_w_color / 0.01, 0.0, 1.0)
            alpha = torch.where(valid_color, raw_alpha * conf, torch.zeros_like(raw_alpha))

            accum = accum * (1.0 - alpha.unsqueeze(0)) + layer_rgb * alpha.unsqueeze(0)

    out_lin = _compress_highlights(accum, highlight_boost)
    out_srgb = linear_to_srgb(out_lin)
    out_u8 = (
        torch.clamp(torch.round(out_srgb * 255.0), 0.0, 255.0)
        .permute(1, 2, 0)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )

    stats = RenderStats(
        num_bg_layers=used_bg,
        num_fg_layers=used_fg,
        max_bg_radius_px=max(bg_radii) if bg_radii else 0.0,
        max_fg_radius_px=max(fg_radii) if fg_radii else 0.0,
        device=str(device),
    )
    return out_u8, stats
