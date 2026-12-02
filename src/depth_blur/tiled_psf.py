"""Spatially-varying, polychromatic, depth-layered PSF renderer.

Applies field-height- and azimuth-dependent RGB point-spread functions along a
Depth Pro 2 metric depth map using smooth overlap-add tiling, exact FFT linear
convolution, back-to-front occluder-aware normalized compositing, and 1-px
discontinuity rim protection to prevent halos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .bokeh import (
    _build_layer_centers,
    _compress_highlights,
    _compute_tent_weights,
    _expand_highlights,
    _occlusion_rim_mask,
    linear_to_srgb,
    srgb_to_linear,
)

# Signature: psf_provider(layer_idx, center_coc, field_h, theta_rad) -> (3, K, K) float32 numpy/tensor
# Each channel (R, G, B) should be non-negative and sum to 1.0 (or None for identity/delta).
PSFProvider = Callable[[int, float, float, float], np.ndarray | None]


@dataclass
class SpatiallyVaryingStats:
    """Summary metrics from spatially-varying PSF rendering."""

    num_bg_layers: int
    num_fg_layers: int
    max_bg_radius_px: float
    max_fg_radius_px: float
    num_tiles: int


def _next_fast_fft_size(n: int) -> int:
    """Return smallest 2^a * 3^b * 5^c >= n for fast PocketFFT execution."""
    best = 1 << (n - 1).bit_length()
    p2 = 1
    while p2 < best:
        p3 = p2
        while p3 < best:
            p5 = p3
            while p5 < best:
                if p5 >= n and p5 < best:
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _fft_convolve_8ch(
    tile_8ch: torch.Tensor,
    psf_rgb: np.ndarray,
) -> torch.Tensor:
    """Exact linear 2D convolution of 8 channels with a polychromatic (3, K, K) PSF.

    Channel layout of ``tile_8ch``:
      0..2: premultiplied R, G, B  -> convolved with psf_rgb[0], [1], [2]
      3..5: color_weight for R,G,B -> convolved with psf_rgb[0], [1], [2]
      6:    layer_weight           -> convolved with luma PSF
      7:    cum_vis                -> convolved with luma PSF
    """
    _, H, W = tile_8ch.shape
    K = psf_rgb.shape[-1]
    half = K // 2
    if K <= 1:
        return tile_8ch

    # Replicate-pad tile by `half` so borders never darken and circular FFT matches linear conv
    padded = F.pad(tile_8ch.unsqueeze(0), (half, half, half, half), mode="replicate").squeeze(0)
    Hp, Wp = padded.shape[-2:]
    Fh = _next_fast_fft_size(Hp + half)
    Fw = _next_fast_fft_size(Wp + half)

    k_rgb = torch.from_numpy(np.ascontiguousarray(psf_rgb, dtype=np.float32))
    k_luma = (0.2126 * k_rgb[0] + 0.7152 * k_rgb[1] + 0.0722 * k_rgb[2]).unsqueeze(0)
    k_luma = k_luma / torch.clamp(k_luma.sum(), min=1e-8)

    # 8 channel kernels: R, G, B, R, G, B, luma, luma
    k8 = torch.cat([k_rgb, k_rgb, k_luma, k_luma], dim=0)  # (8, K, K)

    # Place kernel into (8, Fh, Fw) with center (half, half) rolled to (0, 0) for zero-phase conv
    k_buf = torch.zeros((8, Fh, Fw), dtype=torch.float32)
    k_buf[:, :K, :K] = k8
    k_buf = torch.roll(k_buf, shifts=(-half, -half), dims=(-2, -1))

    X = torch.fft.rfft2(padded, s=(Fh, Fw))
    Kf = torch.fft.rfft2(k_buf, s=(Fh, Fw))
    Y = torch.fft.irfft2(X * Kf, s=(Fh, Fw))

    # Extract exact unpadded tile region [half : half + H, half : half + W]
    return Y[:, half : half + H, half : half + W]


def _make_1d_tiles(length: int, stride: int, overlap: int) -> list[tuple[int, int, np.ndarray]]:
    """Create 1D overlapping intervals ``(start, end, window)`` with exact partition of unity."""
    if length <= stride + overlap:
        return [(0, length, np.ones(length, dtype=np.float32))]

    starts = list(range(0, length - overlap, stride))
    if starts[-1] + stride + overlap < length:
        starts.append(max(0, length - stride - overlap))
    # Merge if the last tile would be nearly identical to previous
    if len(starts) >= 2 and starts[-1] <= starts[-2]:
        starts.pop()

    intervals: list[tuple[int, int]] = []
    for idx, s in enumerate(starts):
        e = min(length, s + stride + overlap)
        if idx == len(starts) - 1:
            e = length
        intervals.append((s, e))

    # Build smooth raised-cosine blend weights normalized so sum(w) == 1 everywhere
    raw_windows: list[np.ndarray] = []
    total = np.zeros(length, dtype=np.float64)
    for idx, (s, e) in enumerate(intervals):
        w = np.ones(e - s, dtype=np.float64)
        if idx > 0:
            prev_e = intervals[idx - 1][1]
            ov_left = max(1, min(prev_e - s, e - s))
            t = np.linspace(0.0, 1.0, ov_left, endpoint=False)
            w[:ov_left] *= 0.5 - 0.5 * np.cos(math.pi * t)
        if idx < len(intervals) - 1:
            next_s = intervals[idx + 1][0]
            ov_right = max(1, min(e - next_s, e - s))
            t = np.linspace(0.0, 1.0, ov_right, endpoint=False)
            w[-ov_right:] *= 0.5 + 0.5 * np.cos(math.pi * t)
        raw_windows.append(w)
        total[s:e] += w

    out = []
    for (s, e), w in zip(intervals, raw_windows):
        wn = (w / np.maximum(total[s:e], 1e-8)).astype(np.float32)
        out.append((s, e, wn))
    return out


def apply_optical_vignetting(
    img_lin: torch.Tensor,
    vignetting_fn: Callable[[np.ndarray], np.ndarray] | None,
) -> torch.Tensor:
    """Multiply linear RGB image by a radial optical vignetting transmission curve."""
    if vignetting_fn is None:
        return img_lin
    _, H, W = img_lin.shape
    cy, cx = (H - 1) * 0.5, (W - 1) * 0.5
    max_r = math.hypot(cx, cy)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    h_map = np.hypot(xx - cx, yy - cy) / max(max_r, 1.0)
    gain = np.clip(vignetting_fn(h_map), 0.15, 1.0).astype(np.float32)
    return img_lin * torch.from_numpy(gain).unsqueeze(0)


@torch.inference_mode()
def render_spatially_varying_bokeh(
    image_rgb: np.ndarray,
    signed_coc: np.ndarray,
    psf_provider: PSFProvider,
    num_layers: int = 14,
    highlight_boost: float = 0.0,
    vignetting_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    tile_stride: int = 256,
    tile_overlap: int = 64,
    layer_centers_override: list[float] | None = None,
) -> tuple[np.ndarray, SpatiallyVaryingStats]:
    """Render depth-layered spatially-varying polychromatic bokeh via overlap-add FFT tiles.

    Args:
        image_rgb: Input uint8 RGB image ``(H, W, 3)``.
        signed_coc: Signed CoC map ``(H, W)`` in pixels (positive=bg, 0=focus, negative=fg).
        psf_provider: Callback returning a ``(3, K, K)`` normalized RGB PSF for
            ``(layer_idx, center_coc, field_h, theta_rad)``, or ``None`` for delta/sharp.
        num_layers: Target depth layers when ``layer_centers_override`` is None.
        highlight_boost: Optional SDR highlight bloom boost before convolution.
        vignetting_fn: Optional callable mapping radial field height ``h in [0, 1]`` to
            linear illumination transmission in ``(0, 1]``.
        tile_stride: Tile stride in pixels.
        tile_overlap: Smooth raised-cosine overlap width in pixels.
        layer_centers_override: Optional explicit decreasing list of signed CoC centers.

    Returns:
        ``(output_rgb_uint8, SpatiallyVaryingStats)``.
    """
    H, W = image_rgb.shape[:2]
    if layer_centers_override is not None:
        centers = list(layer_centers_override)
        bg_radii = [c for c in centers if c > 0.15]
        fg_radii = [-c for c in centers if c < -0.15]
    else:
        centers, bg_radii, fg_radii = _build_layer_centers(signed_coc, num_layers=num_layers)

    img_t = torch.from_numpy(image_rgb).to(dtype=torch.float32) / 255.0
    img_lin = srgb_to_linear(img_t.permute(2, 0, 1))  # (3, H, W) on CPU (fastest PocketFFT)
    img_work = _expand_highlights(img_lin, highlight_boost)

    coc_t = torch.from_numpy(signed_coc).to(dtype=torch.float32)
    weights = _compute_tent_weights(coc_t, centers)  # (L, H, W)
    rim_mask = _occlusion_rim_mask(coc_t, jump_threshold=2.5)
    clean_bg_factor = 1.0 - 0.85 * rim_mask

    max_r_est = max([0.0] + [abs(c) for c in centers])
    pad_halo = max(12, int(math.ceil(max_r_est * 1.45)) + 6)

    y_tiles = _make_1d_tiles(H, tile_stride, tile_overlap)
    x_tiles = _make_1d_tiles(W, tile_stride, tile_overlap)

    cy_img, cx_img = (H - 1) * 0.5, (W - 1) * 0.5
    diag_half = math.hypot(cx_img, cy_img)

    out_accum = torch.zeros((3, H, W), dtype=torch.float32)
    eps = 1e-4

    used_bg_set: set[int] = set()
    used_fg_set: set[int] = set()
    num_tiles = 0

    for ys, ye, wy in y_tiles:
        for xs, xe, wx in x_tiles:
            num_tiles += 1
            # Tile center in normalized radial field coordinates (h in [0, 1], theta in [-pi, pi])
            ty = 0.5 * (ys + ye - 1)
            tx = 0.5 * (xs + xe - 1)
            field_h = min(1.0, math.hypot(tx - cx_img, ty - cy_img) / max(diag_half, 1.0))
            theta_rad = math.atan2(ty - cy_img, tx - cx_img)

            # Padded crop from full image so FFT boundary never sees tile edges
            py0, py1 = max(0, ys - pad_halo), min(H, ye + pad_halo)
            px0, px1 = max(0, xs - pad_halo), min(W, xe + pad_halo)
            t_img = img_work[:, py0:py1, px0:px1]
            t_clean = clean_bg_factor[py0:py1, px0:px1]
            th, tw = py1 - py0, px1 - px0

            cum_vis = torch.zeros((th, tw), dtype=torch.float32)
            tile_acc = t_img.clone()
            has_bg = False

            for i, center_r in enumerate(centers):
                w_l = weights[i, py0:py1, px0:px1]
                cum_vis = torch.clamp(cum_vis + w_l, 0.0, 1.0)

                mass = float(w_l.sum().item())
                if mass < 0.5 and abs(center_r) > 0.15:
                    continue

                if center_r > 0.15:
                    used_bg_set.add(i)
                elif center_r < -0.15:
                    used_fg_set.add(i)

                psf_rgb = psf_provider(i, center_r, field_h, theta_rad)

                if psf_rgb is None or psf_rgb.shape[-1] <= 1:
                    alpha = torch.clamp(w_l / torch.clamp(cum_vis, min=eps), 0.0, 1.0)
                    tile_acc = tile_acc * (1.0 - alpha.unsqueeze(0)) + t_img * alpha.unsqueeze(0)
                    has_bg = True
                    continue

                w_color = w_l * t_clean if center_r > 0.0 else w_l
                premult_rgb = t_img * w_color.unsqueeze(0)
                w_c3 = w_color.unsqueeze(0).expand(3, th, tw)
                packed = torch.cat(
                    [premult_rgb, w_c3, w_l.unsqueeze(0), cum_vis.unsqueeze(0)],
                    dim=0,
                )  # (8, th, tw)

                blurred = _fft_convolve_8ch(packed, psf_rgb)
                b_rgb = torch.clamp(blurred[0:3], min=0.0)
                b_wc3 = torch.clamp(blurred[3:6], min=0.0)
                b_wl = torch.clamp(blurred[6], min=0.0)
                b_vis = torch.clamp(blurred[7], min=0.0)

                # Per-channel weight normalization keeps flat surfaces neutral while preserving LoCA
                layer_rgb = b_rgb / torch.clamp(b_wc3, min=1e-3)
                b_wc_min = b_wc3.min(dim=0).values
                valid_color = b_wc_min > 1e-3

                if not has_bg:
                    cov = torch.clamp(b_wc_min / 0.05, 0.0, 1.0)
                    tile_acc = tile_acc * (1.0 - cov.unsqueeze(0)) + layer_rgb * cov.unsqueeze(0)
                    has_bg = True
                else:
                    raw_alpha = torch.clamp(b_wl / torch.clamp(b_vis, min=0.02), 0.0, 1.0)
                    conf = torch.clamp(b_vis / 0.04, 0.0, 1.0) * torch.clamp(b_wc_min / 0.01, 0.0, 1.0)
                    alpha = torch.where(valid_color, raw_alpha * conf, torch.zeros_like(raw_alpha))
                    tile_acc = tile_acc * (1.0 - alpha.unsqueeze(0)) + layer_rgb * alpha.unsqueeze(0)

            # Extract core tile region and blend into full canvas with partition-of-unity window
            cy0, cy1 = ys - py0, ye - py0
            cx0, cx1 = xs - px0, xe - px0
            win_2d = torch.from_numpy(wy[:, None] * wx[None, :]).unsqueeze(0)
            out_accum[:, ys:ye, xs:xe].add_(tile_acc[:, cy0:cy1, cx0:cx1] * win_2d)

    out_lin = apply_optical_vignetting(out_accum, vignetting_fn)
    out_lin = _compress_highlights(out_lin, highlight_boost)
    out_srgb = linear_to_srgb(out_lin)
    out_u8 = (
        torch.clamp(torch.round(out_srgb * 255.0), 0.0, 255.0)
        .permute(1, 2, 0)
        .to(torch.uint8)
        .numpy()
    )

    stats = SpatiallyVaryingStats(
        num_bg_layers=len(used_bg_set),
        num_fg_layers=len(used_fg_set),
        max_bg_radius_px=max(bg_radii) if bg_radii else 0.0,
        max_fg_radius_px=max(fg_radii) if fg_radii else 0.0,
        num_tiles=num_tiles,
    )
    return out_u8, stats
