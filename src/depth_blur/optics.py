"""Focus selection and physical thin-lens Circle of Confusion (CoC) computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .depth import fpx_from_f35


@dataclass
class FocusSelection:
    """Resolved focus distance and image coordinates."""

    x: int  # pixel x coordinate (0..W-1)
    y: int  # pixel y coordinate (0..H-1)
    depth_m: float  # focus distance in meters
    method: str  # "auto", "point", or "depth"


def parse_focus_point(spec: str, width: int, height: int) -> tuple[int, int]:
    """Parse 'x,y' as normalized [0, 1] floats or integer pixel coordinates."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Invalid --focus-point '{spec}'. Expected 'X,Y' (e.g. '0.5,0.4' or '640,480').")
    raw_x, raw_y = float(parts[0]), float(parts[1])

    if 0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0:
        px = int(round(raw_x * (width - 1)))
        py = int(round(raw_y * (height - 1)))
    else:
        px = int(round(raw_x))
        py = int(round(raw_y))

    px = max(0, min(width - 1, px))
    py = max(0, min(height - 1, py))
    return px, py


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    idx = int(np.searchsorted(cdf, 0.5 * cdf[-1]))
    return float(v[min(idx, len(v) - 1)])


def auto_pick_focus(inv_depth: np.ndarray) -> FocusSelection:
    """Automatically choose the main subject's depth and centroid.

    Searches the central subject region for the nearest substantial depth cluster
    weighted toward the upper-center of the frame, avoiding bottom-edge clutter
    and distant sky/background.
    """
    h, w = inv_depth.shape

    # Central subject window (excludes extreme edges and bottom foreground clutter)
    x0, x1 = int(0.18 * w), int(0.82 * w)
    y0, y1 = int(0.12 * h), int(0.82 * h)
    roi = inv_depth[y0:y1, x0:x1]
    rh, rw = roi.shape

    yy, xx = np.mgrid[0:rh, 0:rw]
    # Center bias slightly above vertical midpoint (typical portrait/subject framing)
    cy, cx = (0.44 * h - y0), (0.50 * w - x0)
    sy, sx = 0.24 * h, 0.22 * w
    center_weight = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    valid = roi > 1e-4
    if not np.any(valid):
        return FocusSelection(x=w // 2, y=h // 2, depth_m=5.0, method="auto")

    vals = roi[valid]
    wts = center_weight[valid]

    d_lo = float(np.percentile(vals, 25))
    d_hi = float(np.percentile(vals, 98.5))
    if d_hi <= d_lo * 1.05:
        med_d = _weighted_median(vals, wts)
        return FocusSelection(x=w // 2, y=int(0.45 * h), depth_m=1.0 / max(med_d, 1e-4), method="auto")

    # Prefer nearer large regions in the central window via a disparity histogram
    # weighted by spatial center-bias and a mild proximity preference.
    norm_d = np.clip((vals - d_lo) / (d_hi - d_lo), 0.0, 1.0)
    score_w = wts * (0.25 + 0.75 * (norm_d**0.75))

    bins = 64
    hist, edges = np.histogram(vals, bins=bins, range=(d_lo, d_hi), weights=score_w)
    smooth = gaussian_filter1d(hist.astype(np.float64), sigma=1.6)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    max_peak = float(smooth.max())
    # Find local maxima that carry meaningful mass
    peaks = []
    for i in range(bins):
        left = smooth[i - 1] if i > 0 else -1.0
        right = smooth[i + 1] if i < bins - 1 else -1.0
        if smooth[i] >= left and smooth[i] >= right and smooth[i] >= 0.30 * max_peak:
            peaks.append(i)

    # Pick the nearest (highest inverse depth) substantial peak, provided its
    # surrounding depth band holds at least 6% of the ROI center-weighted mass.
    chosen_d = float(bin_centers[int(np.argmax(smooth))])
    total_roi_w = float(wts.sum())
    for idx in reversed(peaks):
        cand_d = float(bin_centers[idx])
        band = np.abs(vals - cand_d) <= 0.14 * cand_d
        if float(wts[band].sum()) >= 0.06 * total_roi_w:
            chosen_d = cand_d
            break

    # Refine focus depth and centroid from pixels within +-12% of the chosen depth band
    band_mask = (roi > 1e-4) & (np.abs(roi - chosen_d) <= 0.12 * chosen_d)
    if np.any(band_mask):
        band_vals = roi[band_mask]
        band_wts = center_weight[band_mask]
        focus_inv_d = _weighted_median(band_vals, band_wts)
        w_sum = float(band_wts.sum())
        fx = int(round(x0 + float((xx[band_mask] * band_wts).sum()) / w_sum))
        fy = int(round(y0 + float((yy[band_mask] * band_wts).sum()) / w_sum))
    else:
        focus_inv_d = chosen_d
        fx, fy = w // 2, int(0.45 * h)

    return FocusSelection(
        x=max(0, min(w - 1, fx)),
        y=max(0, min(h - 1, fy)),
        depth_m=1.0 / max(focus_inv_d, 1e-4),
        method="auto",
    )


def select_focus(
    inv_depth: np.ndarray,
    focus_point: str | None = None,
    focus_depth_m: float | None = None,
) -> FocusSelection:
    """Resolve user-specified or automatic focus distance and coordinates."""
    h, w = inv_depth.shape

    if focus_depth_m is not None:
        if focus_depth_m <= 0:
            raise ValueError("--focus-depth must be positive (meters).")
        target_inv = 1.0 / focus_depth_m
        # Find nearest matching pixel near center for marker visualization
        yy, xx = np.mgrid[0:h, 0:w]
        dist_center = ((xx - w * 0.5) / w) ** 2 + ((yy - h * 0.5) / h) ** 2
        score = np.abs(inv_depth - target_inv) / max(target_inv, 1e-3) + 0.15 * dist_center
        flat_idx = int(np.argmin(score))
        fy, fx = divmod(flat_idx, w)
        return FocusSelection(x=fx, y=fy, depth_m=float(focus_depth_m), method="depth")

    if focus_point is not None:
        px, py = parse_focus_point(focus_point, w, h)
        r = max(3, min(h, w) // 100)
        patch = inv_depth[max(0, py - r) : min(h, py + r + 1), max(0, px - r) : min(w, px + r + 1)]
        valid = patch[patch > 1e-4]
        if valid.size == 0:
            depth_m = 50.0
        else:
            depth_m = float(1.0 / np.median(valid))
        return FocusSelection(x=px, y=py, depth_m=depth_m, method="point")

    return auto_pick_focus(inv_depth)


def compute_signed_coc(
    inv_depth: np.ndarray,
    focus_depth_m: float,
    f_35mm: float,
    f_stop: float = 1.8,
    blur_strength: float = 1.0,
    max_radius_px: float | None = None,
    deadzone_px: float = 0.35,
) -> np.ndarray:
    """Compute physical thin-lens signed Circle of Confusion radius in pixels.

    Positive values indicate background behind the focal plane; negative values
    indicate foreground in front of the focal plane.

    Args:
        inv_depth: Inverse metric depth ``1 / z`` in ``1 / meters`` (0 for sky).
        focus_depth_m: Focus distance ``z_f`` in meters.
        f_35mm: 35mm-equivalent focal length in millimeters.
        f_stop: Aperture f-number (e.g. 1.4, 1.8, 2.8). Smaller = stronger bokeh.
        blur_strength: Extra blur scale multiplier (1.0 = physical 35mm full-frame).
        max_radius_px: Optional maximum blur radius clamp in pixels. Defaults to
            ``min(64.0, 0.045 * max(H, W))``.
        deadzone_px: Small soft deadzone around the focal plane to keep the focus
            plane crisp without visible step artifacts.

    Returns:
        Signed CoC radius map of shape ``(H, W)`` in float32 pixels.
    """
    if f_stop <= 0:
        raise ValueError("--f-stop must be positive.")
    if blur_strength < 0:
        raise ValueError("--blur-strength must be non-negative.")

    h, w = inv_depth.shape
    f_m = f_35mm / 1000.0
    f_px = fpx_from_f35(w, h, f_35mm)

    # Thin-lens formula expressed in inverse depth d = 1/z so sky (d=0) is exact:
    #   r_signed = 0.5 * strength * (f_m * f_px) / (N * max(z_f - f_m, 0.05)) * (1 - z_f * d)
    denom = f_stop * max(focus_depth_m - f_m, 0.05)
    scale = 0.5 * blur_strength * (f_m * f_px) / denom
    signed_r = scale * (1.0 - focus_depth_m * inv_depth)

    # Soft deadzone near focus plane so in-focus subject stays tack sharp
    if deadzone_px > 0:
        abs_r = np.abs(signed_r)
        signed_r = np.sign(signed_r) * np.maximum(0.0, abs_r - deadzone_px)

    if max_radius_px is None:
        max_radius_px = min(64.0, 0.045 * max(h, w))

    return np.clip(signed_r, -max_radius_px, max_radius_px).astype(np.float32)
