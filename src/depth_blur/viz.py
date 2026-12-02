"""Depth-map visualization and side-by-side before/after comparison builders."""

from __future__ import annotations

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .optics import FocusSelection


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    initial_size: int,
    min_size: int = 11,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(min_size, initial_size)
    while size > min_size:
        font = _load_font(size)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
        size = max(min_size, int(size * 0.85))
    return _load_font(min_size)


def render_depth_visualization(
    inv_depth: np.ndarray,
    depth_m: np.ndarray,
    focus: FocusSelection,
    f_35mm: float,
    model_name: str,
) -> np.ndarray:
    """Create a colorized inverse-depth visualization with focus reticle and legend."""
    h, w = inv_depth.shape
    finite = np.isfinite(depth_m) & (inv_depth > 1e-5)

    if np.any(finite):
        lo = float(np.percentile(inv_depth[finite], 1.0))
        hi = float(np.percentile(inv_depth[finite], 99.0))
        near_m = 1.0 / max(hi, 1e-4)
        far_m = 1.0 / max(lo, 1e-4)
    else:
        lo, hi = 0.0, 1.0
        near_m, far_m = 1.0, 50.0

    norm = np.clip((inv_depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    cmap = matplotlib.colormaps["turbo"]
    rgba = cmap(norm)
    rgb = np.clip(np.round(rgba[..., :3] * 255.0), 0, 255).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Draw crisp focus reticle at (focus.x, focus.y)
    r = max(10, min(h, w) // 45)
    lw = max(2, min(h, w) // 400)
    cx, cy = focus.x, focus.y

    # Subtle dark outline behind white reticle for readability on any colormap value
    for color, extra in (((0, 0, 0), 2), ((255, 255, 255), 0)):
        w_line = lw + extra
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=w_line)
        arm = int(r * 1.6)
        gap = int(r * 0.45)
        draw.line((cx - arm, cy, cx - gap, cy), fill=color, width=w_line)
        draw.line((cx + gap, cy, cx + arm, cy), fill=color, width=w_line)
        draw.line((cx, cy - arm, cx, cy - gap), fill=color, width=w_line)
        draw.line((cx, cy + gap, cx, cy + arm), fill=color, width=w_line)

    # Add footer bar with depth scale and focus metadata
    bar_h = max(36, int(round(min(h, w) * 0.045)))
    canvas = Image.new("RGB", (w, h + bar_h), color=(18, 18, 22))
    canvas.paste(img, (0, 0))
    cdraw = ImageDraw.Draw(canvas)

    label = (
        f"Depth ({model_name}) | Focus ({focus.method}): {focus.depth_m:.2f} m "
        f"at ({focus.x}, {focus.y}) | Range: {near_m:.2f} m - {far_m:.1f} m | {f_35mm:.0f} mm eq."
    )
    pad_x = max(12, w // 60)
    font = _fit_font(cdraw, label, max_width=w - 2 * pad_x, initial_size=max(13, int(round(bar_h * 0.44))))
    bbox = cdraw.textbbox((0, 0), label, font=font)
    text_h = bbox[3] - bbox[1]
    cdraw.text((pad_x, h + (bar_h - text_h) // 2 - bbox[1]), label, fill=(235, 235, 240), font=font)

    return np.asarray(canvas, dtype=np.uint8)


def render_side_by_side(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    after_caption: str,
) -> np.ndarray:
    """Build a labeled side-by-side Before / After comparison image."""
    h, w = before_rgb.shape[:2]
    divider = max(4, w // 300)
    header_h = max(36, int(round(min(h, w) * 0.045)))
    total_w = 2 * w + divider
    total_h = h + header_h

    canvas = Image.new("RGB", (total_w, total_h), color=(18, 18, 22))
    canvas.paste(Image.fromarray(before_rgb, mode="RGB"), (0, header_h))
    canvas.paste(Image.fromarray(after_rgb, mode="RGB"), (w + divider, header_h))

    draw = ImageDraw.Draw(canvas)
    pad_x = max(14, w // 50)
    init_size = max(14, int(round(header_h * 0.48)))
    font = _fit_font(draw, after_caption, max_width=w - 2 * pad_x, initial_size=init_size)

    for text, x_offset in (("Before (Original)", 0), (after_caption, w + divider)):
        bbox = draw.textbbox((0, 0), text, font=font)
        text_h = bbox[3] - bbox[1]
        draw.text(
            (x_offset + pad_x, (header_h - text_h) // 2 - bbox[1]),
            text,
            fill=(240, 240, 245),
            font=font,
        )

    return np.asarray(canvas, dtype=np.uint8)


def render_three_way_comparison(
    original_rgb: np.ndarray,
    img_a_rgb: np.ndarray,
    img_b_rgb: np.ndarray,
    caption_orig: str,
    caption_a: str,
    caption_b: str,
) -> np.ndarray:
    """Build a labeled 3-panel comparison image: Original | Direction A | Direction B."""
    h, w = original_rgb.shape[:2]
    divider = max(4, w // 300)
    header_h = max(40, int(round(min(h, w) * 0.045)))
    total_w = 3 * w + 2 * divider
    total_h = h + header_h

    canvas = Image.new("RGB", (total_w, total_h), color=(18, 18, 22))
    canvas.paste(Image.fromarray(original_rgb, mode="RGB"), (0, header_h))
    canvas.paste(Image.fromarray(img_a_rgb, mode="RGB"), (w + divider, header_h))
    canvas.paste(Image.fromarray(img_b_rgb, mode="RGB"), (2 * (w + divider), header_h))

    draw = ImageDraw.Draw(canvas)
    pad_x = max(14, w // 50)
    init_size = max(14, int(round(header_h * 0.48)))
    longest = max((caption_orig, caption_a, caption_b), key=len)
    font = _fit_font(draw, longest, max_width=w - 2 * pad_x, initial_size=init_size)

    for text, x_offset in (
        (caption_orig, 0),
        (caption_a, w + divider),
        (caption_b, 2 * (w + divider)),
    ):
        bbox = draw.textbbox((0, 0), text, font=font)
        text_h = bbox[3] - bbox[1]
        draw.text(
            (x_offset + pad_x, (header_h - text_h) // 2 - bbox[1]),
            text,
            fill=(240, 240, 245),
            font=font,
        )

    return np.asarray(canvas, dtype=np.uint8)
