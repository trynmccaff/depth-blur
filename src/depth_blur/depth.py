"""Apple Depth Pro 2 metric depth estimation wrapper."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from depth_pro_2 import PRESETS, create_model_and_transforms, load_rgb
from PIL import Image

from .rawio import RAW_EXTENSIONS, load_raw_rgb

FULL_FRAME_DIAG_MM = math.sqrt(36.0**2 + 24.0**2)
VALID_MODELS = tuple(PRESETS.keys())


@dataclass
class DepthResult:
    """Metric depth estimation output for a single photo."""

    image_rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray  # (H, W) float32, meters (may be inf for sky)
    inv_depth: np.ndarray  # (H, W) float32, 1/meters (0.0 for sky)
    f_px: float  # focal length in pixels of image_rgb
    f_35mm: float  # 35mm-equivalent focal length in mm
    f_source: str  # "exif" or "estimated"
    model_name: str
    device: str


def select_device(device_spec: str = "auto") -> torch.device:
    """Resolve 'auto', 'mps', 'cuda', or 'cpu' to a torch.device."""
    spec = device_spec.lower().strip()
    if spec == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if spec == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if spec == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device_spec}'. Choose from auto, mps, cpu, cuda.")


def f35_from_fpx(width: int, height: int, f_px: float) -> float:
    """Convert focal length in pixels to 35mm-equivalent focal length in mm."""
    return float(f_px * FULL_FRAME_DIAG_MM / math.hypot(width, height))


def fpx_from_f35(width: int, height: int, f_35mm: float) -> float:
    """Convert 35mm-equivalent focal length in mm to pixels for an image of size (width, height)."""
    return float(f_35mm * math.hypot(width, height) / FULL_FRAME_DIAG_MM)


def load_image_for_depth(
    image_path: Path | str,
    max_size: int | None = 2048,
) -> tuple[np.ndarray, float | None]:
    """Load an RGB photo with EXIF orientation and optional longest-edge downscale.

    Args:
        image_path: Path to a JPEG, PNG, WebP, HEIC, or camera RAW photo.
        max_size: If positive and the longest image edge exceeds this value,
            resize proportionally with Lanczos filtering and scale ``f_px``.

    Returns:
        ``(image_rgb, f_px)`` where ``f_px`` is from EXIF or ``None``.
    """
    path = Path(image_path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        image_rgb, f_px = load_raw_rgb(path)
    else:
        image_rgb, f_px = load_rgb(path)
    h, w = image_rgb.shape[:2]

    if max_size and max_size > 0 and max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        pil_img = Image.fromarray(image_rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)
        image_rgb = np.array(pil_img, dtype=np.uint8, copy=True)
        if f_px is not None:
            f_px = float(f_px * (new_w / float(w)))

    return image_rgb, f_px


def estimate_depth(
    image_path: Path | str,
    model_name: str = "depthpro2-b",
    device_spec: str = "auto",
    max_size: int | None = 2048,
    cache_path: Path | str | None = None,
) -> DepthResult:
    """Run Apple Depth Pro 2 on a photo (or load from cache) and return metric depth."""
    if model_name not in PRESETS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {', '.join(VALID_MODELS)}.")

    image_rgb, exif_f_px = load_image_for_depth(image_path, max_size=max_size)
    h, w = image_rgb.shape[:2]

    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            data = np.load(cp)
            cached_depth = data["depth_m"].astype(np.float32)
            cached_model = str(data["model_name"].item()) if "model_name" in data else model_name
            if cached_depth.shape == (h, w) and cached_model == model_name:
                cached_inv = data["inv_depth"].astype(np.float32)
                cached_f_px = float(data["f_px"].item())
                cached_f_35mm = float(data["f_35mm"].item())
                cached_f_source = str(data["f_source"].item())
                return DepthResult(
                    image_rgb=image_rgb,
                    depth_m=cached_depth,
                    inv_depth=cached_inv,
                    f_px=cached_f_px,
                    f_35mm=cached_f_35mm,
                    f_source=cached_f_source,
                    model_name=cached_model,
                    device="cache",
                )

    device = select_device(device_spec)
    precision = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32

    model, transform = create_model_and_transforms(
        model_name,
        device=device,
        precision=precision,
    )
    model.eval()

    x = transform(image_rgb)
    with torch.inference_mode():
        pred = model.infer(x, f_px=exif_f_px)

    depth_t = pred["depth"].detach().float().cpu().numpy()
    f_px_val = pred["focallength_px"]
    if isinstance(f_px_val, torch.Tensor):
        f_px = float(f_px_val.detach().float().cpu().item())
    elif f_px_val is not None:
        f_px = float(f_px_val)
    else:
        # Conservative 28mm phone-camera fallback if focal length could not be determined
        f_px = fpx_from_f35(w, h, 28.0)

    # Free model weights from MPS unified memory before bokeh rendering
    del model, x, pred
    if device.type == "mps":
        torch.mps.empty_cache()

    # Sanitize metric depth and compute inverse depth (0.0 for infinite/sky pixels)
    depth_m = np.where(np.isnan(depth_t), np.inf, depth_t).astype(np.float32)
    depth_m = np.where(depth_m <= 1e-4, np.inf, depth_m).astype(np.float32)
    inv_depth = np.where(np.isfinite(depth_m), 1.0 / np.maximum(depth_m, 1e-4), 0.0).astype(
        np.float32
    )

    f_35mm = f35_from_fpx(w, h, f_px)
    f_source = "exif" if exif_f_px is not None else "estimated"

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cp,
            depth_m=depth_m,
            inv_depth=inv_depth,
            f_px=np.float32(f_px),
            f_35mm=np.float32(f_35mm),
            f_source=np.array(f_source),
            model_name=np.array(model_name),
        )

    return DepthResult(
        image_rgb=image_rgb,
        depth_m=depth_m,
        inv_depth=inv_depth,
        f_px=f_px,
        f_35mm=f_35mm,
        f_source=f_source,
        model_name=model_name,
        device=str(device),
    )
