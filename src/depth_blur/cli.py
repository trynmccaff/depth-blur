"""Command-line interface for Depth Blur."""

from __future__ import annotations

import time
from pathlib import Path

import click
import numpy as np
from PIL import Image

from .bokeh import render_bokeh
from .depth import VALID_MODELS, estimate_depth, select_device
from .optics import compute_signed_coc, select_focus
from .parametric import render_parametric_lens
from .raytrace import LENS_PRESETS, render_raytraced_lens
from .viz import render_depth_visualization, render_side_by_side


def _save_image(rgb: np.ndarray, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb, mode="RGB")
    if fmt == "jpg":
        img.save(path, format="JPEG", quality=95, subsampling=0)
    else:
        img.save(path, format="PNG")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument(
    "input_image",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory. Defaults to ./outputs/<image_stem>.",
)
@click.option(
    "--mode",
    type=click.Choice(["circular", "parametric", "raytrace"], case_sensitive=False),
    default="raytrace",
    show_default=True,
    help="Renderer: 'raytrace' (7-wavelength lens prescription), 'parametric' (cat's-eye + SA + vignetting), or 'circular' (5-component separable disc).",
)
@click.option(
    "--lens",
    type=click.Choice(tuple(LENS_PRESETS.keys()), case_sensitive=False),
    default="planar-50",
    show_default=True,
    help="Lens prescription for --mode raytrace.",
)
@click.option(
    "--distance-mode",
    type=click.Choice(["equiv-mag", "real-dist"], case_sensitive=False),
    default="equiv-mag",
    show_default=True,
    help="Distance mapping for --mode raytrace: 'equiv-mag' preserves framing-matched DoF; 'real-dist' uses raw metric depth.",
)
@click.option(
    "--f-stop",
    type=float,
    default=2.8,
    show_default=True,
    help="Simulated lens aperture f-number (e.g. 1.4, 2.0, 2.8, 4.0).",
)
@click.option(
    "--blur-strength",
    type=float,
    default=1.0,
    show_default=True,
    help="Multiplier on physical thin-lens blur radius (circular/parametric modes).",
)
@click.option(
    "--focus-point",
    type=str,
    default=None,
    help="Focus point as 'X,Y' in normalized [0,1] coords (e.g. '0.5,0.4') or pixels ('640,480'). "
    "Omit to auto-select the subject.",
)
@click.option(
    "--focus-depth",
    type=float,
    default=None,
    help="Explicit focus distance in meters (overrides --focus-point and auto focus).",
)
@click.option(
    "--focal-length",
    type=float,
    default=None,
    help="Override 35mm-equivalent focal length in mm (circular/parametric modes). Defaults to EXIF or estimated.",
)
@click.option(
    "--model",
    type=click.Choice(VALID_MODELS, case_sensitive=False),
    default="depthpro2-b",
    show_default=True,
    help="Apple Depth Pro 2 model size (s=97MB, b=386MB, l=1.3GB, h=3.5GB).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "mps", "cpu", "cuda"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Compute device for Depth Pro 2 / circular mode. 'auto' prefers Apple Silicon MPS.",
)
@click.option(
    "--layers",
    type=int,
    default=14,
    show_default=True,
    help="Number of depth layers for bokeh compositing.",
)
@click.option(
    "--max-size",
    type=int,
    default=2048,
    show_default=True,
    help="Cap longest input edge in pixels before processing (0 disables resizing).",
)
@click.option(
    "--max-blur-radius",
    type=float,
    default=None,
    help="Optional maximum bokeh disc radius in pixels (circular/parametric modes).",
)
@click.option(
    "--highlight-boost",
    type=float,
    default=0.2,
    show_default=True,
    help="Optional SDR specular highlight bloom boost (0.0 = strict linear).",
)
@click.option(
    "--no-vignetting",
    is_flag=True,
    default=False,
    help="Disable optical corner vignetting in parametric/raytrace modes.",
)
@click.option(
    "--depth-cache",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional .npz cache path to reuse Depth Pro 2 metric depth across renders.",
)
@click.option(
    "--format",
    "img_format",
    type=click.Choice(["png", "jpg"], case_sensitive=False),
    default="png",
    show_default=True,
    help="Output image file format.",
)
@click.option(
    "--save-depth-npz",
    is_flag=True,
    default=False,
    help="Also save raw metric depth and signed CoC arrays as <stem>_depth.npz.",
)
def main(
    input_image: Path,
    output_dir: Path | None,
    mode: str,
    lens: str,
    distance_mode: str,
    f_stop: float,
    blur_strength: float,
    focus_point: str | None,
    focus_depth: float | None,
    focal_length: float | None,
    model: str,
    device: str,
    layers: int,
    max_size: int,
    max_blur_radius: float | None,
    highlight_boost: float,
    no_vignetting: bool,
    depth_cache: Path | None,
    img_format: str,
    save_depth_npz: bool,
) -> None:
    """Simulate real camera lenses along Apple Depth Pro 2 metric depth maps."""
    t_start = time.perf_counter()
    stem = input_image.stem
    out_dir = (output_dir if output_dir is not None else Path("outputs") / stem).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = img_format.lower()
    mode_l = mode.lower()

    click.echo(f"Input: {input_image.resolve()}")
    click.echo(f"Depth Pro 2 ({model}) | Mode: {mode_l} | f/{f_stop:g}")

    t0 = time.perf_counter()
    depth_res = estimate_depth(
        image_path=input_image,
        model_name=model.lower(),
        device_spec=device,
        max_size=max_size if max_size > 0 else None,
        cache_path=depth_cache,
    )
    t_depth = time.perf_counter() - t0
    h, w = depth_res.image_rgb.shape[:2]

    eff_f35 = float(focal_length) if focal_length is not None else depth_res.f_35mm
    focus = select_focus(
        depth_res.inv_depth,
        focus_point=focus_point,
        focus_depth_m=focus_depth,
    )

    signed_coc = compute_signed_coc(
        inv_depth=depth_res.inv_depth,
        focus_depth_m=focus.depth_m,
        f_35mm=eff_f35,
        f_stop=f_stop,
        blur_strength=blur_strength,
        max_radius_px=max_blur_radius,
    )

    click.echo(
        f"  Image: {w}x{h} | Depth device: {depth_res.device} ({t_depth:.2f}s) | "
        f"Native focal: {depth_res.f_35mm:.1f} mm ({depth_res.f_source}) | "
        f"Focus ({focus.method}): {focus.depth_m:.2f} m at ({focus.x}, {focus.y})"
    )

    t1 = time.perf_counter()
    if mode_l == "raytrace":
        bokeh_rgb, stats = render_raytraced_lens(
            image_rgb=depth_res.image_rgb,
            inv_depth=depth_res.inv_depth,
            focus_depth_m=focus.depth_m,
            native_f35_mm=depth_res.f_35mm,
            f_stop=f_stop,
            lens_name=lens.lower(),
            distance_mode=distance_mode.lower(),
            num_layers=layers,
            highlight_boost=highlight_boost,
            apply_vignetting=not no_vignetting,
        )
        after_caption = (
            f"Ray-Traced {LENS_PRESETS[lens.lower()].name} (f/{f_stop:g}, {distance_mode}, focus {focus.depth_m:.2f} m)"
        )
    elif mode_l == "parametric":
        bokeh_rgb, stats = render_parametric_lens(
            image_rgb=depth_res.image_rgb,
            signed_coc=signed_coc,
            f_stop=f_stop,
            f_35mm=eff_f35,
            num_layers=layers,
            highlight_boost=highlight_boost,
            apply_vignetting=not no_vignetting,
        )
        after_caption = f"Parametric Lens ({eff_f35:.0f} mm, f/{f_stop:g}, focus {focus.depth_m:.2f} m)"
    else:
        torch_device = select_device(device)
        bokeh_rgb, stats = render_bokeh(
            image_rgb=depth_res.image_rgb,
            signed_coc=signed_coc,
            device=torch_device,
            num_layers=layers,
            highlight_boost=highlight_boost,
        )
        after_caption = f"5-Component Circular ({eff_f35:.0f} mm, f/{f_stop:g}, focus {focus.depth_m:.2f} m)"
    t_bokeh = time.perf_counter() - t1

    depth_vis = render_depth_visualization(
        inv_depth=depth_res.inv_depth,
        depth_m=depth_res.depth_m,
        focus=focus,
        f_35mm=eff_f35,
        model_name=depth_res.model_name,
    )
    compare_rgb = render_side_by_side(depth_res.image_rgb, bokeh_rgb, after_caption)

    bokeh_path = out_dir / f"{stem}_bokeh.{ext}"
    depth_path = out_dir / f"{stem}_depth.{ext}"
    compare_path = out_dir / f"{stem}_compare.{ext}"

    _save_image(bokeh_rgb, bokeh_path, ext)
    _save_image(depth_vis, depth_path, ext)
    _save_image(compare_rgb, compare_path, ext)

    if save_depth_npz:
        npz_path = out_dir / f"{stem}_depth.npz"
        np.savez_compressed(
            npz_path,
            depth_m=depth_res.depth_m,
            inv_depth=depth_res.inv_depth,
            signed_coc=signed_coc,
            focallength_px=np.float32(depth_res.f_px),
            f_35mm=np.float32(eff_f35),
            focus_depth_m=np.float32(focus.depth_m),
            focus_xy=np.array([focus.x, focus.y], dtype=np.int32),
        )

    t_total = time.perf_counter() - t_start
    click.echo(
        f"  Rendered: {stats.num_bg_layers} bg + {stats.num_fg_layers} fg layers | "
        f"Max radius: bg {stats.max_bg_radius_px:.1f} px, fg {stats.max_fg_radius_px:.1f} px | "
        f"Render time: {t_bokeh:.2f}s (total {t_total:.2f}s)"
    )
    click.echo("Outputs:")
    click.echo(f"  Bokeh:   {bokeh_path}")
    click.echo(f"  Depth:   {depth_path}")
    click.echo(f"  Compare: {compare_path}")


if __name__ == "__main__":
    main()
