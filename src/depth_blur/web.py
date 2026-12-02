"""Interactive tap-to-focus web editor for ray-traced lens simulation."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from .depth import DepthResult, estimate_depth
from .optics import select_focus
from .rawio import SUPPORTED_EXTENSIONS, extension_for_upload
from .raytrace import (
    LENS_PRESETS,
    render_lens_diagram_png,
    render_psf_gallery_png,
    render_raytraced_lens,
)
from .viz import render_depth_visualization

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
CACHE_DIR = PROJECT_ROOT / "outputs" / "depth_cache"
UPLOAD_DIR = PROJECT_ROOT / "outputs" / "web_uploads"
OPTICS_CACHE_DIR = PROJECT_ROOT / "outputs" / "optics_cache"

SUPPORTED_EXTS = SUPPORTED_EXTENSIONS
MAX_UPLOAD_BYTES = 160 * 1024 * 1024


@dataclass
class PhotoEntry:
    """Loaded photo with full-resolution and fast-preview Depth Pro 2 buffers."""

    photo_id: str
    label: str
    source_path: Path
    full: DepthResult
    preview_rgb: np.ndarray
    preview_inv_depth: np.ndarray
    default_fx: float
    default_fy: float
    default_depth_m: float


class RenderRequest(BaseModel):
    lens: str = Field(default="planar-50")
    f_stop: float = Field(default=2.8, ge=1.4, le=8.0)
    distance_mode: str = Field(default="equiv-mag")
    fx: float = Field(default=0.5, ge=0.0, le=1.0)
    fy: float = Field(default=0.5, ge=0.0, le=1.0)
    highlight_boost: float = Field(default=0.25, ge=0.0, le=1.0)
    vignetting: bool = Field(default=True)
    quality: str = Field(default="preview")  # "preview" or "full"


class PhotoStore:
    """In-memory + disk-cached store for uploaded and preloaded photos."""

    def __init__(self, model_name: str = "depthpro2-b", preview_max_size: int = 1050):
        self.model_name = model_name
        self.preview_max_size = preview_max_size
        self._photos: dict[str, PhotoEntry] = {}
        self._order: list[str] = []
        self._depth_lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._optics_cache: dict[tuple[str, str], bytes] = {}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        OPTICS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _make_preview(self, res: DepthResult) -> tuple[np.ndarray, np.ndarray]:
        h, w = res.image_rgb.shape[:2]
        if max(h, w) <= self.preview_max_size:
            return res.image_rgb, res.inv_depth
        scale = self.preview_max_size / float(max(h, w))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        rgb_p = np.array(
            Image.fromarray(res.image_rgb).resize((nw, nh), Image.Resampling.LANCZOS),
            dtype=np.uint8,
            copy=True,
        )
        inv_p = np.array(
            Image.fromarray(res.inv_depth, mode="F").resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
            copy=True,
        )
        return rgb_p, inv_p

    def load_or_register(
        self,
        photo_id: str,
        label: str,
        image_path: Path,
        default_focus_norm: tuple[float, float] | None = None,
    ) -> PhotoEntry:
        if photo_id in self._photos:
            return self._photos[photo_id]

        cache_path = CACHE_DIR / f"{photo_id}.npz"
        with self._depth_lock:
            if photo_id in self._photos:
                return self._photos[photo_id]
            res = estimate_depth(
                image_path=image_path,
                model_name=self.model_name,
                device_spec="auto",
                max_size=2048,
                cache_path=cache_path,
            )

        h, w = res.image_rgb.shape[:2]
        if default_focus_norm is not None:
            fx_n, fy_n = default_focus_norm
            focus = select_focus(res.inv_depth, focus_point=f"{fx_n:.4f},{fy_n:.4f}")
        else:
            focus = select_focus(res.inv_depth)
            fx_n = focus.x / max(w - 1, 1)
            fy_n = focus.y / max(h - 1, 1)

        prev_rgb, prev_inv = self._make_preview(res)
        entry = PhotoEntry(
            photo_id=photo_id,
            label=label,
            source_path=image_path,
            full=res,
            preview_rgb=prev_rgb,
            preview_inv_depth=prev_inv,
            default_fx=float(fx_n),
            default_fy=float(fy_n),
            default_depth_m=float(focus.depth_m),
        )
        self._photos[photo_id] = entry
        if photo_id not in self._order:
            self._order.append(photo_id)
        return entry

    def forget_saved_uploads(self) -> None:
        """Drop every uploaded photo from memory and disk. The editor keeps one photo at a time."""
        with self._depth_lock:
            self._photos.clear()
            self._order.clear()
            sample_stems = {
                p.stem
                for p in (PROJECT_ROOT / "samples").glob("*")
                if p.is_file() and not p.name.startswith(".")
            }
            for up in UPLOAD_DIR.glob("*"):
                if not up.is_file() or up.name.startswith("."):
                    continue
                cache = CACHE_DIR / f"{up.stem}.npz"
                cache.unlink(missing_ok=True)
                up.unlink(missing_ok=True)
            for cache in CACHE_DIR.glob("*.npz"):
                stem = cache.stem
                if stem in sample_stems:
                    continue
                if len(stem) > 11 and all(c in "0123456789abcdef" for c in stem[:10]) and stem[10] == "_":
                    cache.unlink(missing_ok=True)

    def preload_defaults(self) -> None:
        # Auto-load any local sample images that already have a cached depth map
        samples_dir = PROJECT_ROOT / "samples"
        if samples_dir.exists():
            for p in sorted(samples_dir.iterdir()):
                if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                pid = p.stem
                if (CACHE_DIR / f"{pid}.npz").exists():
                    try:
                        self.load_or_register(pid, pid, p)
                    except Exception as exc:  # pragma: no cover
                        print(f"Warning: could not preload {pid}: {exc}")

        # Also reload any previously uploaded photos that already have a depth cache
        for up in sorted(UPLOAD_DIR.glob("*")):
            if not up.is_file() or up.name.startswith("."):
                continue
            pid = up.stem
            if pid not in self._photos and (CACHE_DIR / f"{pid}.npz").exists():
                clean_label = pid.split("_", 1)[1] if "_" in pid else pid
                try:
                    self.load_or_register(pid, clean_label, up)
                except Exception:
                    continue

    def list_photos(self) -> list[dict]:
        out = []
        for pid in self._order:
            e = self._photos[pid]
            h, w = e.full.image_rgb.shape[:2]
            out.append(
                {
                    "id": e.photo_id,
                    "label": e.label,
                    "width": w,
                    "height": h,
                    "f_35mm": round(e.full.f_35mm, 1),
                    "f_source": e.full.f_source,
                    "default_fx": round(e.default_fx, 4),
                    "default_fy": round(e.default_fy, 4),
                    "default_depth_m": round(e.default_depth_m, 2),
                }
            )
        return out

    def get(self, photo_id: str) -> PhotoEntry:
        if photo_id not in self._photos:
            raise HTTPException(status_code=404, detail=f"Photo '{photo_id}' not found.")
        return self._photos[photo_id]

    def get_optics_png(self, lens_key: str, kind: str) -> bytes:
        if lens_key not in LENS_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown lens '{lens_key}'.")
        key = (lens_key, kind)
        if key in self._optics_cache:
            return self._optics_cache[key]
        disk_path = OPTICS_CACHE_DIR / f"{lens_key}_{kind}.png"
        if disk_path.exists():
            data = disk_path.read_bytes()
        elif kind == "diagram":
            data = render_lens_diagram_png(lens_key, str(disk_path))
        elif kind == "psf":
            data = render_psf_gallery_png(lens_key, str(disk_path))
        else:
            raise HTTPException(status_code=400, detail="kind must be 'diagram' or 'psf'")
        self._optics_cache[key] = data
        return data


def _encode_image(rgb: np.ndarray, fmt: str = "jpeg", quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(rgb, mode="RGB")
    if fmt == "png":
        img.save(buf, format="PNG")
    else:
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def create_app(model_name: str = "depthpro2-b") -> FastAPI:
    app = FastAPI(title="Depth Blur — Ray-Traced Lens Simulator")
    store = PhotoStore(model_name=model_name)
    store.forget_saved_uploads()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/lenses")
    def list_lenses() -> list[dict]:
        return [
            {
                "key": p.key,
                "name": p.name,
                "short_name": p.short_name,
                "subtitle": p.subtitle,
                "efl_mm": p.efl_nominal_mm,
                "f_stop_min": p.f_stop_min,
            }
            for p in LENS_PRESETS.values()
        ]

    @app.get("/api/photos")
    def list_photos() -> list[dict]:
        return store.list_photos()

    @app.post("/api/photos")
    async def upload_photo(file: UploadFile = File(...)) -> dict:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image too large (max 160 MB).")

        orig_name = Path(file.filename or "photo.jpg").name
        ext = extension_for_upload(orig_name, file.content_type, raw)
        store.forget_saved_uploads()
        stem_safe = "".join(c for c in Path(orig_name).stem if c.isalnum() or c in ("-", "_"))[:32] or "photo"
        digest = hashlib.sha1(raw).hexdigest()[:10]
        photo_id = f"{digest}_{stem_safe}"
        save_path = UPLOAD_DIR / f"{photo_id}{ext}"
        if not save_path.exists():
            save_path.write_bytes(raw)

        t0 = time.perf_counter()
        try:
            entry = store.load_or_register(photo_id, stem_safe, save_path)
        except Exception as exc:
            save_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Could not read that photo: {exc}") from exc

        h, w = entry.full.image_rgb.shape[:2]
        return {
            "id": entry.photo_id,
            "label": entry.label,
            "width": w,
            "height": h,
            "f_35mm": round(entry.full.f_35mm, 1),
            "f_source": entry.full.f_source,
            "default_fx": round(entry.default_fx, 4),
            "default_fy": round(entry.default_fy, 4),
            "default_depth_m": round(entry.default_depth_m, 2),
            "depth_time_s": round(time.perf_counter() - t0, 2),
        }

    @app.get("/api/photos/{photo_id}/original")
    def get_original(photo_id: str, quality: str = Query(default="preview")) -> Response:
        entry = store.get(photo_id)
        if quality == "full":
            data = _encode_image(entry.full.image_rgb, fmt="png")
            return Response(content=data, media_type="image/png")
        data = _encode_image(entry.preview_rgb, fmt="jpeg", quality=92)
        return Response(content=data, media_type="image/jpeg")

    @app.get("/api/photos/{photo_id}/autofocus")
    def get_autofocus(photo_id: str) -> dict:
        entry = store.get(photo_id)
        h, w = entry.full.image_rgb.shape[:2]
        focus = select_focus(entry.full.inv_depth)
        return {
            "fx": round(focus.x / max(w - 1, 1), 4),
            "fy": round(focus.y / max(h - 1, 1), 4),
            "depth_m": round(focus.depth_m, 2),
        }

    @app.get("/api/photos/{photo_id}/depth")
    def get_depth(
        photo_id: str,
        fx: float = Query(default=0.5, ge=0.0, le=1.0),
        fy: float = Query(default=0.5, ge=0.0, le=1.0),
    ) -> Response:
        entry = store.get(photo_id)
        focus = select_focus(entry.preview_inv_depth, focus_point=f"{fx:.4f},{fy:.4f}")
        depth_m = np.where(entry.preview_inv_depth > 1e-4, 1.0 / np.maximum(entry.preview_inv_depth, 1e-4), np.inf)
        vis = render_depth_visualization(
            inv_depth=entry.preview_inv_depth,
            depth_m=depth_m,
            focus=focus,
            f_35mm=entry.full.f_35mm,
            model_name=entry.full.model_name,
        )
        return Response(content=_encode_image(vis, fmt="jpeg", quality=90), media_type="image/jpeg")

    @app.post("/api/photos/{photo_id}/render")
    def render_photo(photo_id: str, req: RenderRequest) -> Response:
        entry = store.get(photo_id)
        is_full = req.quality == "full"

        if req.lens == "bypass":
            rgb = entry.full.image_rgb if is_full else entry.preview_rgb
            focus = select_focus(entry.preview_inv_depth, focus_point=f"{req.fx:.4f},{req.fy:.4f}")
            fmt = "png" if is_full else "jpeg"
            return Response(
                content=_encode_image(rgb, fmt=fmt, quality=93),
                media_type="image/png" if is_full else "image/jpeg",
                headers={
                    "X-Render-Ms": "0",
                    "X-Focus-Depth-M": f"{focus.depth_m:.2f}",
                    "X-Max-Bg-Px": "0.0",
                    "X-Max-Fg-Px": "0.0",
                },
            )

        if req.lens not in LENS_PRESETS:
            raise HTTPException(status_code=400, detail=f"Unknown lens '{req.lens}'.")
        if req.distance_mode not in ("equiv-mag", "real-dist"):
            raise HTTPException(status_code=400, detail="distance_mode must be 'equiv-mag' or 'real-dist'.")

        rgb_in = entry.full.image_rgb if is_full else entry.preview_rgb
        inv_in = entry.full.inv_depth if is_full else entry.preview_inv_depth
        focus = select_focus(inv_in, focus_point=f"{req.fx:.4f},{req.fy:.4f}")

        t0 = time.perf_counter()
        with store._render_lock:
            out_rgb, stats = render_raytraced_lens(
                image_rgb=rgb_in,
                inv_depth=inv_in,
                focus_depth_m=focus.depth_m,
                native_f35_mm=entry.full.f_35mm,
                f_stop=req.f_stop,
                lens_name=req.lens,
                distance_mode=req.distance_mode,
                num_layers=12 if is_full else 10,
                highlight_boost=req.highlight_boost,
                apply_vignetting=req.vignetting,
                n_rays_per_wl=7000 if is_full else 4200,
            )
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        fmt = "png" if is_full else "jpeg"
        data = _encode_image(out_rgb, fmt=fmt, quality=93)
        headers = {
            "X-Render-Ms": str(elapsed_ms),
            "X-Focus-Depth-M": f"{focus.depth_m:.2f}",
            "X-Max-Bg-Px": f"{stats.max_bg_radius_px:.1f}",
            "X-Max-Fg-Px": f"{stats.max_fg_radius_px:.1f}",
        }
        if is_full:
            headers["Content-Disposition"] = (
                f'attachment; filename="{entry.label}_{req.lens}_f{req.f_stop:.1f}.png"'
            )
        return Response(
            content=data,
            media_type="image/png" if is_full else "image/jpeg",
            headers=headers,
        )

    @app.get("/api/lenses/{lens_key}/diagram")
    def lens_diagram(lens_key: str) -> Response:
        return Response(content=store.get_optics_png(lens_key, "diagram"), media_type="image/png")

    @app.get("/api/lenses/{lens_key}/psf")
    def lens_psf(lens_key: str) -> Response:
        return Response(content=store.get_optics_png(lens_key, "psf"), media_type="image/png")

    return app


@click.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8590, type=int, show_default=True)
@click.option("--model", default="depthpro2-b", show_default=True)
def main(host: str, port: int, model: str) -> None:
    """Start the interactive Ray-Traced Lens Simulator web server."""
    app = create_app(model_name=model)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
