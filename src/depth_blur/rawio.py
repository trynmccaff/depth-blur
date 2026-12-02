"""Decode camera RAW photos, including iPhone ProRAW DNG files."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from depth_pro_2 import load_rgb

STILL_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
RAW_EXTENSIONS = {
    ".dng",
    ".raw",
    ".cr2",
    ".cr3",
    ".nef",
    ".nrw",
    ".arw",
    ".srf",
    ".sr2",
    ".raf",
    ".orf",
    ".rw2",
    ".pef",
    ".srw",
    ".rwl",
    ".iiq",
    ".3fr",
    ".fff",
    ".erf",
    ".mef",
    ".mos",
    ".kdc",
    ".dcr",
    ".x3f",
    ".gpr",
}
SUPPORTED_EXTENSIONS = STILL_EXTENSIONS | RAW_EXTENSIONS

_CONTENT_TYPE_EXT = {
    "image/x-adobe-dng": ".dng",
    "image/dng": ".dng",
    "image/x-canon-cr2": ".cr2",
    "image/x-canon-cr3": ".cr3",
    "image/x-nikon-nef": ".nef",
    "image/x-sony-arw": ".arw",
    "image/x-fuji-raf": ".raf",
    "image/x-olympus-orf": ".orf",
    "image/x-panasonic-rw2": ".rw2",
}


def extension_for_upload(filename: str, content_type: str | None, data: bytes) -> str:
    """Pick a file extension for an upload, keeping RAW files as RAW."""
    ext = Path(filename or "").suffix.lower()
    if ext in SUPPORTED_EXTENSIONS:
        return ext
    ctype = (content_type or "").split(";")[0].strip().lower()
    mapped = _CONTENT_TYPE_EXT.get(ctype)
    if mapped:
        return mapped
    if _looks_like_tiff(data):
        return ".dng"
    return ".jpg"


def load_raw_rgb(path: Path | str) -> tuple[np.ndarray, float | None]:
    """Decode a RAW photo to an upright RGB image and optional focal length in pixels.

    On this Mac, Apple's image tools decode iPhone ProRAW the way Photos does.
    ``rawpy`` is used when those tools cannot read the file.
    """
    path = Path(path)
    errors: list[str] = []
    if sys.platform == "darwin":
        try:
            return _load_via_sips(path)
        except Exception as exc:
            errors.append(str(exc))
    try:
        return _load_via_rawpy(path)
    except Exception as exc:
        errors.append(str(exc))
    detail = "; ".join(errors) if errors else "no RAW decoder is available"
    raise ValueError(f"Could not read this RAW photo ({detail}).")


def _looks_like_tiff(data: bytes) -> bool:
    return len(data) >= 4 and data[:2] in (b"II", b"MM") and data[2:4] in (b"*\x00", b"\x00*")


def _load_via_sips(path: Path) -> tuple[np.ndarray, float | None]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "decoded.jpg"
        proc = subprocess.run(
            [
                "/usr/bin/sips",
                "-s",
                "format",
                "jpeg",
                "-s",
                "formatOptions",
                "92",
                "-Z",
                "4096",
                str(path),
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            message = (proc.stderr or proc.stdout or "could not decode RAW").strip()
            raise RuntimeError(message.splitlines()[-1][:240])
        return load_rgb(out)


def _load_via_rawpy(path: Path) -> tuple[np.ndarray, float | None]:
    try:
        import rawpy
    except ImportError as exc:
        raise RuntimeError("this computer has no RAW decoder for that file") from exc
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=True)
    return np.ascontiguousarray(rgb), None
