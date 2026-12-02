# Depth Blur — Ray-Traced Camera Lens Simulator

Simulate real full-frame camera lenses on ordinary phone photos using **Apple Depth Pro 2** metric depth maps and a **7-wavelength 3D optical ray tracer**.

Instead of applying a uniform circular blur, Depth Blur traces rays through published multi-element glass prescriptions (spherical and aspherical surfaces, Cauchy glass dispersion across 7 visible wavelengths, mechanical barrel clipping, and a 9-blade iris stop) to produce spatially varying, polychromatic point-spread functions (PSFs) and applies them back-to-front along the Depth Pro 2 depth map without edge halos.

![Carl Zeiss Planar T* 50mm f/1.4 optical raytrace](docs/planar50_raytrace.png)

## Supported Lens Prescriptions

| Key | Lens | Optical Formula |
|---|---|---|
| `summilux-35` | **Leica Summilux-M 35mm f/1.4 ASPH** | US Patent 5,161,060 Ex. 1 — 9 elements / 5 groups, 2 aspherical surfaces (`EFL = 35.4 mm`, `BFL = 19.6 mm`) |
| `planar-50` | **Carl Zeiss Planar T\* 50mm f/1.4** | US Patent 3,874,771 Ex. 5 — 7 elements / 6 groups (`EFL = 50.0 mm`, `BFL = 35.5 mm`) |
| `nikkor-85` | **Nikon AI Nikkor 85mm f/1.4S** | US Patent 4,396,256 Ex. 1 — 7 elements / 5 groups (`EFL = 85.0 mm`, `BFL = 42.6 mm`) |

What the ray tracer models physically:
- **Cat's-eye / football bokeh** and mechanical vignetting toward frame corners
- **Front vs. back spherical aberration** (center-bright front defocus, subtly rim-weighted back defocus)
- **Longitudinal and lateral chromatic aberration** (7 wavelengths `440–655 nm` mapped via CIE 1931 to linear sRGB)
- **9-blade iris polygon** when stopped down (`f/2.0`–`f/5.6`)
- **Halo-free depth compositing** in linear light with occluder-aware normalization and 1-px rim protection

![Carl Zeiss Planar T* 50mm f/1.4 7-wavelength polychromatic PSF gallery](docs/planar50_psf_gallery.png)

## Quick Start

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/). Works on Apple Silicon Macs (uses MPS automatically), NVIDIA GPUs (CUDA), or CPU.

```bash
git clone https://github.com/trynmccaff/depth-blur.git
cd depth-blur
uv sync --python 3.12
```

The first run automatically downloads the selected [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) checkpoint (`depthpro2-b`, 386 MB, plus the 94 MB FOV estimator when a photo lacks EXIF focal length) into PyTorch's cache (`~/.cache/torch/hub/checkpoints`).

### Interactive Web Editor

Launch the tap-to-focus editor in your browser:

```bash
uv run depth-blur-web
```

Then open the local URL printed by Uvicorn (default port `8590`), click **+ Upload Photo** (supports JPEG, PNG, WebP, and iPhone HEIC), tap anywhere on the photo to set focus, switch lenses/apertures, inspect the raytrace and PSF gallery under **Optics**, and click **Export PNG** for full-resolution output.

### CLI Usage

```bash
# Ray-traced Carl Zeiss Planar 50mm at f/2.8 (auto-picks subject)
uv run depth-blur photo.jpg

# Leica Summilux 35mm ASPH at f/2.8, tapping a normalized focus point (x, y in 0..1)
uv run depth-blur photo.jpg --lens summilux-35 --f-stop 2.8 --focus-point 0.50,0.40

# Nikon AI Nikkor 85mm f/1.4S at f/4.0 with highlight bloom and cached depth
uv run depth-blur photo.heic --lens nikkor-85 --f-stop 4.0 --highlight-boost 0.35 --depth-cache depth.npz
```

Outputs are saved to `outputs/<stem>/` (or `-o <dir>`):
- `<stem>_bokeh.png` — rendered photo
- `<stem>_depth.png` — colorized inverse-depth map with focus reticle and metric range
- `<stem>_compare.png` — side-by-side Before / After comparison

### Key CLI Options

| Option | Default | Description |
|---|---|---|
| `--mode` | `raytrace` | `raytrace` (7-λ lens prescription), `parametric` (native-focal cat's-eye + SA), or `circular` (5-component separable disc) |
| `--lens` | `planar-50` | `summilux-35`, `planar-50`, or `nikkor-85` |
| `--f-stop` | `2.8` | Simulated aperture f-number (`1.4`, `2.0`, `2.8`, `4.0`, `5.6`, etc.) |
| `--distance-mode` | `equiv-mag` | `equiv-mag` (framing-matched depth of field) or `real-dist` (raw metric distance) |
| `--focus-point X,Y` | auto | Normalized `[0,1]` coords (e.g. `0.5,0.4`) or pixels (`640,480`) |
| `--focus-depth M` | auto | Explicit focus distance in meters |
| `--model` | `depthpro2-b` | Depth Pro 2 size: `depthpro2-s` (97 MB), `depthpro2-b` (386 MB), `depthpro2-l` (1.3 GB), `depthpro2-h` (3.5 GB) |
| `--highlight-boost` | `0.2` | Optional SDR specular highlight bloom boost (`0.0` = strict linear) |
| `--depth-cache PATH` | off | Reuse saved Depth Pro 2 `.npz` depth across renders |
| `--max-size` | `2048` | Cap longest input edge in pixels (`0` keeps full resolution) |

## Hardware & License Notes

- On an 8 GB Apple Silicon Mac, `depthpro2-b` (default) and `depthpro2-s` fit comfortably in unified memory (~15–25 s one-time depth pass; ~2 s interactive preview render; ~4 s full-res 2048 px render).
- This repository's code is MIT-licensed ([LICENSE](LICENSE)).
- Apple Depth Pro 2 model weights are downloaded at runtime from Apple and governed by Apple's Machine Learning Research Model license (non-commercial research and academic use).
- Lens prescriptions are sourced from expired/published optical patents (US 5,161,060; US 3,874,771; US 4,396,256).
