"""Multi-element, 7-wavelength sequential optical ray tracer for camera lenses.

Implements exact 3D Snell's-law ray tracing through spherical glass surfaces
with Cauchy dispersion calibrated to each glass's (n_d, V_d), mechanical barrel
clipping (producing true cat's-eye bokeh and optical vignetting), and a 9-blade
iris diaphragm when stopped down.

Includes the exact published Carl Zeiss Planar T* 50mm f/1.4 prescription
(US Patent 3,874,771 Example 5; Contax/Yashica & ZF 7-element, 6-group formula,
EFL = 50.00 mm, BFL = 35.50 mm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import rotate as nd_rotate

from .depth import FULL_FRAME_DIAG_MM
from .tiled_psf import SpatiallyVaryingStats, render_spatially_varying_bokeh

# Fraunhofer spectral lines in micrometers
LAMBDA_D_UM = 0.58756
LAMBDA_F_UM = 0.48613
LAMBDA_C_UM = 0.65627

# 7 visible wavelengths (nm) and CIE 1931 2-deg -> linear sRGB (D65 white-balanced) weights.
# Clamped non-negative per channel and normalized so each RGB channel sums to 1.0,
# ensuring exact neutral white balance on flat surfaces while preserving realistic
# longitudinal and lateral chromatic aberration across the 7 wavelengths.
WAVELENGTHS_NM = np.array([440.0, 475.0, 510.0, 545.0, 580.0, 615.0, 655.0], dtype=np.float64)

# CIE 1931 2-deg color matching values (x_bar, y_bar, z_bar) at the 7 wavelengths above
_CIE_XYZ = np.array(
    [
        [0.3483, 0.0230, 1.7471],  # 440 nm
        [0.1421, 0.1126, 1.0419],  # 475 nm
        [0.0093, 0.5030, 0.1582],  # 510 nm
        [0.3597, 0.9803, 0.0134],  # 545 nm
        [0.9163, 0.8700, 0.0017],  # 580 nm
        [0.9384, 0.4412, 0.0002],  # 615 nm
        [0.2187, 0.0816, 0.0000],  # 655 nm
    ],
    dtype=np.float64,
)

# Standard CIE XYZ -> linear sRGB matrix
_XYZ_TO_SRGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ],
    dtype=np.float64,
)

_RAW_RGB_W = np.clip(_CIE_XYZ @ _XYZ_TO_SRGB.T, 0.0, None)
# Normalize each RGB channel across the 7 wavelengths so flat white stays D65 neutral
WAVELENGTH_RGB_WEIGHTS = _RAW_RGB_W / np.maximum(_RAW_RGB_W.sum(axis=0, keepdims=True), 1e-12)


@dataclass(frozen=True)
class LensSurface:
    """Single spherical, aspherical, or planar optical surface in a sequential prescription."""

    radius: float  # mm (math.inf for flat / aperture stop)
    thickness: float  # axial distance to next surface in mm
    nd: float  # refractive index at d-line after this surface (1.0 for air)
    vd: float  # Abbe number (0.0 for air)
    diameter: float  # clear aperture diameter in mm
    is_stop: bool = False
    conic_k: float = 0.0
    asph: tuple[float, ...] = ()  # even asphere coefficients (A4, A6, A8, ...)

    @property
    def is_aspheric(self) -> bool:
        return bool(self.asph) or abs(self.conic_k) > 1e-12

    def ior(self, wavelength_nm: float) -> float:
        """Refractive index at ``wavelength_nm`` via 2-term Cauchy dispersion."""
        if self.nd <= 1.0001 or self.vd <= 0.0:
            return 1.0
        inv_f2 = 1.0 / (LAMBDA_F_UM**2)
        inv_c2 = 1.0 / (LAMBDA_C_UM**2)
        inv_d2 = 1.0 / (LAMBDA_D_UM**2)
        b = (self.nd - 1.0) / (self.vd * (inv_f2 - inv_c2))
        a = self.nd - b * inv_d2
        lam_um = wavelength_nm / 1000.0
        return float(a + b / (lam_um * lam_um))

    def sag_and_deriv(self, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(sag(r^2), d_sag / d(r^2))`` for spherical or even-asphere surface."""
        if not math.isfinite(self.radius):
            z0 = np.zeros_like(r2)
            return z0, z0
        c = 1.0 / self.radius
        disc = np.maximum(1.0 - (1.0 + self.conic_k) * (c * c) * r2, 1e-12)
        sqrt_d = np.sqrt(disc)
        sag = (c * r2) / (1.0 + sqrt_d)
        # d(sag_conic) / d(r^2) = c / (2 * sqrt(1 - (1+k)*c^2*r^2))
        dsag_dr2 = 0.5 * c / sqrt_d

        if self.asph:
            r2_pow = r2
            for idx, coeff in enumerate(self.asph):
                power = idx + 2  # A4 -> r^4 = (r^2)^2, A6 -> (r^2)^3, A8 -> (r^2)^4
                r2_pow_next = r2_pow * r2
                sag = sag + coeff * r2_pow_next
                dsag_dr2 = dsag_dr2 + coeff * power * r2_pow
                r2_pow = r2_pow_next
        return sag, dsag_dr2


@dataclass
class LensPrescription:
    """Complete sequential lens prescription with precomputed surface vertices."""

    key: str
    name: str
    short_name: str
    subtitle: str
    efl_nominal_mm: float
    f_stop_min: float
    bfl_inf_mm: float
    surfaces: tuple[LensSurface, ...]
    n_blades: int = 9

    def surface_z(self) -> np.ndarray:
        zs = [0.0]
        for s in self.surfaces[:-1]:
            zs.append(zs[-1] + s.thickness)
        return np.array(zs, dtype=np.float64)

    def stop_index(self) -> int:
        for i, s in enumerate(self.surfaces):
            if s.is_stop:
                return i
        raise ValueError(f"Lens '{self.name}' has no aperture stop surface.")


# 1. Leica Summilux-M 35mm f/1.4 ASPH v1 (US Patent 5,161,060 Example 1)
#    9 elements in 5 groups with 2 aspherical surfaces (S4, S13), EFL = 35.0 mm, BFL = 19.63 mm.
LEICA_SUMMILUX_35_F14 = LensPrescription(
    key="summilux-35",
    name="Leica Summilux-M 35mm f/1.4 ASPH",
    short_name="SUMMILUX 35",
    subtitle="35MM · ASPH",
    efl_nominal_mm=35.0,
    f_stop_min=1.4,
    bfl_inf_mm=19.63,
    n_blades=9,
    surfaces=(
        LensSurface(radius=-110.114, thickness=2.01, nd=1.503, vd=56.1, diameter=34.45),
        LensSurface(radius=24.920, thickness=7.40, nd=1.820, vd=45.1, diameter=34.45),
        LensSurface(radius=-305.000, thickness=0.10, nd=1.0, vd=0.0, diameter=34.45),
        LensSurface(
            radius=28.346,
            thickness=6.07,
            nd=1.820,
            vd=45.1,
            diameter=24.12,
            asph=(-1.01662e-5, -3.85859e-8, -5.57379e-12),
        ),
        LensSurface(radius=-57.560, thickness=1.61, nd=1.694, vd=31.0, diameter=24.12),
        LensSurface(radius=16.624, thickness=4.34, nd=1.0, vd=0.0, diameter=19.61),
        LensSurface(
            radius=math.inf,
            thickness=1.66,
            nd=1.0,
            vd=0.0,
            diameter=19.521,
            is_stop=True,
        ),
        LensSurface(radius=-197.204, thickness=6.07, nd=1.792, vd=47.2, diameter=19.64),
        LensSurface(radius=-38.628, thickness=1.50, nd=1.0, vd=0.0, diameter=19.64),
        LensSurface(radius=-21.142, thickness=1.72, nd=1.652, vd=33.6, diameter=21.82),
        LensSurface(radius=101.985, thickness=5.86, nd=1.820, vd=45.1, diameter=21.82),
        LensSurface(radius=-21.905, thickness=0.11, nd=1.0, vd=0.0, diameter=21.82),
        LensSurface(
            radius=60.026,
            thickness=5.94,
            nd=1.820,
            vd=45.1,
            diameter=26.16,
            asph=(-5.31166e-6, -6.51374e-9, 3.61001e-11),
        ),
        LensSurface(radius=-31.325, thickness=2.05, nd=1.624, vd=36.1, diameter=26.16),
        LensSurface(radius=31.325, thickness=19.63, nd=1.0, vd=0.0, diameter=26.16),
    ),
)

# 2. Carl Zeiss Planar T* 50mm f/1.4 (US Patent 3,874,771 Example 5 / Contax C/Y & ZF)
#    7 elements in 6 groups, EFL = 50.00 mm, BFL = 35.50 mm, Full-Frame 43.2 mm image circle.
ZEISS_PLANAR_50_F14 = LensPrescription(
    key="planar-50",
    name="Carl Zeiss Planar T* 50mm f/1.4",
    short_name="PLANAR 50",
    subtitle="50MM · T*",
    efl_nominal_mm=50.0,
    f_stop_min=1.4,
    bfl_inf_mm=35.4965,
    n_blades=9,
    surfaces=(
        LensSurface(radius=44.4520, thickness=5.09105, nd=1.71700, vd=47.99, diameter=37.50),
        LensSurface(radius=288.6605, thickness=0.05885, nd=1.0, vd=0.0, diameter=37.50),
        LensSurface(radius=21.8035, thickness=4.85565, nd=1.78831, vd=47.37, diameter=32.71),
        LensSurface(radius=34.0620, thickness=1.58910, nd=1.0, vd=0.0, diameter=32.71),
        LensSurface(radius=47.0860, thickness=1.18695, nd=1.68893, vd=31.17, diameter=31.19),
        LensSurface(radius=15.3240, thickness=7.136325, nd=1.0, vd=0.0, diameter=24.88),
        LensSurface(
            radius=math.inf,
            thickness=7.136325,
            nd=1.0,
            vd=0.0,
            diameter=24.289,
            is_stop=True,
        ),
        LensSurface(radius=-17.3185, thickness=1.14770, nd=1.72830, vd=28.68, diameter=25.20),
        LensSurface(radius=374.0215, thickness=5.14990, nd=1.78831, vd=47.37, diameter=30.35),
        LensSurface(radius=-30.3570, thickness=0.28445, nd=1.0, vd=0.0, diameter=30.35),
        LensSurface(radius=-87.4260, thickness=4.38480, nd=1.78831, vd=47.37, diameter=31.61),
        LensSurface(radius=-28.2500, thickness=0.12750, nd=1.0, vd=0.0, diameter=31.61),
        LensSurface(radius=164.6795, thickness=2.83490, nd=1.74400, vd=44.77, diameter=30.57),
        LensSurface(radius=-130.8080, thickness=35.4965, nd=1.0, vd=0.0, diameter=30.57),
    ),
)

# 3. Nikon AI Nikkor 85mm f/1.4S (US Patent 4,396,256 Example 1)
#    7 elements in 5 groups classic double-Gauss portrait lens, EFL = 85.00 mm, BFL = 42.63 mm.
NIKKOR_85_F14 = LensPrescription(
    key="nikkor-85",
    name="Nikon AI Nikkor 85mm f/1.4S",
    short_name="NIKKOR 85",
    subtitle="85MM · f/1.4S",
    efl_nominal_mm=85.0,
    f_stop_min=1.4,
    bfl_inf_mm=42.6275,
    n_blades=9,
    surfaces=(
        LensSurface(radius=66.4360, thickness=7.4970, nd=1.77279, vd=49.4, diameter=60.79),
        LensSurface(radius=346.5960, thickness=1.4960, nd=1.0, vd=0.0, diameter=60.79),
        LensSurface(radius=37.1280, thickness=9.6985, nd=1.69680, vd=55.6, diameter=52.91),
        LensSurface(radius=96.5005, thickness=1.4960, nd=1.0, vd=0.0, diameter=51.06),
        LensSurface(radius=167.2800, thickness=6.5025, nd=1.78470, vd=26.1, diameter=51.06),
        LensSurface(radius=-120.0030, thickness=2.7965, nd=1.75520, vd=27.5, diameter=51.06),
        LensSurface(radius=23.6385, thickness=11.7990, nd=1.0, vd=0.0, diameter=36.26),
        LensSurface(
            radius=math.inf,
            thickness=7.7000,
            nd=1.0,
            vd=0.0,
            diameter=34.244,
            is_stop=True,
        ),
        LensSurface(radius=-31.4075, thickness=1.4960, nd=1.58144, vd=40.8, diameter=35.14),
        LensSurface(radius=79.8065, thickness=8.7040, nd=1.74443, vd=49.4, diameter=38.80),
        LensSurface(radius=-39.8055, thickness=0.3995, nd=1.0, vd=0.0, diameter=38.80),
        LensSurface(radius=106.0035, thickness=4.8025, nd=1.74443, vd=49.4, diameter=34.04),
        LensSurface(radius=-322.4050, thickness=42.6275, nd=1.0, vd=0.0, diameter=32.90),
    ),
)

LENS_PRESETS: dict[str, LensPrescription] = {
    "summilux-35": LEICA_SUMMILUX_35_F14,
    "planar-50": ZEISS_PLANAR_50_F14,
    "nikkor-85": NIKKOR_85_F14,
}


def _inside_iris(
    px: np.ndarray,
    py: np.ndarray,
    stop_radius: float,
    f_stop: float,
    f_stop_min: float,
    n_blades: int,
) -> np.ndarray:
    """Test whether rays at the stop plane pass through the (possibly polygonal) iris."""
    r = np.hypot(px, py)
    if f_stop <= f_stop_min + 0.08:
        return r <= stop_radius

    stop_factor = min(1.0, max(0.0, (f_stop - f_stop_min) / 1.4))
    roundness = 1.0 - 0.78 * stop_factor
    sector = 2.0 * math.pi / n_blades
    ang = np.arctan2(py, px)
    a = ((ang + 0.5 * sector) % sector) - 0.5 * sector
    poly_r = math.cos(0.5 * sector) / np.maximum(np.cos(a), 1e-6)
    bound = stop_radius * ((1.0 - roundness) * poly_r + roundness)
    return r <= bound


class LensRayTracer:
    """Vectorized 3D sequential polychromatic ray tracer for a ``LensPrescription``."""

    def __init__(self, prescription: LensPrescription):
        self.lens = prescription
        self.zs = prescription.surface_z()
        self.z_last = float(self.zs[-1])
        self.stop_idx = prescription.stop_index()
        self.stop_max_radius = 0.5 * prescription.surfaces[self.stop_idx].diameter

        # Precompute refractive indices for all 7 wavelengths + d-line
        self.iors_7 = np.array(
            [[s.ior(lam) for s in prescription.surfaces] for lam in WAVELENGTHS_NM],
            dtype=np.float64,
        )  # (7, M)
        self.iors_d = np.array(
            [s.ior(LAMBDA_D_UM * 1000.0) for s in prescription.surfaces],
            dtype=np.float64,
        )

        # Compute exact paraxial EFL, BFL, entrance pupil position and diameter
        self.efl_mm, self.bfl_mm, self.z_ep_mm, self.ep_radius_fmin_mm = self._paraxial_analysis()

    def _paraxial_analysis(self) -> tuple[float, float, float, float]:
        """Trace paraxial rays at d-line to determine exact EFL, BFL, and entrance pupil."""
        # 1. Marginal ray parallel to axis at y = 0.01 mm
        y = 0.01
        u = 0.0
        n_prev = 1.0
        for i, s in enumerate(self.lens.surfaces):
            n_next = self.iors_d[i]
            if math.isfinite(s.radius):
                phi = (n_next - n_prev) / s.radius
                u = (n_prev * u - y * phi) / n_next
            if i < len(self.lens.surfaces) - 1:
                y = y + u * s.thickness
            n_prev = n_next
        efl = -0.01 / u
        bfl = -y / u

        # 2. Trace backward from stop center through front group to find exact entrance pupil
        # Forward trace two rays from z=0 to find which z_ep aims through (0, 0) at stop
        def _stop_y(y0: float, u0: float) -> float:
            yy, uu, npv = y0, u0, 1.0
            for i in range(self.stop_idx):
                s = self.lens.surfaces[i]
                nnx = self.iors_d[i]
                if math.isfinite(s.radius):
                    phi = (nnx - npv) / s.radius
                    uu = (npv * uu - yy * phi) / nnx
                yy = yy + uu * s.thickness
                npv = nnx
            return yy

        # Linearity: stop_y(y0, u0) = A * y0 + B * u0
        A = _stop_y(1.0, 0.0)
        B = _stop_y(0.0, 1.0)
        # Ray crossing z_ep at y=0 has y0 = -z_ep * u0 -> A*(-z_ep) + B = 0 => z_ep = B / A
        z_ep = B / A
        # Entrance pupil radius at f_stop_min (axial ray with u0=0 hitting stop edge: A * r_ep = r_stop)
        ep_r = self.stop_max_radius / abs(A)
        return float(efl), float(bfl), float(z_ep), float(ep_r)

    def trace_rays(
        self,
        ox: np.ndarray,
        oy: np.ndarray,
        oz: np.ndarray,
        dx: np.ndarray,
        dy: np.ndarray,
        dz: np.ndarray,
        iors: np.ndarray,
        f_stop: float,
        z_sensor: float,
        record_paths: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]] | None]:
        """Trace a batch of 3D rays sequentially through all lens surfaces to ``z_sensor``."""
        ox = ox.astype(np.float64, copy=True)
        oy = oy.astype(np.float64, copy=True)
        oz = oz.astype(np.float64, copy=True)
        dx = dx.astype(np.float64, copy=True)
        dy = dy.astype(np.float64, copy=True)
        dz = dz.astype(np.float64, copy=True)

        valid = np.ones(ox.shape[0], dtype=bool)
        n_prev = 1.0
        stop_r = self.stop_max_radius * (self.lens.f_stop_min / max(f_stop, self.lens.f_stop_min))

        paths: list[tuple[np.ndarray, np.ndarray]] | None = [] if record_paths else None
        if paths is not None:
            paths.append((oz.copy(), oy.copy()))

        for idx, s in enumerate(self.lens.surfaces):
            z_v = self.zs[idx]
            r_curv = s.radius
            semi_d = 0.5 * s.diameter
            n_next = float(iors[idx])

            if not math.isfinite(r_curv):
                # Planar surface / aperture stop
                t = (z_v - oz) / np.where(np.abs(dz) > 1e-12, dz, 1e-12)
                px = ox + t * dx
                py = oy + t * dy
                pz = np.full_like(oz, z_v)
                if s.is_stop:
                    valid &= _inside_iris(
                        px, py, stop_r, f_stop, self.lens.f_stop_min, self.lens.n_blades
                    )
                else:
                    valid &= (px * px + py * py) <= semi_d * semi_d
                ox, oy, oz = px, py, pz
                if paths is not None:
                    paths.append((oz.copy(), oy.copy()))
                continue

            # Spherical base intersection: center at (0, 0, z_v + r_curv)
            cz = z_v + r_curv
            mx = ox
            my = oy
            mz = oz - cz
            b = mx * dx + my * dy + mz * dz
            c = mx * mx + my * my + mz * mz - r_curv * r_curv
            disc = b * b - c
            hit = disc >= 0.0
            valid &= hit
            sqrt_d = np.sqrt(np.maximum(disc, 0.0))
            t = -b - sqrt_d if r_curv > 0.0 else -b + sqrt_d

            if s.is_aspheric:
                # 5 iterations of vectorized Newton-Raphson for exact even-asphere intersection
                for _ in range(5):
                    px_i = ox + t * dx
                    py_i = oy + t * dy
                    pz_i = oz + t * dz
                    r2_i = px_i * px_i + py_i * py_i
                    sag_i, dsag_dr2_i = s.sag_and_deriv(r2_i)
                    f_val = (pz_i - z_v) - sag_i
                    # dF/dt = dz - 2 * dsag/d(r^2) * (px*dx + py*dy)
                    df_dt = dz - 2.0 * dsag_dr2_i * (px_i * dx + py_i * dy)
                    step = f_val / np.where(np.abs(df_dt) > 1e-12, df_dt, 1.0)
                    t = np.where(valid, t - step, t)

                px = ox + t * dx
                py = oy + t * dy
                pz = oz + t * dz
                r2_f = px * px + py * py
                _, dsag_dr2 = s.sag_and_deriv(r2_f)
                # Surface normal pointing against incoming ray (toward -z):
                # F = (z - z_v) - sag(r^2) = 0 -> -grad(F) = (2*px*dsag_dr2, 2*py*dsag_dr2, -1)
                nx = 2.0 * px * dsag_dr2
                ny = 2.0 * py * dsag_dr2
                nz = np.full_like(pz, -1.0)
                n_inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
                nx, ny, nz = nx * n_inv, ny * n_inv, nz * n_inv
            else:
                px = ox + t * dx
                py = oy + t * dy
                pz = oz + t * dz
                # Unit surface normal pointing against incoming ray (toward -z)
                inv_r = 1.0 / r_curv
                nx = px * inv_r
                ny = py * inv_r
                nz = (pz - cz) * inv_r

            # Clear mechanical aperture clipping
            valid &= (px * px + py * py) <= semi_d * semi_d

            # Exact 3D vector Snell's law
            eta = n_prev / n_next
            cos1 = -(dx * nx + dy * ny + dz * nz)
            # Guard normal orientation
            flip = cos1 < 0.0
            if np.any(flip):
                nx = np.where(flip, -nx, nx)
                ny = np.where(flip, -ny, ny)
                nz = np.where(flip, -nz, nz)
                cos1 = np.abs(cos1)

            sin2_t = (eta * eta) * np.maximum(0.0, 1.0 - cos1 * cos1)
            valid &= sin2_t < 0.999999
            cos2 = np.sqrt(np.maximum(0.0, 1.0 - sin2_t))
            k = eta * cos1 - cos2

            ndx = eta * dx + k * nx
            ndy = eta * dy + k * ny
            ndz = eta * dz + k * nz
            inv_len = 1.0 / np.maximum(np.sqrt(ndx * ndx + ndy * ndy + ndz * ndz), 1e-12)

            ox, oy, oz = px, py, pz
            dx, dy, dz = ndx * inv_len, ndy * inv_len, ndz * inv_len
            n_prev = n_next

            if paths is not None:
                paths.append((oz.copy(), oy.copy()))

        # Propagate surviving rays to sensor plane z = z_sensor
        valid &= dz > 1e-6
        t_img = (z_sensor - oz) / np.where(dz > 1e-6, dz, 1.0)
        sx = ox + t_img * dx
        sy = oy + t_img * dy

        if paths is not None:
            paths.append((np.full_like(oz, z_sensor), sy.copy()))

        return sx, sy, valid, paths

    def _pupil_grid(self, n_rays: int) -> tuple[np.ndarray, np.ndarray]:
        """Golden-angle Fibonacci disc sampling over unit circle for low-noise PSFs."""
        idx = np.arange(n_rays, dtype=np.float64) + 0.5
        r = np.sqrt(idx / n_rays)
        theta = idx * (2.0 * math.pi / (1.618033988749895**2))
        return r * np.cos(theta), r * np.sin(theta)

    def _spawn_rays_from_object(
        self,
        z_obj_mm: float,
        field_h_mm: float,
        f_stop: float,
        px_unit: np.ndarray,
        py_unit: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Launch rays from an object point (or parallel bundle if z_obj is infinite) toward the EP."""
        # Pupil sampling radius scaled to current f-stop (with 25% margin for off-axis pupil shift)
        ep_scale = self.lens.f_stop_min / max(f_stop, self.lens.f_stop_min)
        sample_r = self.ep_radius_fmin_mm * min(1.15, ep_scale * 1.25)

        ex = px_unit * sample_r
        ey = py_unit * sample_r
        ez = np.full_like(ex, self.z_ep_mm)

        # Chief ray angle for image height field_h_mm
        tan_a = field_h_mm / self.efl_mm

        if not math.isfinite(z_obj_mm) or abs(z_obj_mm) > 5e6:
            # Object at infinity: collimated bundle arriving at angle -tan_a in y
            # (negative object y maps to positive sensor y due to lens inversion)
            z_start = -5.0
            dy_val = tan_a / math.hypot(1.0, tan_a)
            dz_val = 1.0 / math.hypot(1.0, tan_a)
            # Shift start point so ray passes through (ex, ey, z_ep)
            dt = (self.z_ep_mm - z_start) / dz_val
            ox = ex.copy()
            oy = ey - dy_val * dt
            oz = np.full_like(ex, z_start)
            dx = np.zeros_like(ex)
            dy = np.full_like(ex, dy_val)
            dz = np.full_like(ex, dz_val)
            return ox, oy, oz, dx, dy, dz

        # Finite object distance z_obj_mm (< 0, in front of front vertex)
        dist_ep = self.z_ep_mm - z_obj_mm
        # Object y below axis maps to +field_h_mm above axis on sensor
        y_obj = -dist_ep * tan_a
        ox = np.zeros_like(ex)
        oy = np.full_like(ex, y_obj)
        oz = np.full_like(ex, z_obj_mm)

        vx = ex - ox
        vy = ey - oy
        vz = ez - oz
        inv_l = 1.0 / np.sqrt(vx * vx + vy * vy + vz * vz)
        return ox, oy, oz, vx * inv_l, vy * inv_l, vz * inv_l

    def find_best_focus_z(self, focus_dist_m: float, f_stop: float) -> float:
        """Find exact sensor z (mm) minimizing on-axis RMS spot radius at d-line.

        Automatically captures real Planar focus shift with aperture stopping down.
        """
        z_obj_mm = -focus_dist_m * 1000.0 if math.isfinite(focus_dist_m) else -math.inf
        px_u, py_u = self._pupil_grid(1024)
        ox, oy, oz, dx, dy, dz = self._spawn_rays_from_object(z_obj_mm, 0.0, f_stop, px_u, py_u)

        # Thin-lens initial bracket around infinity BFL + efl^2 / (dist - efl)
        z_inf = self.z_last + self.bfl_mm
        if math.isfinite(z_obj_mm):
            dist_mm = max(abs(z_obj_mm) + self.z_ep_mm, self.efl_mm * 1.15)
            shift_est = (self.efl_mm * self.efl_mm) / max(dist_mm - self.efl_mm, 10.0)
        else:
            shift_est = 0.0

        z_center = z_inf + shift_est

        # Trace once to sensor plane z_center to get exact ray exit directions (linear propagation!)
        # Actually, calling trace_rays at z_center and z_center + 1.0 gives exact linear exit rays!
        sx0, sy0, v0, _ = self.trace_rays(ox, oy, oz, dx, dy, dz, self.iors_d, f_stop, z_center)
        sx1, sy1, v1, _ = self.trace_rays(ox, oy, oz, dx, dy, dz, self.iors_d, f_stop, z_center + 1.0)
        ok = v0 & v1
        if not np.any(ok):
            return z_center

        # Linear least-squares best-focus plane: minimize sum((x0 + dt * vx)^2 + (y0 + dt * vy)^2)
        x0, y0 = sx0[ok], sy0[ok]
        vx, vy = sx1[ok] - x0, sy1[ok] - y0
        denom = float(np.sum(vx * vx + vy * vy))
        if denom < 1e-12:
            return z_center
        dt_opt = -float(np.sum(x0 * vx + y0 * vy)) / denom
        return float(z_center + dt_opt)

    def trace_polychromatic_psf(
        self,
        z_obj_m: float,
        field_h_norm: float,
        f_stop: float,
        z_sensor_mm: float,
        pixel_pitch_mm: float,
        n_rays_per_wl: int = 8000,
        max_kernel_radius_px: int = 48,
    ) -> tuple[np.ndarray, float, float]:
        """Ray-trace a 7-wavelength polychromatic PSF onto a pixel grid.

        Returns:
            ``(psf_rgb, rel_transmission, rms_radius_px)`` where ``psf_rgb`` has
            shape ``(3, K, K)`` (each channel normalized to sum to 1.0),
            ``rel_transmission`` is the fraction of launched pupil rays that
            survived (for measuring optical vignetting), and ``rms_radius_px`` is
            the weighted RMS blur radius in pixels.
        """
        z_obj_mm = -z_obj_m * 1000.0 if (math.isfinite(z_obj_m) and z_obj_m < 1e4) else -math.inf
        field_h_mm = field_h_norm * (0.5 * FULL_FRAME_DIAG_MM)

        px_u, py_u = self._pupil_grid(n_rays_per_wl)
        ox, oy, oz, dx, dy, dz = self._spawn_rays_from_object(
            z_obj_mm, field_h_mm, f_stop, px_u, py_u
        )

        # Trace all 7 wavelengths
        hits_x: list[np.ndarray] = []
        hits_y: list[np.ndarray] = []
        total_valid = 0

        for w_idx in range(len(WAVELENGTHS_NM)):
            sx, sy, valid, _ = self.trace_rays(
                ox, oy, oz, dx, dy, dz, self.iors_7[w_idx], f_stop, z_sensor_mm
            )
            hits_x.append(sx[valid])
            hits_y.append(sy[valid])
            total_valid += int(valid.sum())

        rel_transmission = total_valid / float(len(WAVELENGTHS_NM) * n_rays_per_wl)
        if total_valid < 10:
            delta = np.ones((3, 1, 1), dtype=np.float32)
            return delta, rel_transmission, 0.0

        # Center PSF at the green (545 nm) centroid so distortion/shift is removed while
        # exact red/green/blue lateral chromatic offsets remain intact!
        ref_idx = 3  # 545 nm (green peak)
        if hits_y[ref_idx].size > 0:
            cy_ref = float(np.mean(hits_y[ref_idx]))
            cx_ref = float(np.mean(hits_x[ref_idx]))
        else:
            all_y = np.concatenate([h for h in hits_y if h.size > 0])
            all_x = np.concatenate([h for h in hits_x if h.size > 0])
            cy_ref = float(np.mean(all_y))
            cx_ref = float(np.mean(all_x))

        # Convert ray hit offsets to pixels (note: sensor +y corresponds to radial +u direction;
        # orient PSF so radial direction is +x (columns) to match theta=0 convention!)
        all_u = []
        all_v = []
        for w_idx in range(len(WAVELENGTHS_NM)):
            # Map radial (sy - cy_ref) -> +u (x axis of PSF), tangential (sx - cx_ref) -> v (y axis)
            u_px = (hits_y[w_idx] - cy_ref) / pixel_pitch_mm
            v_px = (hits_x[w_idx] - cx_ref) / pixel_pitch_mm
            all_u.append(u_px)
            all_v.append(v_px)

        cat_u = np.concatenate([u for u in all_u if u.size > 0])
        cat_v = np.concatenate([v for v in all_v if v.size > 0])
        radii = np.hypot(cat_u, cat_v)
        rms_px = float(np.sqrt(np.mean(radii * radii)))
        p995_px = float(np.percentile(radii, 99.5))

        half = min(max_kernel_radius_px, max(1, int(math.ceil(p995_px)) + 1))
        if p995_px < 0.30:
            return np.ones((3, 1, 1), dtype=np.float32), rel_transmission, rms_px

        K = 2 * half + 1
        psf = np.zeros((3, K, K), dtype=np.float64)

        # Bilinear splatting onto (K, K) grid for smooth, low-noise subpixel kernels
        for w_idx in range(len(WAVELENGTHS_NM)):
            u = all_u[w_idx] + half
            v = all_v[w_idx] + half
            in_bounds = (u >= 0.0) & (u < K - 1.0) & (v >= 0.0) & (v < K - 1.0)
            if not np.any(in_bounds):
                continue
            u = u[in_bounds]
            v = v[in_bounds]
            ui = np.floor(u).astype(np.int32)
            vi = np.floor(v).astype(np.int32)
            fu = u - ui
            fv = v - vi

            w00 = (1.0 - fu) * (1.0 - fv)
            w10 = fu * (1.0 - fv)
            w01 = (1.0 - fu) * fv
            w11 = fu * fv

            # Accumulate scalar 2D histogram for this wavelength, then weight by RGB
            hist = np.zeros((K, K), dtype=np.float64)
            np.add.at(hist, (vi, ui), w00)
            np.add.at(hist, (vi, ui + 1), w10)
            np.add.at(hist, (vi + 1, ui), w01)
            np.add.at(hist, (vi + 1, ui + 1), w11)

            rgb_w = WAVELENGTH_RGB_WEIGHTS[w_idx]
            psf[0] += hist * rgb_w[0]
            psf[1] += hist * rgb_w[1]
            psf[2] += hist * rgb_w[2]

        # Normalize each RGB channel independently to unit sum
        for c in range(3):
            s = float(psf[c].sum())
            if s > 1e-12:
                psf[c] /= s
            else:
                psf[c, half, half] = 1.0

        return psf.astype(np.float32), rel_transmission, rms_px


def _pad_psf_to(psf: np.ndarray, target_k: int) -> np.ndarray:
    k = psf.shape[-1]
    if k == target_k:
        return psf
    if k > target_k:
        off = (k - target_k) // 2
        return psf[:, off : off + target_k, off : off + target_k]
    pad = (target_k - k) // 2
    out = np.zeros((3, target_k, target_k), dtype=np.float32)
    out[:, pad : pad + k, pad : pad + k] = psf
    return out


def _rotate_psf(psf_rgb: np.ndarray, theta_rad: float) -> np.ndarray:
    """Rotate a radial ``(3, K, K)`` PSF from +x to azimuthal angle ``theta_rad``."""
    if psf_rgb.shape[-1] <= 1 or abs(theta_rad) < 1e-3:
        return psf_rgb
    # In image coords (+x right, +y down), rotating (+1, 0) -> (cos(theta), sin(theta))
    # corresponds to ndimage.rotate(..., angle=-degrees(theta)).
    deg = -math.degrees(theta_rad)
    out = np.empty_like(psf_rgb)
    for c in range(3):
        rot = nd_rotate(psf_rgb[c], angle=deg, reshape=False, order=1, mode="constant", cval=0.0)
        rot = np.maximum(rot, 0.0)
        s = float(rot.sum())
        if s > 1e-8:
            rot /= s
        else:
            half = rot.shape[0] // 2
            rot[half, half] = 1.0
        out[c] = rot
    return out


def render_raytraced_lens(
    image_rgb: np.ndarray,
    inv_depth: np.ndarray,
    focus_depth_m: float,
    native_f35_mm: float,
    f_stop: float = 2.8,
    lens_name: str = "planar-50",
    distance_mode: str = "equiv-mag",
    num_layers: int = 12,
    highlight_boost: float = 0.25,
    apply_vignetting: bool = True,
    n_rays_per_wl: int = 7000,
) -> tuple[np.ndarray, SpatiallyVaryingStats]:
    """Render Direction B: real 7-wavelength ray-traced lens simulation along Depth Pro 2 depth.

    Args:
        image_rgb: Input uint8 RGB image ``(H, W, 3)``.
        inv_depth: Inverse metric depth ``1 / z`` in ``1 / meters`` (0 for sky).
        focus_depth_m: Focus distance in meters (in native capture coordinates).
        native_f35_mm: Capture 35mm-equivalent focal length in mm.
        f_stop: Simulated aperture f-number (e.g. 1.4, 2.0, 2.8, 4.0).
        lens_name: Lens prescription preset (currently ``'planar-50'``).
        distance_mode: ``'equiv-mag'`` scales object distances by ``efl / native_f35``
            so depth of field matches the photo's framing (like @1umsensor's UI);
            ``'real-dist'`` uses raw metric depths directly on the 50 mm lens.
        num_layers: Number of depth layers to ray-trace and composite.
        highlight_boost: Optional SDR specular highlight bloom boost.
        apply_vignetting: Apply measured ray-traced optical vignetting curve.
        n_rays_per_wl: Number of rays per wavelength per PSF (x 7 wavelengths).

    Returns:
        ``(output_rgb_uint8, SpatiallyVaryingStats)``.
    """
    if lens_name not in LENS_PRESETS:
        raise ValueError(f"Unknown lens '{lens_name}'. Choose from: {', '.join(LENS_PRESETS)}.")

    H, W = image_rgb.shape[:2]
    tracer = LensRayTracer(LENS_PRESETS[lens_name])
    pixel_pitch_mm = FULL_FRAME_DIAG_MM / math.hypot(W, H)

    # Distance mapping: Equiv. Mag vs Real Dist
    if distance_mode == "equiv-mag":
        dist_scale = tracer.efl_mm / max(native_f35_mm, 14.0)
    elif distance_mode == "real-dist":
        dist_scale = 1.0
    else:
        raise ValueError(f"Unknown distance_mode '{distance_mode}'. Use 'equiv-mag' or 'real-dist'.")

    mapped_focus_m = max(0.35, focus_depth_m * dist_scale)
    mapped_inv_depth = inv_depth / max(dist_scale, 1e-4)

    # Find exact best-focus sensor position for this focus distance and aperture
    z_sensor_mm = tracer.find_best_focus_z(mapped_focus_m, f_stop)

    # Compute paraxial signed CoC map (in pixels) ONLY to partition depth layers smoothly
    # and drive tent weights; actual PSF shape, size, aberrations, and LoCA come 100% from ray tracing!
    f_m = tracer.efl_mm / 1000.0
    f_px = tracer.efl_mm / pixel_pitch_mm
    coc_scale = 0.5 * (f_m * f_px) / (f_stop * max(mapped_focus_m - f_m, 0.08))
    signed_coc = (coc_scale * (1.0 - mapped_focus_m * mapped_inv_depth)).astype(np.float32)
    signed_coc = np.clip(signed_coc, -48.0, 48.0)

    # Build back-to-front layer centers in signed CoC space
    from .bokeh import _build_layer_centers

    centers, _, _ = _build_layer_centers(signed_coc, num_layers=num_layers)

    # Convert each layer's signed CoC center back to its exact mapped metric object distance z_l
    layer_depths_m: list[float] = []
    for c in centers:
        # c = coc_scale * (1 - mapped_focus_m / z_l)  =>  1/z_l = (1 - c/coc_scale) / mapped_focus_m
        inv_d = (1.0 - c / max(coc_scale, 1e-6)) / mapped_focus_m
        if inv_d <= 1e-4:
            layer_depths_m.append(math.inf)
        else:
            layer_depths_m.append(max(0.28, 1.0 / inv_d))

    # Precompute 7-wavelength ray-traced PSF bank across 5 radial field heights
    field_heights = np.array([0.0, 0.35, 0.65, 0.85, 1.00], dtype=np.float64)
    psf_bank: list[list[np.ndarray]] = []
    focus_transmissions = np.ones(len(field_heights), dtype=np.float64)

    # Identify the in-focus layer index (center == 0.0)
    focus_layer_idx = int(np.argmin([abs(c) for c in centers]))

    for li, (c, z_m) in enumerate(zip(centers, layer_depths_m)):
        row: list[np.ndarray] = []
        for hi, fh in enumerate(field_heights):
            psf, trans, rms_px = tracer.trace_polychromatic_psf(
                z_obj_m=z_m,
                field_h_norm=float(fh),
                f_stop=f_stop,
                z_sensor_mm=z_sensor_mm,
                pixel_pitch_mm=pixel_pitch_mm,
                n_rays_per_wl=n_rays_per_wl,
                max_kernel_radius_px=48,
            )
            if li == focus_layer_idx:
                focus_transmissions[hi] = trans
                # Keep on-axis in-focus crisp; retain subtle off-axis optical character only if >0.6px
                if rms_px < 0.65:
                    psf = np.ones((3, 1, 1), dtype=np.float32)
            row.append(psf)
        psf_bank.append(row)

    # Normalize ray-traced optical vignetting curve relative to on-axis transmission
    t0 = max(float(focus_transmissions[0]), 1e-6)
    rel_vig = np.clip(focus_transmissions / t0, 0.35, 1.0)
    # Apply gentle optical vignetting (blend ray-traced mechanical transmission + cos^3 natural falloff)
    half_diag_mm = 0.5 * FULL_FRAME_DIAG_MM
    cos_falloff = (1.0 / np.sqrt(1.0 + (0.45 * field_heights * half_diag_mm / tracer.efl_mm) ** 2)) ** 3.0
    vig_samples = np.clip(rel_vig * cos_falloff, 0.35, 1.0)

    def vig_fn(h_arr: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(h_arr, 0.0, 1.0), field_heights, vig_samples)

    # Cache rotated/interpolated PSFs per (layer_idx, h_bin, angle_bin)
    rot_cache: dict[tuple[int, int, int], np.ndarray | None] = {}

    def provider(layer_idx: int, center_r: float, field_h: float, theta_rad: float) -> np.ndarray | None:
        h_bin = int(round(field_h * 10.0))
        a_bin = int(round(theta_rad * 18.0 / math.pi)) % 36 if h_bin > 0 else 0
        key = (layer_idx, h_bin, a_bin)
        if key in rot_cache:
            return rot_cache[key]

        fh = h_bin / 10.0
        # Interpolate between two adjacent pre-traced field heights
        hi_right = int(np.searchsorted(field_heights, fh))
        hi_right = min(len(field_heights) - 1, max(1, hi_right))
        hi_left = hi_right - 1
        span = max(field_heights[hi_right] - field_heights[hi_left], 1e-6)
        t = float(np.clip((fh - field_heights[hi_left]) / span, 0.0, 1.0))

        p_lo = psf_bank[layer_idx][hi_left]
        p_hi = psf_bank[layer_idx][hi_right]
        k_max = max(p_lo.shape[-1], p_hi.shape[-1])
        if k_max <= 1:
            rot_cache[key] = None
            return None

        blended = (1.0 - t) * _pad_psf_to(p_lo, k_max) + t * _pad_psf_to(p_hi, k_max)
        for c_ch in range(3):
            s = float(blended[c_ch].sum())
            if s > 1e-8:
                blended[c_ch] /= s
        rotated = _rotate_psf(blended, a_bin * math.pi / 18.0)
        rot_cache[key] = rotated
        return rotated

    return render_spatially_varying_bokeh(
        image_rgb=image_rgb,
        signed_coc=signed_coc,
        psf_provider=provider,
        highlight_boost=highlight_boost,
        vignetting_fn=vig_fn if apply_vignetting else None,
        layer_centers_override=centers,
    )


def render_lens_diagram_png(lens_name: str = "planar-50", out_path: str | None = None) -> bytes:
    """Render a cross-section raytrace diagram of the lens prescription as PNG bytes."""
    import io
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tracer = LensRayTracer(LENS_PRESETS[lens_name])
    zs = tracer.zs
    z_inf = tracer.z_last + tracer.bfl_mm

    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=150)
    fig.patch.set_facecolor("#111318")
    ax.set_facecolor("#111318")

    for i, s in enumerate(tracer.lens.surfaces):
        r_semi = 0.5 * s.diameter
        if s.is_stop:
            ax.plot([zs[i], zs[i]], [r_semi, r_semi + 6], color="#e04f4f", lw=2.5)
            ax.plot([zs[i], zs[i]], [-r_semi, -r_semi - 6], color="#e04f4f", lw=2.5)
            continue
        ys = np.linspace(-r_semi, r_semi, 120)
        sag, _ = s.sag_and_deriv(ys * ys)
        xs = zs[i] + sag
        col = "#ffd166" if s.is_aspheric else "#8ecae6"
        ax.plot(xs, ys, color=col, lw=1.5 if s.is_aspheric else 1.3)
        if s.nd > 1.01 and i + 1 < len(tracer.lens.surfaces):
            s2 = tracer.lens.surfaces[i + 1]
            rm = min(r_semi, 0.5 * s2.diameter)
            sag1, _ = s.sag_and_deriv(np.array([rm * rm]))
            sag2, _ = s2.sag_and_deriv(np.array([rm * rm]))
            ax.plot([zs[i] + sag1[0], zs[i + 1] + sag2[0]], [rm, rm], color="#8ecae6", lw=1.0)
            ax.plot([zs[i] + sag1[0], zs[i + 1] + sag2[0]], [-rm, -rm], color="#8ecae6", lw=1.0)

    ax.plot([z_inf, z_inf], [-21.63, 21.63], color="#f4c430", lw=2.5, label="Full-Frame Sensor (21.6mm)")

    for fh, col, lbl in (
        (0.0, "#4cc9f0", "0% (on-axis)"),
        (0.6, "#80ed99", "60% field"),
        (1.0, "#ff9f1c", "100% corner (21.6mm)"),
    ):
        py_u = np.linspace(-1.0, 1.0, 11)
        px_u = np.zeros_like(py_u)
        ox, oy, oz, dx, dy, dz = tracer._spawn_rays_from_object(-math.inf, fh * 21.633, 1.4, px_u, py_u)
        _, _, valid, paths = tracer.trace_rays(
            ox, oy, oz, dx, dy, dz, tracer.iors_d, 1.4, z_inf, record_paths=True
        )
        idxs = np.where(valid)[0]
        for k in idxs:
            rz = [p[0][k] for p in paths]
            ry = [p[1][k] for p in paths]
            ax.plot(rz, ry, color=col, lw=0.8, alpha=0.82, label=lbl if k == idxs[0] else None)

    ax.axhline(0, color="#444", lw=0.7, ls="--")
    ax.set_aspect("equal")
    ax.set_xlabel("Axial position z (mm)", color="#ddd")
    ax.set_ylabel("Height y (mm)", color="#ddd")
    ax.tick_params(colors="#aaa")
    ax.set_title(
        f"{tracer.lens.name} (f/{tracer.lens.f_stop_min:.1f}, EFL={tracer.efl_mm:.2f}mm, BFL={tracer.bfl_mm:.2f}mm)",
        color="white",
        fontsize=10.5,
    )
    ax.legend(facecolor="#1c1f26", edgecolor="#333", labelcolor="white", fontsize=8, loc="lower left")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    data = buf.getvalue()
    if out_path is not None:
        with open(out_path, "wb") as f:
            f.write(data)
    return data


def render_psf_gallery_png(lens_name: str = "planar-50", out_path: str | None = None) -> bytes:
    """Render a 7-wavelength polychromatic PSF gallery across field heights as PNG bytes."""
    import io
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tracer = LensRayTracer(LENS_PRESETS[lens_name])
    field_hs = [0.0, 0.35, 0.65, 0.85, 1.0]
    focus_m = 2.0
    rows = [
        ("f/1.4 Front (0.85m)", 1.4, 0.85),
        ("f/1.4 In-Focus (2.0m)", 1.4, focus_m),
        ("f/1.4 Back (inf)", 1.4, math.inf),
        ("f/2.8 Front (0.85m)", 2.8, 0.85),
        ("f/2.8 Back (inf)", 2.8, math.inf),
        ("f/4.0 Back (inf)", 4.0, math.inf),
    ]
    fig, axes = plt.subplots(len(rows), len(field_hs), figsize=(9.2, 10.2), dpi=130)
    fig.patch.set_facecolor("#0b0c10")

    z_sens_cache: dict[float, float] = {}
    scale = tracer.efl_mm / 50.0
    for r_idx, (r_label, fstop, z_obj) in enumerate(rows):
        if fstop not in z_sens_cache:
            z_sens_cache[fstop] = tracer.find_best_focus_z(focus_m, fstop)
        z_s = z_sens_cache[fstop]
        t_axis = 1.0
        for c_idx, fh in enumerate(field_hs):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("black")
            pitch = (0.0025 if abs(z_obj - focus_m) < 0.01 else 0.012) * max(0.7, scale)
            psf, trans, rms_px = tracer.trace_polychromatic_psf(
                z_obj_m=z_obj,
                field_h_norm=fh,
                f_stop=fstop,
                z_sensor_mm=z_s,
                pixel_pitch_mm=pitch,
                n_rays_per_wl=8000,
                max_kernel_radius_px=56,
            )
            if c_idx == 0:
                t_axis = max(trans, 1e-6)
            pct = min(100.0, 100.0 * trans / t_axis)
            vis = psf.transpose(1, 2, 0)
            mx = float(vis.max())
            if mx > 0:
                vis = np.power(np.clip(vis / mx, 0.0, 1.0), 1.0 / 2.2)
            ax.imshow(vis, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"h={int(fh * 100)}% ({fh * 21.63:.1f}mm)", color="white", fontsize=8)
            if c_idx == 0:
                ax.set_ylabel(r_label, color="white", fontsize=7.5, rotation=0, labelpad=56, va="center")
            if c_idx > 0:
                ax.text(0.95, 0.06, f"{pct:.0f}%", color="#ccc", fontsize=7, ha="right", va="bottom", transform=ax.transAxes)
            um_rad = rms_px * pitch * 1000.0
            ax.text(0.05, 0.94, f"~{um_rad:.0f}um", color="#888", fontsize=6.5, ha="left", va="top", transform=ax.transAxes)

    fig.suptitle(
        f"{tracer.lens.name} — 7-λ Polychromatic PSF Gallery (Focus = 2.0m)",
        color="white",
        fontsize=10,
    )
    plt.tight_layout(rect=[0.11, 0.0, 1.0, 0.96])
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    data = buf.getvalue()
    if out_path is not None:
        with open(out_path, "wb") as f:
            f.write(data)
    return data
