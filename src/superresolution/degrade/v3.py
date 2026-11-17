"""ESP32 camera degradation model, version 3 (paired HR/LR).

Why v3 exists
-------------
v1/v2 apply photometric transforms (exposure, gamma, contrast, black lift,
white balance, saturation, highlight knee, bloom) to the *LR only*, while the
training target stays a clean DIV2K/Flickr HR image.  The network is therefore
forced to guess an ambiguous tone/colour inverse; with an L1 loss this produces
darkened mid-tones and a dark ring around clipped highlights.

v3 keeps the same realistic ESP32 look but applies the camera-inherent effects
to the HR target **first**, then produces the LR by downscaling that target and
adding only capture-specific artefacts (defocus/motion/ghosting/noise/JPEG).
The HR and LR therefore share tone, colour, clipping and vignetting, and the
network only has to learn spatial restoration.

Effect split
------------
Camera-inherent (applied to HR, then inherited by the downscaled LR):
    lens blur (scale-aware), chromatic aberration (scale-aware),
    exposure / gamma / contrast / black_lift, white balance / saturation,
    highlight knee, bloom (scale-aware), vignette, clip.

Capture-specific (applied to LR only):
    defocus, motion blur, ghosting, smear, band jitter, banding,
    sensor noise, posterize, JPEG.

The version reuses v2's frozen profile ranges (with a small v3 tweak for the
most extreme over-exposed profile).  v1/v2 remain frozen and reproducible.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from . import ops, v2

VERSION = "v3"
PAIRED = True
# v3 imports v2's frozen profile ranges; include it in the code fingerprint.
DEPENDENCIES = (v2,)

# Copy the frozen v2 ranges so v3 can tweak a few values without mutating v2.
DEFAULTS: dict[str, object] = dict(v2.DEFAULTS)
PROFILES: dict[str, dict[str, object]] = {
    name: dict(cfg) for name, cfg in v2.PROFILES.items()
}
PROFILE_WEIGHTS: dict[str, float] = dict(v2.PROFILE_WEIGHTS)

# Keep the realistic over-exposed look but tame the most extreme clipping a
# little.  Highlights are still clipped consistently in HR and LR.
PROFILES["overexposed"] = {
    **PROFILES["overexposed"],
    "exposure": (1.05, 1.35),
    "highlight_knee": (0.88, 0.97),
    "bloom": (0.0, 0.10),
}


def profile_names() -> tuple[str, ...]:
    return tuple(PROFILES)


def choose_profile(
    rng: np.random.Generator,
    profiles: list[str] | tuple[str, ...] | None = None,
) -> str:
    names = list(profiles) if profiles else list(PROFILES)
    weights = np.array([PROFILE_WEIGHTS[n] for n in names], dtype=np.float64)
    weights /= weights.sum()
    return str(rng.choice(names, p=weights))


def _draw(rng: np.random.Generator, value: object, key: str) -> object:
    if isinstance(value, tuple):
        lo, hi = value
        if key in ops.INT_FIELDS:
            return int(rng.integers(int(lo), int(hi) + 1))
        return float(rng.uniform(float(lo), float(hi)))
    if isinstance(value, list):
        return value[int(rng.integers(0, len(value)))]
    if key in ops.INT_FIELDS:
        return int(value)
    if key == "resample":
        return str(value)
    return float(value)


def sample_spec(
    profile: str,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> dict[str, object]:
    """Sample one concrete degradation spec for a profile."""
    if profile not in PROFILES:
        raise KeyError(f"unknown profile: {profile} (available: {', '.join(PROFILES)})")
    raw = dict(DEFAULTS)
    raw.update(PROFILES[profile])

    spec: dict[str, object] = {"profile": profile, "version": VERSION}
    for key, value in raw.items():
        spec[key] = _draw(rng, value, key)

    severity = float(np.clip(severity, 0.0, 2.0))
    multiplicative = (
        "lens_blur",
        "defocus_radius",
        "motion_length",
        "chroma_shift",
        "vignette",
        "ghost_alpha",
        "ghost_shift",
        "ghost_blur",
        "smear_length",
        "band_jitter",
        "banding_amp",
        "bloom",
        "black_lift",
        "green_offset",
        "shot_noise",
        "read_noise",
        "chroma_noise",
        "row_noise",
        "col_noise",
        "hot_pixel_rate",
    )
    for key in multiplicative:
        spec[key] = (
            type(spec[key])(float(spec[key]) * severity)
            if key in ops.INT_FIELDS
            else float(spec[key]) * severity
        )

    for key in ("exposure", "contrast", "gamma", "saturation", "wb_r", "wb_g", "wb_b"):
        spec[key] = 1.0 + (float(spec[key]) - 1.0) * severity
    spec["highlight_knee"] = 1.0 - (1.0 - float(spec["highlight_knee"])) * severity
    spec["jpeg_quality"] = int(round(95 - (95 - int(spec["jpeg_quality"])) * severity))
    spec["jpeg_quality"] = int(np.clip(spec["jpeg_quality"], 1, 100))
    spec["jpeg_subsampling"] = (
        2 if spec["jpeg_quality"] < 75 else (1 if spec["jpeg_quality"] < 90 else 0)
    )
    spec["motion_angle"] = float(rng.uniform(0.0, 180.0))
    return spec


# ---------------------------------------------------------------------------
# v3-specific helpers
# ---------------------------------------------------------------------------
def _blur_hr(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast full-resolution Gaussian blur (PIL) for the HR optical PSF."""
    if sigma <= 0:
        return arr
    im = Image.fromarray(ops.to_uint8(arr), mode="RGB")
    im = im.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    return ops.from_uint8(np.asarray(im))


def _bloom_hr(
    arr: np.ndarray,
    strength: float,
    threshold: float,
    sigma_lr: float,
    factor: int,
) -> np.ndarray:
    """Scale-aware bloom: computed at 1/factor resolution, then upsampled.

    A physical glow of ``sigma`` LR-pixels has ``sigma * factor`` HR-pixels, so
    blurring the 1/factor map with ``sigma_lr`` is equivalent and much cheaper.
    """
    if strength <= 0:
        return arr
    luma = ops.clip01(arr @ ops.RGB_WEIGHTS)
    mask = np.clip((luma - threshold) / max(1e-6, 1.0 - threshold), 0.0, 1.0)
    if float(mask.max()) <= 0:
        return arr
    h, w = mask.shape
    sh, sw = max(1, h // factor), max(1, w // factor)
    small = ops.resize_float_plane(mask, (sw, sh))
    glow_small = ops.gaussian_blur(small, float(sigma_lr))
    glow = ops.resize_float_plane(glow_small, (w, h))
    tint = np.array([1.0, 0.97, 0.90], dtype=np.float32)
    return arr + float(strength) * glow[..., None] * tint * (1.0 - arr)


def _vignette_hr(
    arr: np.ndarray,
    strength: float,
    cx_rel: float,
    cy_rel: float,
) -> np.ndarray:
    if strength <= 0:
        return arr
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * (0.5 + float(cx_rel))
    cy = h * (0.5 + float(cy_rel))
    r2 = ((xx - cx) / (w * 0.5)) ** 2 + ((yy - cy) / (h * 0.5)) ** 2
    mask = 1.0 - float(strength) * np.clip(r2 / 2.0, 0.0, 1.0) ** 1.25
    return arr * mask[..., None]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pair(
    img: Image.Image,
    spec: dict[str, object],
    rng: np.random.Generator,
    scale: int = 4,
) -> tuple[Image.Image, Image.Image]:
    """Return ``(hr_target, lr)`` with photometrically consistent content."""
    arr = ops.to_float(img)
    h, w = arr.shape[:2]
    target = (max(1, w // scale), max(1, h // scale))

    # Draw shared stochastic parameters once, so HR and LR see the same pattern.
    spec["bloom_threshold"] = float(rng.uniform(0.72, 0.92))
    spec["bloom_sigma"] = float(rng.uniform(2.0, 7.0))
    spec["vignette_cx"] = float(rng.uniform(-0.08, 0.08))
    spec["vignette_cy"] = float(rng.uniform(-0.08, 0.08))

    # --- Camera-inherent effects, at full HR resolution --------------------
    hr = arr
    if float(spec["lens_blur"]) > 0:
        # Same optical PSF as the LR, expressed in HR pixels.
        hr = _blur_hr(hr, float(spec["lens_blur"]) * scale)
    if int(spec["chroma_shift"]) > 0:
        hr = ops.chromatic_aberration(hr, int(spec["chroma_shift"]) * scale)

    hr = ops.apply_tone(hr, spec)
    hr = ops.apply_white_balance(hr, spec)
    hr = ops.soft_highlight(hr, float(spec["highlight_knee"]))
    hr = _bloom_hr(
        hr,
        float(spec["bloom"]),
        float(spec["bloom_threshold"]),
        float(spec["bloom_sigma"]),
        scale,
    )
    hr = _vignette_hr(
        hr,
        float(spec["vignette"]),
        float(spec["vignette_cx"]),
        float(spec["vignette_cy"]),
    )
    hr = ops.clip01(hr)
    hr_pil = ops.to_pil(hr)

    # --- Capture-specific effects, only on the downscaled LR ---------------
    lr = ops.resize_rgb(hr, target, str(spec["resample"]))

    if int(spec["defocus_radius"]) > 0:
        lr = ops.convolve2d(lr, ops.disk_kernel(int(spec["defocus_radius"])))
    if int(spec["motion_length"]) > 1:
        lr = ops.convolve2d(
            lr,
            ops.motion_kernel(int(spec["motion_length"]), float(spec["motion_angle"])),
        )
    if int(spec["ghost_count"]) > 0 and float(spec["ghost_alpha"]) > 0:
        lr = ops.ghosting(
            lr,
            rng,
            int(spec["ghost_count"]),
            float(spec["ghost_alpha"]),
            max(1, int(spec["ghost_shift"])),
            float(spec["ghost_blur"]),
        )
    if int(spec["smear_length"]) > 1:
        lr = ops.smear(lr, rng, int(spec["smear_length"]))
    if int(spec["band_jitter"]) > 0:
        lr = ops.band_jitter(lr, rng, int(spec["band_jitter"]))

    lr = ops.banding(lr, rng, float(spec["banding_amp"]), float(spec["banding_freq"]))
    lr = ops.add_sensor_noise(lr, spec, rng)
    lr = ops.clip01(lr)
    if int(spec["posterize"]) > 0:
        lr = ops.posterize(lr, int(spec["posterize"]))
    lr = ops.jpeg_roundtrip(
        lr,
        int(spec["jpeg_quality"]),
        int(spec.get("jpeg_subsampling", 2)),
    )
    return hr_pil, ops.to_pil(lr)


def run(
    img: Image.Image,
    spec: dict[str, object],
    rng: np.random.Generator,
    scale: int = 4,
) -> Image.Image:
    """LR-only compatibility wrapper for ``degrade_image``."""
    _, lr = run_pair(img, spec, rng, scale=scale)
    return lr
