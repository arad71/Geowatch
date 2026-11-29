"""Spectral indices computed from Sentinel-2 surface reflectance (0-1 scale).

Band names follow Sentinel-2 L2A:
  B02 blue, B03 green, B04 red, B05 red-edge 1, B08 NIR, B11 SWIR-1
"""
from __future__ import annotations

import numpy as np


def _nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised difference (a - b) / (a + b), NaN where undefined."""
    a = a.astype("float32")
    b = b.astype("float32")
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / denom
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1, 1)


def ndvi(bands: dict) -> np.ndarray:
    """Vegetation vigour / greenness."""
    return _nd(bands["B08"], bands["B04"])


def ndwi(bands: dict) -> np.ndarray:
    """McFeeters NDWI – open water (green vs NIR)."""
    return _nd(bands["B03"], bands["B08"])


def mndwi(bands: dict) -> np.ndarray:
    """Modified NDWI – water mapping, less confused by built-up land."""
    return _nd(bands["B03"], bands["B11"])


def ndmi(bands: dict) -> np.ndarray:
    """Moisture index – canopy water content / drought stress."""
    return _nd(bands["B08"], bands["B11"])


def ndti(bands: dict) -> np.ndarray:
    """Turbidity index for water (red vs green). Higher = muddier water."""
    return _nd(bands["B04"], bands["B03"])


def ndci(bands: dict) -> np.ndarray:
    """Chlorophyll index for water (red-edge vs red). Higher = more algae."""
    return _nd(bands["B05"], bands["B04"])


def fai(bands: dict) -> np.ndarray:
    """Floating Algae Index (Hu 2009), adapted to Sentinel-2 (665/842/1610 nm).
    NIR above the red–SWIR baseline: > ~0.02 means floating algae or plants."""
    r, n, s = (bands[b].astype("float32") for b in ("B04", "B08", "B11"))
    return n - (r + (s - r) * (842 - 665) / (1610 - 665))


ALL = {
    "NDVI": ndvi,
    "NDWI": ndwi,
    "MNDWI": mndwi,
    "NDMI": ndmi,
    "NDTI": ndti,
    "NDCI": ndci,
    "FAI": fai,
}


def compute_all(bands: dict) -> dict:
    return {name: fn(bands) for name, fn in ALL.items()}


def true_color(bands: dict, gain: float = 3.5) -> np.ndarray:
    """RGB image (H, W, 3) in 0-1 for display."""
    rgb = np.dstack([bands["B04"], bands["B03"], bands["B02"]]).astype("float32")
    rgb = np.nan_to_num(rgb * gain, nan=0.0)
    return np.clip(rgb, 0, 1) ** (1 / 1.2)
