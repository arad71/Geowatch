"""Satellite data access.

* `load_sentinel2` – real Sentinel-2 L2A imagery from Microsoft Planetary
  Computer (free, no account needed). Cloud-masked median composite per period.
* `demo_scene` – synthetic before/after scene so the app runs offline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BANDS = ["B02", "B03", "B04", "B05", "B08", "B11"]
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
# Sentinel-2 Scene Classification: keep vegetation, bare soil, water, unclassified
SCL_VALID = [4, 5, 6, 7]


@dataclass
class Scene:
    bands: dict               # band name -> 2-D float32 array, reflectance 0-1
    crs: str | None
    transform: object | None  # affine.Affine for GeoTIFF export
    resolution: float         # metres
    dates: list               # acquisition dates used in the composite
    label: str

    @property
    def pixel_area_m2(self) -> float:
        return self.resolution ** 2


def utm_epsg(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone



def bbox_area_km2(bbox) -> float:
    w, s, e, n = bbox
    lat = math.radians((s + n) / 2)
    return abs(e - w) * 111.32 * math.cos(lat) * abs(n - s) * 110.57


def bbox_of(geom) -> tuple:
    return tuple(float(v) for v in geom.bounds)


def search_items(bbox, start: str, end: str, max_cloud: int = 30, limit: int = 12):
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100))
    return items[:limit]


def load_sentinel2(bbox, start: str, end: str, max_cloud: int = 30,
                   resolution: int = 20, label: str = "") -> Scene:
    import odc.stac

    items = search_items(bbox, start, end, max_cloud)
    if not items:
        raise ValueError(f"No Sentinel-2 images between {start} and {end} with < {max_cloud}% cloud. "
                         "Widen the date range or raise the cloud limit.")
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    ds = odc.stac.load(items, bands=BANDS + ["SCL"], bbox=bbox, crs=f"EPSG:{utm_epsg(lon, lat)}",
                       resolution=resolution, groupby="solar_day", chunks={})
    ds = ds.compute()

    # Processing baseline 04.00+ (from Jan 2022) adds a +1000 DN offset
    offset_by_day = {}
    for it in items:
        day = it.datetime.date()
        base = str(it.properties.get("s2:processing_baseline", "00.00"))
        offset_by_day[day] = 1000 if base >= "04.00" else offset_by_day.get(day, 0)

    valid = ds["SCL"].isin(SCL_VALID)
    out = {}
    for b in BANDS:
        arr = ds[b].astype("float32")
        offs = np.array([offset_by_day.get(np.datetime64(t, "D").astype(object), 0) for t in ds.time.values],
                        dtype="float32")
        arr = (arr - offs[:, None, None]) / 10000.0
        arr = arr.where(valid & (ds[b] > 0))
        out[b] = arr.median("time", skipna=True).values.astype("float32")

    geobox = ds.odc.geobox
    dates = sorted({str(np.datetime64(t, "D")) for t in ds.time.values})
    return Scene(out, str(geobox.crs), geobox.affine, float(resolution), dates, label)


def _load_on_grid(collection: str, asset: str, bbox, scene: Scene, reducer="max"):
    import odc.stac
    import planetary_computer
    import pystac_client
    from odc.geo.geobox import GeoBox

    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = list(cat.search(collections=[collection], bbox=bbox).items())
    if not items:
        return None
    h, w = next(iter(scene.bands.values())).shape
    gbox = GeoBox((h, w), scene.transform, scene.crs)
    ds = odc.stac.load(items[:6], bands=[asset], geobox=gbox, resampling="nearest").compute()
    return getattr(ds[asset], reducer)("time").values


def load_aux(bbox, scene: Scene) -> dict:
    """Reference layers on the scene grid (None where unavailable):
    cropland  – ESA WorldCover 2021 class 40
    water_occurrence – JRC Global Surface Water occurrence 1984–2021 (0–100 %)"""
    out = {"cropland": None, "water_occurrence": None}
    try:
        wc = _load_on_grid("esa-worldcover", "map", bbox, scene)
        out["cropland"] = None if wc is None else (wc == 40)
    except Exception:
        pass
    try:
        occ = _load_on_grid("jrc-gsw", "occurrence", bbox, scene)
        if occ is not None:
            occ = occ.astype("float32")
            occ[occ > 100] = 0
            out["water_occurrence"] = occ
    except Exception:
        pass
    return out


# ----------------------------------------------------------------------------
# Synthetic demo scene
# ----------------------------------------------------------------------------
_SIG = {  # surface reflectance signatures: B02 B03 B04 B05 B08 B11
    "water":   [0.06, 0.07, 0.05, 0.04, 0.02, 0.01],
    "algae":   [0.04, 0.09, 0.05, 0.08, 0.04, 0.01],
    "muddy":   [0.09, 0.12, 0.13, 0.11, 0.06, 0.02],
    "healthy": [0.03, 0.07, 0.03, 0.11, 0.42, 0.17],
    "stressed":[0.06, 0.09, 0.10, 0.14, 0.26, 0.29],
    "bare":    [0.10, 0.14, 0.18, 0.20, 0.24, 0.32],
    "urban":   [0.14, 0.15, 0.16, 0.17, 0.19, 0.24],
    "floating":[0.03, 0.08, 0.04, 0.15, 0.34, 0.08],   # algal mat / water hyacinth over water
}


def _paint(shape, layers, rng):
    """layers: list of (mask, signature_name or array, unused). Later layers win."""
    h, w = shape
    out = np.zeros((6, h, w), dtype="float32")
    for mask, sig, _ in layers:
        s = np.asarray(_SIG[sig] if isinstance(sig, str) else sig, dtype="float32")
        out[:, mask] = s[:, None]
    out *= 1 + rng.normal(0, 0.04, out.shape).astype("float32")
    return {b: np.clip(out[i], 0.001, 1) for i, b in enumerate(BANDS)}


def demo_scene(size: int = 300, seed: int = 7):
    """Synthetic before/after scene placed near Trishal, Mymensingh (20 m pixels).

    Contains a shrinking beel that develops an algal bloom and a floating mat,
    14 fish ponds in different conditions, crop fields and a growing bazaar town.
    Returns (before, after, aux) where aux mimics load_aux()."""
    from affine import Affine
    from pyproj import Transformer

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype("float32")
    res = 20.0
    lon0, lat0 = 90.36, 24.61
    epsg = utm_epsg(lon0, lat0)
    x0, y0 = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon0, lat0)
    transform = Affine(res, 0, x0, 0, -res, y0)

    def lake(r):
        cy, cx = size * 0.33, size * 0.68
        wobble = 1 + 0.08 * np.sin(np.arctan2(yy - cy, xx - cx) * 5)
        return ((yy - cy) / (r * 0.75)) ** 2 + ((xx - cx) / r) ** 2 < wobble

    # ponds: (row, col, radius, before_state, after_state)
    P = [(40, 40, 4, "water", "water"), (60, 110, 5, "water", "water"), (150, 60, 4, "water", "water"),
         (200, 140, 6, "water", "muddy"), (230, 250, 5, "water", "water"),
         (120, 115, 5, "water", "floating"), (180, 200, 6, "water", "floating"), (250, 120, 4, "water", "floating"),
         (20, 285, 5, "water", "floating"), (160, 270, 5, "floating", "floating"), (270, 180, 4, "floating", "floating"),
         (195, 20, 6, "water", "algae"), (130, 30, 5, "water", "bare"), (270, 270, 4, "water", "algae")]
    ponds = [((yy - r0) ** 2 + (xx - c0) ** 2 <= rad ** 2, b, a) for r0, c0, rad, b, a in P]

    fields = (yy // 30).astype(int) * 10 + (xx // 30).astype(int)
    field_ids = np.unique(fields)
    health_b = {f: rng.uniform(0.4, 1.0) for f in field_ids}
    health_a = {f: np.clip(health_b[f] + rng.normal(-0.15, 0.3), 0, 1) for f in field_ids}
    edges = ((yy % 30) < 1.5) | ((xx % 30) < 1.5)

    def scene(health, lake_r, town_r, algae, mat, which, label, dates):
        L = lake(lake_r)
        town = (yy - size * 0.8) ** 2 + (xx - size * 0.2) ** 2 < town_r ** 2
        h = np.vectorize(health.get)(fields).astype("float32")
        hs, st, ba = (np.array(_SIG[k], "float32")[:, None, None] for k in ("healthy", "stressed", "bare"))
        mix = np.where(h > 0.5, (h - 0.5) * 2 * hs + (1 - (h - 0.5) * 2) * st, h * 2 * st + (1 - h * 2) * ba)
        mix *= 1 + rng.normal(0, 0.05, mix.shape).astype("float32")
        bands = {b: mix[i] for i, b in enumerate(BANDS)}
        water_sig = np.array(_SIG["water"]) * (1 - algae) + np.array(_SIG["algae"]) * algae
        shore = L & ~lake(lake_r * 0.9)
        layers = [(edges, "bare", None), (town, "urban", None), (L, water_sig, None), (shore, "muddy", None)]
        if mat:
            layers.append((L & (xx > size * 0.74) & (yy < size * 0.3), "floating", None))
        for m, b, a in ponds:
            layers.append((m, b if which == "before" else a, None))
        paint = _paint((size, size), layers, rng)
        any_mask = np.zeros((size, size), bool)
        for m, *_ in layers:
            any_mask |= m
        for b in BANDS:
            bands[b] = np.where(any_mask, paint[b], bands[b]).astype("float32")
        return Scene(bands, f"EPSG:{epsg}", transform, res, dates, label)

    before = scene(health_b, size * 0.24, size * 0.07, 0.1, False, "before", "Before", ["2025-01-15 (demo)"])
    after = scene(health_a, size * 0.18, size * 0.11, 0.85, True, "after", "After", ["2026-01-12 (demo)"])
    occ = np.where(lake(size * 0.22), 85.0, 0.0).astype("float32")
    for m, *_ in ponds:
        occ[m] = 75.0
    aux = {"cropland": ~lake(size * 0.24) & ~((yy - size * 0.8) ** 2 + (xx - size * 0.2) ** 2 < (size * 0.11) ** 2),
           "water_occurrence": occ}
    return before, after, aux
