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


# ----------------------------------------------------------------------------
# Time series: one composite per period
# ----------------------------------------------------------------------------
INTERVALS = ["Yearly – dry season (Dec–Mar)", "Yearly – calendar year", "Half-yearly (dry Nov–Apr / wet May–Oct)",
             "Quarterly", "Monthly"]


def make_periods(start, end, interval: str) -> list[tuple[str, str, str]]:
    """Return (label, start, end) ISO strings covering [start, end]."""
    import pandas as pd

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    if interval.startswith("Yearly – dry"):
        for y in range(start.year, end.year + 2):
            s, e = pd.Timestamp(y - 1, 12, 1), pd.Timestamp(y, 3, 31)
            if e >= start and s <= end:
                out.append((f"Dry {y - 1}–{str(y)[2:]}", s, e))
    elif interval.startswith("Yearly"):
        for y in range(start.year, end.year + 1):
            out.append((str(y), pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31)))
    elif interval.startswith("Half"):
        for y in range(start.year - 1, end.year + 1):
            for lab, s, e in ((f"Dry {y}–{str(y + 1)[2:]}", pd.Timestamp(y, 11, 1), pd.Timestamp(y + 1, 4, 30)),
                              (f"Wet {y + 1}", pd.Timestamp(y + 1, 5, 1), pd.Timestamp(y + 1, 10, 31))):
                if e >= start and s <= end:
                    out.append((lab, s, e))
    else:
        freq = "QS" if interval == "Quarterly" else "MS"
        for s in pd.date_range(start.to_period("Q" if freq == "QS" else "M").start_time, end, freq=freq):
            e = (s + (pd.offsets.QuarterEnd(0) if freq == "QS" else pd.offsets.MonthEnd(0)))
            lab = f"{s.year} Q{s.quarter}" if freq == "QS" else s.strftime("%Y-%m")
            out.append((lab, s, e))
    out = [(l, max(s, start), min(e, end)) for l, s, e in out]
    return [(l, s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")) for l, s, e in out if s <= e]


def load_timeseries(bbox, start, end, interval: str, max_cloud: int = 40, resolution: int = 20,
                    per_period: int = 4, progress=None) -> tuple[list, list]:
    """Cloud-masked median composite for every period. Periods with no usable
    image are skipped. Returns (scenes, labels)."""
    import odc.stac
    import pandas as pd

    periods = make_periods(start, end, interval)
    items = search_items(bbox, periods[0][1], periods[-1][2], max_cloud, limit=10_000)
    chosen, groups = [], []
    for lab, s, e in periods:
        its = [it for it in items if s <= it.datetime.strftime("%Y-%m-%d") <= e][:per_period]
        if its:
            groups.append((lab, its))
            chosen += its
    if not chosen:
        raise ValueError("No Sentinel-2 images found for this time frame. Raise the cloud limit or widen the dates.")
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    ds = odc.stac.load(chosen, bands=BANDS + ["SCL"], bbox=bbox, crs=f"EPSG:{utm_epsg(lon, lat)}",
                       resolution=resolution, groupby="solar_day", chunks={"x": 2048, "y": 2048})
    offs = {}
    for it in chosen:
        offs[it.datetime.date()] = 1000 if str(it.properties.get("s2:processing_baseline", "0")) >= "04.00" else 0
    geobox = ds.odc.geobox
    scenes, labels = [], []
    days = pd.DatetimeIndex(ds.time.values).normalize()
    for k, (lab, its) in enumerate(groups):
        want = {pd.Timestamp(it.datetime.date()) for it in its}
        sel = [i for i, d in enumerate(days) if d in want]
        if not sel:
            continue
        sub = ds.isel(time=sel).compute()
        valid = sub["SCL"].isin(SCL_VALID)
        o = np.array([offs.get(np.datetime64(t, "D").astype(object), 0) for t in sub.time.values], "float32")
        bands = {}
        for b in BANDS:
            arr = ((sub[b].astype("float32") - o[:, None, None]) / 10000.0).where(valid & (sub[b] > 0))
            bands[b] = arr.median("time", skipna=True).values.astype("float32")
        scenes.append(Scene(bands, str(geobox.crs), geobox.affine, float(resolution),
                            sorted({str(np.datetime64(t, "D")) for t in sub.time.values}), lab))
        labels.append(lab)
        if progress:
            progress((k + 1) / len(groups), lab)
    return scenes, labels


def demo_timeseries(size: int = 300, seed: int = 11):
    """16 quarterly composites (2023 Q1 – 2026 Q4) of a simulated area near
    Trishal with planted events: crop seasons, a shrinking beel with a late algal
    bloom, ponds becoming algae-covered at different dates, a new fish-pond
    excavation, a monsoon flood that recedes, a cleared tree grove, town growth,
    a pond that dries and is cropped, and monsoon cloud gaps."""
    from affine import Affine
    from pyproj import Transformer

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype("float32")
    res = 20.0
    lon0, lat0 = 90.36, 24.61
    epsg = utm_epsg(lon0, lat0)
    x0, y0 = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon0, lat0)
    transform = Affine(res, 0, x0, 0, -res, y0)
    labels = [f"{y} Q{q}" for y in range(2023, 2027) for q in range(1, 5)]
    T = len(labels)

    def lake(r):
        cy, cx = size * 0.33, size * 0.68
        wob = 1 + 0.08 * np.sin(np.arctan2(yy - cy, xx - cx) * 5)
        return ((yy - cy) / (r * 0.75)) ** 2 + ((xx - cx) / r) ** 2 < wob

    disc = lambda r0, c0, rad: (yy - r0) ** 2 + (xx - c0) ** 2 <= rad ** 2
    # ponds: (row, col, radius, quarter when algae arrives or None)
    ponds = [(40, 40, 4, None), (60, 110, 5, None), (150, 60, 4, None), (230, 250, 5, None),
             (120, 115, 5, 4), (180, 200, 6, 7), (250, 120, 4, 9), (20, 285, 5, 11), (160, 270, 5, 13), (270, 180, 4, 2)]
    dried_pond = disc(130, 30, 5)                       # dries at t=8, cropped from t=11
    new_ponds = (yy >= 213) & (yy < 237) & (xx >= 63) & (xx < 87) | (yy >= 213) & (yy < 237) & (xx >= 93) & (xx < 117)
    grove = disc(75, 62, 13)                            # cleared at t=9 (2025 Q2)
    flood = (yy > 255) & (xx > 140) & (np.abs(np.sin(xx / 17)) * 12 + 255 < yy)
    fields = (yy // 30).astype(int) * 10 + (xx // 30).astype(int)
    fid = np.unique(fields)
    base_h = {f: rng.uniform(0.55, 1.0) for f in fid}
    season = [0.95, 0.25, 0.85, 0.6]                    # boro, harvest, aman, late aman / rabi
    edges = ((yy % 30) < 1.5) | ((xx % 30) < 1.5)
    hs, st_, ba = (np.array(_SIG[k], "float32")[:, None, None] for k in ("healthy", "stressed", "bare"))
    trees = [0.03, 0.06, 0.03, 0.12, 0.45, 0.16]

    scenes = []
    for t, lab in enumerate(labels):
        q = t % 4
        h = np.vectorize(lambda f: np.clip(base_h[f] * season[q] + rng.normal(0, 0.05), 0, 1))(fields).astype("float32")
        mix = np.where(h > 0.5, (h - 0.5) * 2 * hs + (1 - (h - 0.5) * 2) * st_, h * 2 * st_ + (1 - h * 2) * ba)
        mix *= 1 + rng.normal(0, 0.04, mix.shape).astype("float32")
        bands = {b: mix[i] for i, b in enumerate(BANDS)}
        lake_r = size * (0.24 - 0.06 * t / (T - 1))
        L = lake(lake_r)
        town = disc(size * 0.8, size * 0.2, size * (0.07 + 0.04 * t / (T - 1)))
        layers = [(edges, "bare", None), (town, "urban", None)]
        layers.append((grove, trees if t < 9 else "bare", None))
        layers += [(L, "water" if t < 10 else (np.array(_SIG["water"]) * 0.2 + np.array(_SIG["algae"]) * 0.8), None),
                   (L & ~lake(lake_r * 0.92), "muddy", None)]
        if t >= 12:
            layers.append((L & (xx > size * 0.74) & (yy < size * 0.3), "floating", None))
        for r0, c0, rad, ta in ponds:
            layers.append((disc(r0, c0, rad), "floating" if ta is not None and t >= ta else "water", None))
        layers.append((dried_pond, "water" if t < 8 else "bare" if t < 11 else "healthy", None))
        if t >= 5:
            layers.append((new_ponds, "water", None))
        if t in (6, 7):
            layers.append((flood, "muddy", None))
        paint = _paint((size, size), layers, rng)
        anym = np.zeros((size, size), bool)
        for m, *_ in layers:
            anym |= m
        for b in BANDS:
            bands[b] = np.where(anym, paint[b], bands[b]).astype("float32")
        if q == 2:  # monsoon cloud gaps
            cy, cx = rng.uniform(0, size, 2)
            cloud = ((yy - cy) ** 2 / 4000 + (xx - cx) ** 2 / 9000) < 1
            for b in BANDS:
                bands[b][cloud] = np.nan
        scenes.append(Scene(bands, f"EPSG:{epsg}", transform, res, [f"{lab} (demo)"], lab))
    occ = np.where(lake(size * 0.22), 85.0, 0.0).astype("float32")
    for r0, c0, rad, _ in ponds:
        occ[disc(r0, c0, rad)] = 75.0
    return scenes, labels, {"water_occurrence": occ}
