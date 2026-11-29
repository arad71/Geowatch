"""Change detection over a time frame (any land / water change, not only ponds).

Input: a list of Scenes, one cloud-masked composite per period (month, quarter,
dry season, year…). Each period is classified into broad cover groups; a pixel
is flagged as *changed* when its group differs from its starting group for
`persist` consecutive periods. The app then reports what changed, when, where
and how much, plus area-over-time curves and a per-pixel history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import analysis as A
from . import indices as I

# cover groups per period
COVER = {
    0: ("No data / cloud", "#d9d9d9"),
    1: ("Water", "#1f6fd1"),
    2: ("Bare / built-up", "#c9a26b"),
    3: ("Vegetation / crops", "#2e8b3a"),
    4: ("Floating algae / weeds", "#00c49a"),
}

CHANGE = {
    0: ("No lasting change", "#00000000"),
    1: ("Vegetation loss → bare / built-up", "#e8452c"),
    2: ("Vegetation gain", "#2e8b3a"),
    3: ("New water / flooding", "#1f6fd1"),
    4: ("Water loss → dried / bare", "#a0522d"),
    5: ("Water → vegetation (infilled / cropped)", "#d8c25a"),
    6: ("Became covered by algae / weeds", "#00c49a"),
    7: ("Algae / weeds cleared", "#6fd3ff"),
    8: ("Temporary change (reverted)", "#b06ad8"),
    9: ("Other change", "#888888"),
}
_TYPE = {(3, 2): 1, (2, 3): 2, (2, 1): 3, (3, 1): 3, (1, 2): 4, (1, 3): 5,
         (1, 4): 6, (2, 4): 6, (3, 4): 6, (4, 1): 7}


def classify_cover(idx: dict, bands: dict, ever_water: np.ndarray) -> np.ndarray:
    nd, mn = idx["NDVI"], idx["MNDWI"]
    out = np.zeros(nd.shape, "uint8")
    valid = np.isfinite(nd) & np.isfinite(mn)
    out[valid] = 2
    veg = valid & (nd >= A.SPARSE_NDVI)
    out[veg] = 3
    out[A.water_mask(idx) & valid] = 1
    floating = veg & ever_water & (np.nan_to_num(bands["B11"], nan=1) < A.ALGAE_PARAMS["cover_swir"]) & (out != 1)
    out[floating] = 4
    return out


def _ffill(stack: np.ndarray) -> np.ndarray:
    out = stack.copy()
    for t in range(1, len(out)):
        out[t] = np.where(out[t] == 0, out[t - 1], out[t])
    return out


def analyse(scenes: list, labels: list[str], persist: int = 2, occurrence=None) -> dict:
    """Run the time-series change analysis. Returns a dict of arrays and tables."""
    T = len(scenes)
    idx = [I.compute_all(s.bands) for s in scenes]
    ever_water = np.zeros(idx[0]["NDVI"].shape, bool)
    for d in idx:
        ever_water |= A.water_mask(d)
    if occurrence is not None:
        ever_water |= np.nan_to_num(occurrence) >= A.ALGAE_PARAMS["occ_thr"]
    cover = np.stack([classify_cover(d, s.bands, ever_water) for d, s in zip(idx, scenes)])
    ndvi = np.stack([d["NDVI"] for d in idx]).astype("float32")
    mndwi = np.stack([d["MNDWI"] for d in idx]).astype("float32")

    ff = _ffill(cover)
    valid_any = (cover > 0).any(0)
    first_t = np.argmax(cover > 0, axis=0)
    base = np.take_along_axis(cover, first_t[None], 0)[0]
    differs = (ff != base[None]) & (ff > 0) & (base[None] > 0)

    # change = `persist` consecutive *clear* observations that differ from the start
    valid = cover > 0
    when = np.full(base.shape, -1, "int16")
    streak = np.zeros(base.shape, "int16")
    start = np.zeros(base.shape, "int16")
    recent = np.zeros(base.shape, bool)
    for t in range(T):
        d = valid[t] & (cover[t] != base) & (base > 0)
        same = valid[t] & ~d
        start = np.where(d & (streak == 0), t, start)
        streak = np.where(d, streak + 1, np.where(same, 0, streak))
        hit = (streak >= persist) & (when < 0)
        when[hit] = start[hit]
    tail = (when < 0) & (streak > 0)          # still differing at the end, not yet long enough
    when[tail] = start[tail]
    recent[tail] = True
    changed = when >= 0
    final = ff[-1]
    # date a change from the start of the final, uninterrupted run of the new cover
    run_start = np.full(base.shape, -1, "int16")
    alive = np.ones(base.shape, bool)
    for t in range(T - 1, -1, -1):
        run_start[alive & (cover[t] == final)] = t
        alive &= (cover[t] == final) | (cover[t] == 0)
    later = changed & (final != base) & (run_start > when)
    when[later] = run_start[later]
    ctype = np.zeros(base.shape, "uint8")
    for (a, b), k in _TYPE.items():
        ctype[changed & (base == a) & (final == b)] = k
    ctype[changed & (final == base)] = 8
    ctype[changed & (ctype == 0)] = 9

    # NDVI trend (per period, least squares over valid observations)
    tt = np.arange(T, dtype="float32")[:, None, None]
    v = np.isfinite(ndvi)
    n = v.sum(0)
    sx = np.where(v, tt, 0).sum(0)
    sy = np.nansum(np.where(v, ndvi, 0), 0)
    sxx = np.where(v, tt ** 2, 0).sum(0)
    sxy = np.nansum(np.where(v, tt * ndvi, 0), 0)
    den = n * sxx - sx ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where((n >= 3) & (den > 0), (n * sxy - sx * sy) / den, np.nan)

    px_ha = scenes[0].pixel_area_m2 / 10_000
    area = pd.DataFrame({COVER[k][0]: [(c == k).sum() * px_ha for c in cover] for k in range(1, 5)}, index=labels)
    area["Cloud / no data (%)"] = [round(100 * ((c == 0) & valid_any).sum() / max(valid_any.sum(), 1), 1) for c in cover]
    area = area.round(1)
    area.index.name = "Period"

    summary = []
    for k in range(1, 10):
        m = ctype == k
        if m.any():
            ts = when[m]
            summary.append({"Change": CHANGE[k][0], "Area (ha)": round(m.sum() * px_ha, 1),
                            "Most common period": labels[int(np.bincount(ts).argmax())]})
    summary = pd.DataFrame(summary).sort_values("Area (ha)", ascending=False) if summary else pd.DataFrame()

    by_period = pd.DataFrame({CHANGE[k][0]: [int(((ctype == k) & (when == t)).sum()) * px_ha for t in range(T)]
                              for k in range(1, 10) if (ctype == k).any()}, index=labels).round(1)
    by_period.index.name = "Period"

    return dict(cover=cover, ndvi=ndvi, mndwi=mndwi, base=base, final=final, when=when, recent=recent,
                ctype=ctype, slope=slope, area=area, summary=summary, by_period=by_period,
                labels=labels, px_ha=px_ha)


def hotspots(res: dict, scene, min_pixels: int = 6) -> pd.DataFrame:
    """Connected patches of the same change type, largest first."""
    from scipy import ndimage

    rows = []
    ctype, when, labels = res["ctype"], res["when"], res["labels"]
    to_ll = None
    if getattr(scene, "transform", None) is not None:
        from pyproj import Transformer
        to_ll = Transformer.from_crs(scene.crs, 4326, always_xy=True).transform
    for k in range(1, 10):
        lab, n = ndimage.label(ctype == k, structure=np.ones((3, 3)))
        if not n:
            continue
        ids = np.arange(1, n + 1)
        size = ndimage.sum(np.ones_like(lab), lab, ids)
        cy, cx = np.array(ndimage.center_of_mass(lab > 0, lab, ids)).T
        for i in range(n):
            if size[i] < min_pixels:
                continue
            m = lab == i + 1
            t = int(np.median(when[m]))
            lat = lon = np.nan
            if to_ll:
                x, y = scene.transform * (cx[i] + 0.5, cy[i] + 0.5)
                lon, lat = to_ll(x, y)
            frm = COVER[int(np.bincount(res["base"][m]).argmax())][0]
            to = COVER[int(np.bincount(res["final"][m]).argmax())][0]
            rows.append({"Change": CHANGE[k][0], "Area (ha)": round(size[i] * res["px_ha"], 2),
                         "When": labels[t] + (" (recent, unconfirmed)" if res["recent"][m].mean() > 0.5 else ""),
                         "From": frm, "To": to,
                         "NDVI trend /period": round(float(np.nanmean(res["slope"][m])), 3),
                         "Lat": round(float(lat), 5), "Lon": round(float(lon), 5),
                         "_row": int(cy[i]), "_col": int(cx[i])})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Area (ha)", ascending=False).reset_index(drop=True)
        df.insert(0, "ID", range(1, len(df) + 1))
    return df


def point_history(res: dict, row: int, col: int) -> pd.DataFrame:
    return pd.DataFrame({
        "NDVI": res["ndvi"][:, row, col].round(3),
        "MNDWI": res["mndwi"][:, row, col].round(3),
        "Cover": [COVER[int(c)][0] for c in res["cover"][:, row, col]],
    }, index=res["labels"])


def latlon_to_pixel(scene, lat: float, lon: float):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, scene.crs, always_xy=True).transform(lon, lat)
    c, r = ~scene.transform * (x, y)
    return int(r), int(c)
