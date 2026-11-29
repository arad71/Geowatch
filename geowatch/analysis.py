"""Crop condition, lake condition and land-change analysis.

All functions work on plain numpy arrays so they can be tested without
network access. `pixel_area_m2` converts pixel counts to hectares / km².
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Land cover classes (simple, index-based, works anywhere on Earth)
# ----------------------------------------------------------------------------
LAND_CLASSES = {
    0: ("No data", "#d9d9d9"),
    1: ("Water", "#1f6fd1"),
    2: ("Bare / built-up", "#c9a26b"),
    3: ("Sparse vegetation", "#c6e07a"),
    4: ("Dense vegetation", "#2e8b3a"),
}

CROP_CLASSES = {
    0: ("No data / not cropland", "#e6e6e6"),
    1: ("Bare / fallow", "#a0522d"),
    2: ("Severely stressed", "#e8452c"),
    3: ("Stressed", "#f5a623"),
    4: ("Moderate", "#d4e157"),
    5: ("Healthy", "#2e7d32"),
}

# Thresholds – exposed so the UI can tune them
WATER_MNDWI = 0.0
DENSE_NDVI = 0.5
SPARSE_NDVI = 0.2


def classify_land(idx: dict, water_thr=None, dense=None, sparse=None) -> np.ndarray:
    water_thr = WATER_MNDWI if water_thr is None else water_thr
    dense = DENSE_NDVI if dense is None else dense
    sparse = SPARSE_NDVI if sparse is None else sparse
    ndvi, mndwi = idx["NDVI"], idx["MNDWI"]
    out = np.zeros(ndvi.shape, dtype="uint8")
    valid = np.isfinite(ndvi) & np.isfinite(mndwi)
    out[valid] = 2
    out[valid & (ndvi >= sparse)] = 3
    out[valid & (ndvi >= dense)] = 4
    out[valid & (mndwi > water_thr) & (ndvi < sparse)] = 1
    return out


def water_mask(idx: dict, thr=None) -> np.ndarray:
    thr = WATER_MNDWI if thr is None else thr
    m = idx["MNDWI"]
    return np.isfinite(m) & (m > thr) & (np.nan_to_num(idx["NDVI"], nan=1) < SPARSE_NDVI)


# ----------------------------------------------------------------------------
# Crop condition
# ----------------------------------------------------------------------------
def classify_crop(idx: dict, crop_mask: np.ndarray | None = None, exclude: np.ndarray | None = None) -> np.ndarray:
    """Crop health classes from NDVI, downgraded one level where NDMI shows
    moisture stress (NDMI < 0)."""
    ndvi, ndmi = idx["NDVI"], idx["NDMI"]
    out = np.zeros(ndvi.shape, dtype="uint8")
    valid = np.isfinite(ndvi) & ~water_mask(idx)
    if crop_mask is not None:
        valid &= crop_mask
    if exclude is not None:
        valid &= ~exclude
    out[valid] = 1                               # < 0.15 bare / fallow
    out[valid & (ndvi >= 0.15)] = 2              # severely stressed
    out[valid & (ndvi >= 0.30)] = 3              # stressed
    out[valid & (ndvi >= 0.45)] = 4              # moderate
    out[valid & (ndvi >= 0.60)] = 5              # healthy
    dry = valid & np.isfinite(ndmi) & (ndmi < 0.0) & (out >= 3)
    out[dry] -= 1
    return out


@dataclass
class Summary:
    title: str
    metrics: dict = field(default_factory=dict)       # name -> (value, delta or None)
    tables: dict = field(default_factory=dict)        # name -> DataFrame
    notes: list = field(default_factory=list)


def _ha(n_pixels: int, pixel_area_m2: float) -> float:
    return n_pixels * pixel_area_m2 / 10_000


def class_table(cls: np.ndarray, legend: dict, pixel_area_m2: float, skip_zero=True) -> pd.DataFrame:
    total = (cls > 0).sum() if skip_zero else cls.size
    rows = []
    for k, (name, _) in legend.items():
        if skip_zero and k == 0:
            continue
        n = int((cls == k).sum())
        rows.append({"Class": name, "Area (ha)": round(_ha(n, pixel_area_m2), 1),
                     "Share (%)": round(100 * n / total, 1) if total else 0.0})
    return pd.DataFrame(rows)


def crop_condition(before: dict, after: dict, pixel_area_m2: float, crop_mask=None, exclude=None) -> Summary:
    cb, ca = classify_crop(before, crop_mask, exclude), classify_crop(after, crop_mask, exclude)
    s = Summary("Crop condition")
    m = ca > 0
    mb = cb > 0
    nd_a = float(np.nanmean(np.where(m, after["NDVI"], np.nan))) if m.any() else np.nan
    nd_b = float(np.nanmean(np.where(mb, before["NDVI"], np.nan))) if mb.any() else np.nan
    healthy_a = 100 * (ca == 5).sum() / max(m.sum(), 1)
    healthy_b = 100 * (cb == 5).sum() / max(mb.sum(), 1)
    stressed_a = 100 * np.isin(ca, [2, 3]).sum() / max(m.sum(), 1)
    stressed_b = 100 * np.isin(cb, [2, 3]).sum() / max(mb.sum(), 1)
    s.metrics = {
        "Mean NDVI": (round(nd_a, 3), round(nd_a - nd_b, 3)),
        "Healthy crop (%)": (round(healthy_a, 1), round(healthy_a - healthy_b, 1)),
        "Stressed crop (%)": (round(stressed_a, 1), round(stressed_a - stressed_b, 1)),
        "Area analysed (ha)": (round(_ha(int(m.sum()), pixel_area_m2), 1), None),
    }
    tb = class_table(cb, CROP_CLASSES, pixel_area_m2).rename(columns={"Area (ha)": "Before (ha)", "Share (%)": "Before (%)"})
    ta = class_table(ca, CROP_CLASSES, pixel_area_m2).rename(columns={"Area (ha)": "After (ha)", "Share (%)": "After (%)"})
    s.tables["Crop condition classes"] = tb.merge(ta, on="Class")

    dndvi = after["NDVI"] - before["NDVI"]
    both = (ca > 0) & (cb > 0) & np.isfinite(dndvi)
    s.tables["Vegetation trend"] = pd.DataFrame([
        {"Trend": "Strong decline (ΔNDVI < -0.2)", "Area (ha)": round(_ha(int((both & (dndvi < -0.2)).sum()), pixel_area_m2), 1)},
        {"Trend": "Decline (-0.2 to -0.05)", "Area (ha)": round(_ha(int((both & (dndvi >= -0.2) & (dndvi < -0.05)).sum()), pixel_area_m2), 1)},
        {"Trend": "Stable (±0.05)", "Area (ha)": round(_ha(int((both & (np.abs(dndvi) <= 0.05)).sum()), pixel_area_m2), 1)},
        {"Trend": "Improvement (0.05 to 0.2)", "Area (ha)": round(_ha(int((both & (dndvi > 0.05) & (dndvi <= 0.2)).sum()), pixel_area_m2), 1)},
        {"Trend": "Strong improvement (> 0.2)", "Area (ha)": round(_ha(int((both & (dndvi > 0.2)).sum()), pixel_area_m2), 1)},
    ])
    if stressed_a > 40:
        s.notes.append(f"{stressed_a:.0f}% of the crop area is stressed in the later image – check irrigation, pests or nutrient status in the red/orange zones.")
    if np.isfinite(nd_a) and np.isfinite(nd_b) and nd_a - nd_b < -0.1:
        s.notes.append("Mean NDVI fell by more than 0.1. This can be harvest or senescence if the dates span the end of a season – compare dates with your crop calendar.")
    dry_share = 100 * (np.nan_to_num(after["NDMI"], nan=1) < 0)[m].mean() if m.any() else 0
    if dry_share > 30:
        s.notes.append(f"{dry_share:.0f}% of crop pixels show low canopy moisture (NDMI < 0), a sign of water stress.")
    s.notes.append("Thresholds are generic. NDVI levels vary by crop and growth stage, so compare fields of the same crop and date.")
    return s


# ----------------------------------------------------------------------------
# Lake / water-body condition
# ----------------------------------------------------------------------------
def _trophic(ndci_mean: float) -> str:
    if not np.isfinite(ndci_mean):
        return "n/a"
    if ndci_mean < -0.05:
        return "Low chlorophyll (clear)"
    if ndci_mean < 0.05:
        return "Moderate chlorophyll"
    if ndci_mean < 0.15:
        return "High chlorophyll (algae likely)"
    return "Very high – possible algal bloom"


def _turbidity(ndti_mean: float) -> str:
    if not np.isfinite(ndti_mean):
        return "n/a"
    if ndti_mean < -0.1:
        return "Clear"
    if ndti_mean < 0.05:
        return "Moderately turbid"
    return "Highly turbid / sediment-laden"


def lake_condition(before: dict, after: dict, pixel_area_m2: float) -> tuple[Summary, np.ndarray]:
    wb, wa = water_mask(before), water_mask(after)
    s = Summary("Lake / water condition")
    area_b = _ha(int(wb.sum()), pixel_area_m2) / 100   # km²
    area_a = _ha(int(wa.sum()), pixel_area_m2) / 100
    pct = 100 * (area_a - area_b) / area_b if area_b > 0 else np.nan

    def mean_in(arr, mask):
        return float(np.nanmean(arr[mask])) if mask.any() else np.nan

    ndti_b, ndti_a = mean_in(before["NDTI"], wb), mean_in(after["NDTI"], wa)
    ndci_b, ndci_a = mean_in(before["NDCI"], wb), mean_in(after["NDCI"], wa)
    s.metrics = {
        "Water area (km²)": (round(area_a, 2), round(area_a - area_b, 2)),
        "Area change (%)": (round(pct, 1) if np.isfinite(pct) else "n/a", None),
        "Turbidity (NDTI)": (round(ndti_a, 3), round(ndti_a - ndti_b, 3) if np.isfinite(ndti_b) else None),
        "Chlorophyll (NDCI)": (round(ndci_a, 3), round(ndci_a - ndci_b, 3) if np.isfinite(ndci_b) else None),
    }
    s.tables["Water quality indicators"] = pd.DataFrame([
        {"Indicator": "Water area (km²)", "Before": f"{area_b:.2f}", "After": f"{area_a:.2f}"},
        {"Indicator": "Turbidity", "Before": _turbidity(ndti_b), "After": _turbidity(ndti_a)},
        {"Indicator": "Chlorophyll / trophic state", "Before": _trophic(ndci_b), "After": _trophic(ndci_a)},
    ])
    # shoreline change map: 0 nodata/land, 1 stable water, 2 water lost, 3 water gained
    valid = np.isfinite(before["MNDWI"]) & np.isfinite(after["MNDWI"])
    change = np.zeros(wb.shape, dtype="uint8")
    change[valid & wb & wa] = 1
    change[valid & wb & ~wa] = 2
    change[valid & ~wb & wa] = 3
    s.tables["Shoreline change"] = pd.DataFrame([
        {"Change": "Permanent water", "Area (km²)": round(_ha(int((change == 1).sum()), pixel_area_m2) / 100, 3)},
        {"Change": "Water lost (dried)", "Area (km²)": round(_ha(int((change == 2).sum()), pixel_area_m2) / 100, 3)},
        {"Change": "Water gained (flooded)", "Area (km²)": round(_ha(int((change == 3).sum()), pixel_area_m2) / 100, 3)},
    ])
    if area_b == 0 and area_a == 0:
        s.notes.append("No open water detected in this area. Draw the area over a lake or reservoir.")
    elif np.isfinite(pct) and pct < -10:
        s.notes.append(f"Water surface shrank by {abs(pct):.0f}% – consistent with drought, over-abstraction or seasonal drawdown.")
    elif np.isfinite(pct) and pct > 10:
        s.notes.append(f"Water surface grew by {pct:.0f}% – flooding, high inflows or reservoir filling.")
    if np.isfinite(ndci_a) and ndci_a >= 0.15:
        s.notes.append("Chlorophyll signal is very high: possible algal bloom. Confirm with field sampling before acting.")
    s.notes.append("NDTI and NDCI are relative indicators, not calibrated concentrations (mg/L, µg/L).")
    return s, change


# ----------------------------------------------------------------------------
# Land change
# ----------------------------------------------------------------------------
def land_change(before: dict, after: dict, pixel_area_m2: float) -> tuple[Summary, np.ndarray, np.ndarray]:
    lb, la = classify_land(before), classify_land(after)
    s = Summary("Land change")
    valid = (lb > 0) & (la > 0)
    changed = valid & (lb != la)
    s.metrics = {
        "Area changed (ha)": (round(_ha(int(changed.sum()), pixel_area_m2), 1), None),
        "Area changed (%)": (round(100 * changed.sum() / max(valid.sum(), 1), 1), None),
        "Vegetation lost (ha)": (round(_ha(int((valid & np.isin(lb, [3, 4]) & np.isin(la, [1, 2])).sum()), pixel_area_m2), 1), None),
        "Vegetation gained (ha)": (round(_ha(int((valid & np.isin(lb, [1, 2]) & np.isin(la, [3, 4])).sum()), pixel_area_m2), 1), None),
    }
    names = [LAND_CLASSES[k][0] for k in range(1, 5)]
    mat = np.zeros((4, 4))
    for i in range(1, 5):
        for j in range(1, 5):
            mat[i - 1, j - 1] = _ha(int((valid & (lb == i) & (la == j)).sum()), pixel_area_m2)
    tm = pd.DataFrame(mat.round(1), index=[f"From: {n}" for n in names], columns=[f"To: {n}" for n in names])
    s.tables["Transition matrix (ha)"] = tm
    tb = class_table(lb, LAND_CLASSES, pixel_area_m2).rename(columns={"Area (ha)": "Before (ha)", "Share (%)": "Before (%)"})
    ta = class_table(la, LAND_CLASSES, pixel_area_m2).rename(columns={"Area (ha)": "After (ha)", "Share (%)": "After (%)"})
    s.tables["Land cover"] = tb.merge(ta, on="Class")
    # biggest transitions
    pairs = [(mat[i, j], names[i], names[j]) for i in range(4) for j in range(4) if i != j]
    pairs.sort(reverse=True)
    for ha, a, b in pairs[:3]:
        if ha > 0:
            s.notes.append(f"{ha:,.1f} ha changed from {a.lower()} to {b.lower()}.")
    s.notes.append("Classes come from spectral rules (NDVI, MNDWI). Seasonal differences, such as harvest, also show as change – pick the same season in both periods for land-use change.")
    return s, lb, la


# ----------------------------------------------------------------------------
# Water-body status incl. algae-covered ponds
# ----------------------------------------------------------------------------
WATER_STATUS = {
    0: ("Not a water body", "#00000000"),
    1: ("Clear open water", "#1f6fd1"),
    2: ("Turbid water", "#b08a4e"),
    3: ("Algal bloom in water", "#7fd13b"),
    4: ("Covered by floating algae / weeds", "#00a86b"),
    5: ("Now vegetated land (infilled / crop)", "#c9b458"),
    6: ("Dried / bare bed", "#e8452c"),
}
ALGAE_PARAMS = {"occ_thr": 60, "bloom_ndci": 0.10, "bloom_fai": 0.02, "cover_ndvi": 0.25,
                "cover_swir": 0.15, "turbid_ndti": 0.0, "min_pixels": 3}


def water_extent(before: dict, after: dict, occurrence: np.ndarray | None = None, occ_thr=None) -> np.ndarray:
    """Where a water body is (or normally is): water in either period, or
    JRC Global Surface Water occurrence ≥ occ_thr % (1984–2021)."""
    occ_thr = ALGAE_PARAMS["occ_thr"] if occ_thr is None else occ_thr
    ref = water_mask(before) | water_mask(after)
    if occurrence is not None:
        o = np.nan_to_num(occurrence.astype("float32"), nan=0)
        ref |= (o >= occ_thr) & (o <= 100)
    return ref


def waterbody_status(before: dict, after: dict, bands_after: dict, occurrence=None, p: dict | None = None) -> np.ndarray:
    """Per-pixel condition of every water body in the *after* period."""
    p = {**ALGAE_PARAMS, **(p or {})}
    ref = water_extent(before, after, occurrence, p["occ_thr"])
    wa = water_mask(after)
    nd, swir = after["NDVI"], bands_after["B11"]
    ndci, fai, ndti = after["NDCI"], after["FAI"], after["NDTI"]
    st = np.zeros(nd.shape, dtype="uint8")
    valid = ref & np.isfinite(nd)
    st[valid & wa] = 1
    st[valid & wa & (np.nan_to_num(ndti, nan=-1) > p["turbid_ndti"])] = 2
    bloom = (np.nan_to_num(ndci, nan=-1) >= p["bloom_ndci"]) | (np.nan_to_num(fai, nan=-1) >= p["bloom_fai"])
    st[valid & wa & bloom] = 3
    notw = valid & ~wa
    veg = notw & (nd >= p["cover_ndvi"])
    wet = np.nan_to_num(swir, nan=1) < p["cover_swir"]          # water under the canopy keeps SWIR low
    st[veg & wet] = 4
    st[veg & ~wet] = 5
    st[notw & (nd < p["cover_ndvi"])] = 6
    return st


def pond_inventory(status: np.ndarray, after: dict, scene, min_pixels=None) -> pd.DataFrame:
    """One row per water body (connected pixels) with its algae share and status."""
    from scipy import ndimage

    min_pixels = ALGAE_PARAMS["min_pixels"] if min_pixels is None else min_pixels
    lab, n = ndimage.label(status > 0, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame()
    idx = np.arange(1, n + 1)
    counts = {k: ndimage.sum(status == k, lab, idx) for k in range(1, 7)}
    total = ndimage.sum(status > 0, lab, idx)
    cy, cx = np.array(ndimage.center_of_mass(status > 0, lab, idx)).T
    ndci_m = ndimage.mean(np.nan_to_num(after["NDCI"]), lab, idx)
    lon = lat = [np.nan] * n
    if getattr(scene, "transform", None) is not None:
        from pyproj import Transformer
        xs, ys = scene.transform * (cx + 0.5, cy + 0.5)
        lon, lat = Transformer.from_crs(scene.crs, 4326, always_xy=True).transform(xs, ys)
    rows = []
    px_ha = scene.pixel_area_m2 / 10_000
    for i in range(n):
        t = total[i]
        if t < min_pixels:
            continue
        pct = {k: 100 * counts[k][i] / t for k in counts}
        algae = pct[3] + pct[4]
        if pct[4] >= 50:
            label = "Algae-covered"
        elif pct[3] >= 50:
            label = "Algal bloom"
        elif algae >= 20:
            label = "Partly algae-covered"
        elif pct[5] + pct[6] >= 50:
            label = "Dried / infilled"
        elif pct[2] >= 50:
            label = "Turbid"
        else:
            label = "Clear"
        rows.append({"ID": i + 1, "Status": label, "Area (ha)": round(t * px_ha, 2),
                     "Algae (%)": round(algae, 1), "Surface covered (%)": round(pct[4], 1),
                     "Bloom in water (%)": round(pct[3], 1), "Open water (%)": round(pct[1] + pct[2] + pct[3], 1),
                     "Dried/infilled (%)": round(pct[5] + pct[6], 1), "Mean NDCI": round(float(ndci_m[i]), 3),
                     "Lat": round(float(lat[i]), 5), "Lon": round(float(lon[i]), 5)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Algae (%)", "Area (ha)"], ascending=False).reset_index(drop=True)
    return df


POND_COLORS = {"Algae-covered": "#00a86b", "Algal bloom": "#7fd13b", "Partly algae-covered": "#f5a623",
               "Dried / infilled": "#e8452c", "Turbid": "#b08a4e", "Clear": "#1f6fd1"}


def algae_summary(status: np.ndarray, ponds: pd.DataFrame, pixel_area_m2: float) -> Summary:
    s = Summary("Algae in ponds & lakes")
    wb = status > 0
    ha = lambda m: _ha(int(m.sum()), pixel_area_m2)
    algae = np.isin(status, [3, 4])
    n_alg = int(ponds["Status"].isin(["Algae-covered", "Algal bloom", "Partly algae-covered"]).sum()) if len(ponds) else 0
    s.metrics = {
        "Water bodies found": (len(ponds), None),
        "With algae": (n_alg, None),
        "Algae area (ha)": (round(ha(algae), 1), None),
        "Algae share of water (%)": (round(100 * algae.sum() / max(wb.sum(), 1), 1), None),
    }
    s.tables["Water-body surface status"] = class_table(status, WATER_STATUS, pixel_area_m2)
    if n_alg:
        s.notes.append(f"{n_alg} water bodies have algae or floating weeds on at least 20% of their surface – see the pond list and the map.")
    if ha(status == 4) > 0:
        s.notes.append("'Covered by floating algae / weeds' is green on top with low SWIR (water underneath). "
                       "Water hyacinth, duckweed and algal mats look alike at 10 m – check on the ground.")
    if ha(status == 5) > 0:
        s.notes.append("'Now vegetated land' means a former water area that is green with dry-land SWIR – infilling, "
                       "or crops on seasonally flooded land (common in haors and beels).")
    return s
