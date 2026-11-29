"""Interactive map building: base maps, reference overlays and result overlays."""
from __future__ import annotations

import numpy as np

BASEMAPS = {
    "Satellite (Esri World Imagery)": dict(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri — Maxar, Earthstar Geographics"),
    "Sentinel-2 cloudless 2020 (EOX)": dict(
        tiles="https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/g/{z}/{y}/{x}.jpg",
        attr="Sentinel-2 cloudless – s2maps.eu by EOX IT Services GmbH (modified Copernicus Sentinel data 2020)",
        max_native_zoom=15),
    "Streets (OpenStreetMap)": dict(tiles="OpenStreetMap", attr=None),
    "Topographic (Esri)": dict(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri"),
    "Terrain (OpenTopoMap)": dict(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="© OpenStreetMap contributors, SRTM | © OpenTopoMap (CC-BY-SA)", max_native_zoom=17),
    "Light (CARTO)": dict(tiles="cartodbpositron", attr=None),
    "Dark (CARTO)": dict(tiles="cartodbdark_matter", attr=None),
}

TILE_OVERLAYS = {
    "Place names & roads": dict(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attr="© Esri"),
    "Historic surface water 1984–2021 (JRC)": dict(
        tiles="https://storage.googleapis.com/global-surface-water/tiles2021/occurrence/{z}/{x}/{y}.png",
        attr="JRC Global Surface Water (Pekel et al. 2016), EC JRC/Google", max_native_zoom=13),
}

ADMIN_STYLE = {
    "division": dict(color="#ffd400", weight=3),
    "district": dict(color="#ff7a1a", weight=2),
    "upazila": dict(color="#ffffff", weight=1, dashArray="3"),
}


def new_map(center, zoom, basemap: str, overlays: list[str] | None = None, height_hint=None):
    import folium

    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    for name, cfg in BASEMAPS.items():
        kw = {k: v for k, v in cfg.items() if k not in ("tiles", "attr")}
        folium.TileLayer(cfg["tiles"], attr=cfg["attr"], name=name, show=(name == basemap),
                         overlay=False, control=True, max_zoom=20, **kw).add_to(m)
    for name, cfg in TILE_OVERLAYS.items():
        kw = {k: v for k, v in cfg.items() if k not in ("tiles", "attr")}
        folium.TileLayer(cfg["tiles"], attr=cfg["attr"], name=name, overlay=True,
                         show=name in (overlays or []), max_zoom=20, opacity=0.8, **kw).add_to(m)
    return m


def add_admin(m, level: str, geojson: dict, show: bool):
    import folium

    style = ADMIN_STYLE[level]
    folium.GeoJson(geojson, name=f"Boundaries – {level}s", show=show,
                   style_function=lambda _f, s=style: {**s, "fill": False},
                   tooltip=folium.GeoJsonTooltip(["name"], labels=False)).add_to(m)


def add_aoi(m, geom, name="Area of interest"):
    import folium
    from shapely.geometry import mapping

    folium.GeoJson(mapping(geom), name=name,
                   style_function=lambda _f: {"color": "#00e5ff", "weight": 3, "fillOpacity": 0.05}).add_to(m)


def add_places(m, places: dict, show=False):
    import folium

    fg = folium.FeatureGroup(name="Known places", show=show)
    for cat, items in places.items():
        for name, (lat, lon, _r) in items.items():
            folium.CircleMarker([lat, lon], radius=5, color="#ffffff", weight=1, fill=True,
                                fill_color="#1f6fd1" if cat.startswith(("Water", "Fish")) else "#2e7d32",
                                fill_opacity=0.9, tooltip=f"{name} – {cat}").add_to(fg)
    fg.add_to(m)


def finish(m, bounds=None):
    import folium
    from folium.plugins import Fullscreen, MeasureControl, MousePosition

    folium.LayerControl(collapsed=False, position="topright").add_to(m)
    Fullscreen().add_to(m)
    MeasureControl(primary_length_unit="kilometers", primary_area_unit="hectares").add_to(m)
    MousePosition(position="bottomleft", separator=" , ", prefix="Lat, Lon:",
                  lat_formatter="function(n){return n.toFixed(5)}",
                  lng_formatter="function(n){return n.toFixed(5)}").add_to(m)
    if bounds is not None:
        w, s, e, n = bounds
        m.fit_bounds([[s, w], [n, e]])
    return m


# ----------------------------------------------------------------------------
# Raster result overlays
# ----------------------------------------------------------------------------
def _hex_rgba(h: str):
    h = h.lstrip("#")
    a = int(h[6:8], 16) if len(h) == 8 else 255
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def colorize_classes(arr: np.ndarray, legend: dict, hide_zero=True) -> np.ndarray:
    out = np.zeros(arr.shape + (4,), "uint8")
    for k, (_n, col) in legend.items():
        if hide_zero and k == 0:
            continue
        out[arr == k] = _hex_rgba(col)
    return out


def colorize_continuous(arr: np.ndarray, cmap: str, vmin: float, vmax: float, mask=None) -> np.ndarray:
    import matplotlib

    cm = matplotlib.colormaps[cmap]
    norm = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
    rgba = (cm(np.nan_to_num(norm)) * 255).astype("uint8")
    hide = ~np.isfinite(arr) if mask is None else (~np.isfinite(arr) | ~mask)
    rgba[hide, 3] = 0
    return rgba


def colorize_rgb(rgb01: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(rgb01.shape[:2] + (4,), "uint8")
    out[..., :3] = (np.clip(rgb01, 0, 1) * 255).astype("uint8")
    out[..., 3] = np.where(valid, 255, 0)
    return out


def to_wgs84(rgba: np.ndarray, crs: str, transform, max_px: int = 1400):
    """Reproject an RGBA image from the scene grid to lon/lat. Returns (img, bounds[[s,w],[n,e]])."""
    from rasterio.enums import Resampling
    from rasterio.transform import array_bounds
    from rasterio.warp import calculate_default_transform, reproject

    h, w = rgba.shape[:2]
    left, bottom, right, top = array_bounds(h, w, transform)
    dst_t, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h, left, bottom, right, top)
    scale = max(dw, dh) / max_px
    if scale > 1:
        dw, dh = int(dw / scale), int(dh / scale)
        dst_t, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h, left, bottom, right, top,
                                                    dst_width=dw, dst_height=dh)
    out = np.zeros((4, dh, dw), "uint8")
    for b in range(4):
        reproject(rgba[..., b], out[b], src_transform=transform, src_crs=crs, dst_transform=dst_t,
                  dst_crs="EPSG:4326", resampling=Resampling.nearest)
    w_, s_, e_, n_ = array_bounds(dh, dw, dst_t)   # (west, south, east, north)
    return np.moveaxis(out, 0, -1), [[s_, w_], [n_, e_]]


def add_raster(m, rgba, scene, name, opacity=0.8, show=False):
    import folium

    img, bounds = to_wgs84(rgba, scene.crs, scene.transform)
    folium.raster_layers.ImageOverlay(img, bounds=bounds, name=name, opacity=opacity, show=show,
                                      mercator_project=True, interactive=False, zindex=5).add_to(m)
    return bounds


def add_ponds(m, ponds, colors: dict, show=True):
    import folium

    fg = folium.FeatureGroup(name="Ponds & lakes (status markers)", show=show)
    for _, r in ponds.iterrows():
        if not np.isfinite(r["Lat"]):
            continue
        html = (f"<b>Water body {int(r['ID'])}: {r['Status']}</b><br>Area {r['Area (ha)']} ha<br>"
                f"Algae {r['Algae (%)']}% (covered {r['Surface covered (%)']}%, bloom {r['Bloom in water (%)']}%)<br>"
                f"Open water {r['Open water (%)']}% · dried/infilled {r['Dried/infilled (%)']}%<br>"
                f"{r['Lat']}, {r['Lon']}")
        folium.CircleMarker([r["Lat"], r["Lon"]], radius=max(4, min(14, 3 + r["Area (ha)"] ** 0.5)),
                            color="#ffffff", weight=1.5, fill=True, fill_color=colors.get(r["Status"], "#999"),
                            fill_opacity=0.95, tooltip=f"#{int(r['ID'])} {r['Status']} – algae {r['Algae (%)']}%",
                            popup=folium.Popup(html, max_width=280)).add_to(fg)
    fg.add_to(m)


def legend_html(title: str, legend: dict, skip_zero=True) -> str:
    items = "".join(
        f"<span style='display:inline-flex;align-items:center;margin:2px 12px 2px 0'>"
        f"<span style='width:14px;height:14px;border-radius:3px;background:{c[:7]};margin-right:6px;"
        f"border:1px solid #0003'></span>{n}</span>"
        for k, (n, c) in legend.items() if not (skip_zero and k == 0))
    return f"<div style='font-size:14px;margin:4px 0 10px'><b>{title}:</b> {items}</div>"


def add_hotspots(m, df, colors: dict, show=True):
    import folium

    fg = folium.FeatureGroup(name="Change hotspots", show=show)
    for _, r in df.iterrows():
        if not np.isfinite(r["Lat"]):
            continue
        html = (f"<b>#{int(r['ID'])} {r['Change']}</b><br>{r['Area (ha)']} ha · {r['When']}<br>"
                f"{r['From']} → {r['To']}<br>{r['Lat']}, {r['Lon']}")
        folium.CircleMarker([r["Lat"], r["Lon"]], radius=max(4, min(14, 3 + r["Area (ha)"] ** 0.5)),
                            color="#ffffff", weight=1.5, fill=True, fill_color=colors.get(r["Change"], "#888")[:7],
                            fill_opacity=0.95, tooltip=f"#{int(r['ID'])} {r['Change']} – {r['When']}",
                            popup=folium.Popup(html, max_width=280)).add_to(fg)
    fg.add_to(m)
