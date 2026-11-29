"""GeoWatch Bangladesh – satellite monitoring of land change, crops, lakes and
algae-covered ponds.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from shapely import wkt
from shapely.geometry import mapping

from geowatch import analysis as A
from geowatch import aoi as G
from geowatch import data as D
from geowatch import indices as I
from geowatch import mapping as M
from geowatch import timeseries as TS

st.set_page_config(page_title="GeoWatch Bangladesh", page_icon="🛰️", layout="wide")
MAX_AREA_KM2 = 7000
ss = st.session_state
ss.setdefault("points", [])
ss.setdefault("circle_center", (24.58, 90.39))
ss.setdefault("search_results", [])


def auto_resolution(area):
    return 10 if area < 120 else 20 if area < 600 else 30 if area < 2000 else 60


# ----------------------------------------------------------------------------
# Sidebar – data source, area, dates, layers, thresholds
# ----------------------------------------------------------------------------
st.sidebar.title("🛰️ GeoWatch Bangladesh")
mode = st.sidebar.radio("Data source", ["Sentinel-2 (live)", "Demo scene (offline)"], horizontal=True,
                        help="Live mode downloads Sentinel-2 imagery from Microsoft Planetary Computer (free).")
live = mode.startswith("Sentinel")
analysis = st.sidebar.radio("Analysis", ["Compare two dates", "Change over time"], horizontal=True,
                            help="Change over time builds one image per month/quarter/season/year and finds any "
                                 "lasting change in the area: vegetation, buildings, water, algae.")
ts_mode = analysis == "Change over time"

st.sidebar.subheader("1 · Area of interest")
METHODS = ["Administrative area", "Known place", "Search place name", "Circle (centre + radius)",
           "Polygon from points", "Draw on map", "Upload GeoJSON"]
method = st.sidebar.selectbox("Select area by", METHODS, disabled=not live)
geom, aoi_label, click_mode = None, "", None

if live:
    if method == "Administrative area":
        level = st.sidebar.radio("Level", ["Division", "District", "Upazila / thana"], index=1, horizontal=True)
        div = st.sidebar.selectbox("Division", G.divisions(), index=G.divisions().index("Mymensingh"))
        if level == "Division":
            geom, aoi_label = G.admin_geometry("division", div), f"{div} Division"
        else:
            dist = st.sidebar.selectbox("District (zila)", G.districts(div))
            if level == "District":
                geom, aoi_label = G.admin_geometry("district", dist), f"{dist} District"
            else:
                upz = st.sidebar.selectbox("Upazila / thana", G.upazilas(dist))
                geom, aoi_label = G.admin_geometry("upazila", upz, dist), f"{upz}, {dist}"

    elif method == "Known place":
        cat = st.sidebar.selectbox("Category", list(G.PLACES))
        place = st.sidebar.selectbox("Place", list(G.PLACES[cat]))
        lat, lon, r = G.PLACES[cat][place]
        radius = st.sidebar.slider("Radius (km)", 0.2, 25.0, float(r), 0.1)
        geom, aoi_label = G.circle(lat, lon, radius), f"{place} (r = {radius:g} km)"
        st.sidebar.caption("Centres are approximate – increase the radius or draw your own area if needed.")

    elif method == "Search place name":
        q = st.sidebar.text_input("Place in Bangladesh", placeholder="e.g. Baikka Beel, Gazipur, Hakaluki")
        if st.sidebar.button("Search", width="stretch") and q.strip():
            try:
                ss.search_results = G.search_place(q.strip())
                if not ss.search_results:
                    st.sidebar.warning("No matches. Try another spelling.")
            except Exception as e:
                st.sidebar.error(f"Search failed: {e}")
        if ss.search_results:
            names = [r["name"] for r in ss.search_results]
            pick = st.sidebar.selectbox("Result", names)
            r = ss.search_results[names.index(pick)]
            use_poly = r["geometry"] is not None and st.sidebar.checkbox("Use the place's outline", value=True)
            if use_poly:
                geom = r["geometry"]
            else:
                radius = st.sidebar.slider("Radius (km)", 0.2, 25.0, 2.0, 0.1)
                geom = G.circle(r["lat"], r["lon"], radius)
            aoi_label = pick.split(",")[0]
        st.sidebar.caption("Search by OpenStreetMap Nominatim.")

    elif method == "Circle (centre + radius)":
        click_mode = "circle"
        c1, c2 = st.sidebar.columns(2)
        lat = c1.number_input("Centre lat", value=float(ss.circle_center[0]), format="%.5f")
        lon = c2.number_input("Centre lon", value=float(ss.circle_center[1]), format="%.5f")
        ss.circle_center = (lat, lon)
        radius = st.sidebar.slider("Radius (km)", 0.1, 30.0, 2.0, 0.1)
        geom, aoi_label = G.circle(lat, lon, radius), f"Circle {lat:.4f}, {lon:.4f} (r = {radius:g} km)"
        st.sidebar.caption("Tip: click the map to move the centre.")

    elif method == "Polygon from points":
        click_mode = "points"
        txt = st.sidebar.text_area("Points – one 'lat, lon' per line",
                                   value="\n".join(f"{a:.5f}, {b:.5f}" for a, b in ss.points), height=140,
                                   placeholder="24.5800, 90.3700\n24.6000, 90.4100\n24.5600, 90.4200")
        ss.points = G.parse_points(txt)
        b1, b2 = st.sidebar.columns(2)
        if b1.button("Undo last", width="stretch") and ss.points:
            ss.points.pop()
            st.rerun()
        if b2.button("Clear", width="stretch"):
            ss.points = []
            st.rerun()
        st.sidebar.caption(f"{len(ss.points)} points. Click the map to add points in order around the area.")
        if len(ss.points) >= 3:
            try:
                geom, aoi_label = G.polygon_from_points(ss.points), f"Polygon of {len(ss.points)} points"
            except ValueError as e:
                st.sidebar.error(str(e))

    elif method == "Draw on map":
        st.sidebar.caption("Use the drawing tools on the map: rectangle, polygon, circle, or a marker "
                           "(a marker makes a circle with the radius below).")
        marker_r = st.sidebar.slider("Radius for markers (km)", 0.2, 20.0, 1.0, 0.1)
        drawn = ss.get("drawn")
        if drawn:
            if (drawn.get("geometry") or {}).get("type") == "Point" and not (drawn.get("properties") or {}).get("radius"):
                drawn = {**drawn, "properties": {"radius": marker_r * 1000}}
            geom, aoi_label = G.from_drawing(drawn), "Drawn area"

    elif method == "Upload GeoJSON":
        up = st.sidebar.file_uploader("GeoJSON file (WGS84)", type=["geojson", "json"])
        if up is not None:
            try:
                geom, aoi_label = G.from_geojson(up.getvalue().decode("utf-8")), up.name
            except Exception as e:
                st.sidebar.error(f"Could not read the file: {e}")
else:
    st.sidebar.caption("The demo scene is a synthetic area near Trishal, Mymensingh.")

today = date.today()
if live and ts_mode:
    st.sidebar.subheader("2 · Time frame")
    c1, c2 = st.sidebar.columns(2)
    ts_start = c1.date_input("From", date(today.year - 4, 12, 1))
    ts_end = c2.date_input("To", today)
    interval = st.sidebar.selectbox("One image per", D.INTERVALS,
                                    help="Dry-season composites avoid monsoon cloud and crop-cycle noise. "
                                         "Quarterly or monthly show seasonal change but need more images.")
    max_cloud = st.sidebar.slider("Max cloud cover (%)", 5, 80, 40)
    res_choice = st.sidebar.select_slider("Pixel size", ["Auto", 10, 20, 30, 60], value="Auto")
    use_jrc = st.sidebar.checkbox("Include historic water (JRC)", value=True)
    use_cropland = False
if ts_mode:
    if not live:
        st.sidebar.subheader("2 · Time frame")
        st.sidebar.caption("Demo: 16 quarterly images, 2023 Q1 – 2026 Q4.")
    persist = st.sidebar.slider("A change must last (periods)", 1, 4, 2,
                                help="Ignores one-off differences such as a single harvest or a cloudy image.")
    min_patch = st.sidebar.slider("Smallest change patch (pixels)", 3, 50, 10)
if live and not ts_mode:
    st.sidebar.subheader("2 · Time periods")
    st.sidebar.caption("Clearest skies: November–March. Monsoon (June–October) images are often cloudy.")
    b1, b2 = st.sidebar.columns(2)
    before_start = b1.date_input("Before – from", today - timedelta(days=365 + 60))
    before_end = b2.date_input("Before – to", today - timedelta(days=365))
    a1, a2 = st.sidebar.columns(2)
    after_start = a1.date_input("After – from", today - timedelta(days=60))
    after_end = a2.date_input("After – to", today)
    max_cloud = st.sidebar.slider("Max cloud cover (%)", 5, 80, 40)
    res_choice = st.sidebar.select_slider("Pixel size", ["Auto", 10, 20, 30, 60], value="Auto",
                                          help="10 m is best for small ponds; larger pixels are faster for big areas.")
    use_cropland = st.sidebar.checkbox("Crops: only ESA WorldCover cropland", value=True)
    use_jrc = st.sidebar.checkbox("Water: include historic water (JRC)", value=True,
                                  help="Finds ponds that were already covered by algae/weeds in both periods.")

st.sidebar.subheader("3 · Map layers")
basemap = st.sidebar.selectbox("Base map", list(M.BASEMAPS))
tile_over = st.sidebar.multiselect("Reference overlays", list(M.TILE_OVERLAYS), default=["Place names & roads"])
admin_show = st.sidebar.multiselect("Boundaries shown", ["division", "district", "upazila"], default=["district"])
show_places = st.sidebar.checkbox("Known places markers", value=False)
st.sidebar.caption("Every layer can also be switched on/off in the map's layer box.")

with st.sidebar.expander("Thresholds – water, vegetation, algae"):
    A.WATER_MNDWI = st.slider("Water: MNDWI above", -0.3, 0.4, 0.0, 0.05)
    A.DENSE_NDVI = st.slider("Dense vegetation: NDVI above", 0.3, 0.8, 0.5, 0.05)
    A.SPARSE_NDVI = st.slider("Sparse vegetation: NDVI above", 0.05, 0.4, 0.2, 0.05)
    A.ALGAE_PARAMS["bloom_ndci"] = st.slider("Bloom: NDCI above", 0.0, 0.3, 0.10, 0.01)
    A.ALGAE_PARAMS["bloom_fai"] = st.slider("Bloom: FAI above", -0.02, 0.08, 0.02, 0.005)
    A.ALGAE_PARAMS["cover_ndvi"] = st.slider("Floating cover: NDVI above", 0.1, 0.6, 0.25, 0.05)
    A.ALGAE_PARAMS["cover_swir"] = st.slider("Floating cover: SWIR (B11) below", 0.05, 0.3, 0.15, 0.01,
                                             help="Plants floating on water keep SWIR low; crops on dry land are higher.")
    A.ALGAE_PARAMS["occ_thr"] = st.slider("Historic water: JRC occurrence ≥ (%)", 10, 100, 60, 5)
    A.ALGAE_PARAMS["min_pixels"] = st.slider("Smallest pond (pixels)", 1, 20, 3)

# ----------------------------------------------------------------------------
# Area map
# ----------------------------------------------------------------------------
st.title("Land, crop, lake & pond-algae monitoring – Bangladesh")


def base_map(center, zoom, draw=False):
    m = M.new_map(center, zoom, basemap, tile_over)
    for lvl in ("division", "district", "upazila"):
        M.add_admin(m, lvl, G.admin_layer(lvl), show=lvl in admin_show)
    M.add_places(m, G.PLACES, show=show_places)
    if draw:
        from folium.plugins import Draw
        Draw(draw_options={"polyline": False, "circlemarker": False, "rectangle": True, "polygon": True,
                           "circle": True, "marker": True}, edit_options={"edit": False}).add_to(m)
    return m




# ----------------------------------------------------------------------------
# Results-map selection: inspect a point or draw a shape, then zoom to it
# ----------------------------------------------------------------------------
def selection_controls(key):
    c1, c2 = st.columns([3, 1])
    mode = c1.radio("Click on the map to", ["Inspect a point", "Draw a circle, rectangle or polygon"],
                    horizontal=True, key=f"{key}_mode")
    if ss.get(f"{key}_sel") and c2.button("Clear selection", key=f"{key}_clear", width="stretch"):
        ss.pop(f"{key}_sel", None)
        st.rerun()
    return mode.startswith("Inspect")


def add_selection(m, key):
    import folium
    sel = ss.get(f"{key}_sel")
    if not sel:
        return None
    if sel["kind"] == "point":
        folium.CircleMarker([sel["lat"], sel["lon"]], radius=9, color="#ff2d95", weight=3, fill=False,
                            tooltip="Selected point").add_to(m)
        folium.CircleMarker([sel["lat"], sel["lon"]], radius=2, color="#ff2d95", fill=True).add_to(m)
    else:
        folium.GeoJson(mapping(wkt.loads(sel["wkt"])), name="Selected area",
                       style_function=lambda _f: {"color": "#ff2d95", "weight": 3, "dashArray": "6 4",
                                                  "fillOpacity": 0.06}).add_to(m)
    return sel


def selection_bounds(sel):
    if not sel:
        return None
    if sel["kind"] == "point":
        d = 0.006
        return (sel["lon"] - d, sel["lat"] - d, sel["lon"] + d, sel["lat"] + d)
    w, s_, e, n = wkt.loads(sel["wkt"]).bounds
    pw, ph = max((e - w) * 0.15, 0.002), max((n - s_) * 0.15, 0.002)
    return (w - pw, s_ - ph, e + pw, n + ph)


def show_selectable_map(m, key, inspect, height=620):
    from folium.plugins import Draw
    from streamlit_folium import st_folium
    if not inspect:
        Draw(draw_options={"polyline": False, "circlemarker": False, "marker": False, "rectangle": True,
                           "polygon": True, "circle": True}, edit_options={"edit": False}).add_to(m)
    out = st_folium(m, height=height, use_container_width=True, key=f"{key}_{'i' if inspect else 'd'}",
                    returned_objects=["last_clicked"] if inspect else ["last_active_drawing"]) or {}
    if inspect:
        clk = out.get("last_clicked")
        if clk and clk != ss.get(f"{key}_lastclk"):
            ss[f"{key}_lastclk"] = clk
            ss[f"{key}_sel"] = {"kind": "point", "lat": clk["lat"], "lon": clk["lng"]}
            st.rerun()
    else:
        d = out.get("last_active_drawing")
        if d and d != ss.get(f"{key}_lastdraw"):
            ss[f"{key}_lastdraw"] = d
            ss[f"{key}_sel"] = {"kind": "shape", "wkt": G.from_drawing(d).wkt}
            st.rerun()


def sel_pixel(sel, scene):
    try:
        r, c = TS.latlon_to_pixel(scene, sel["lat"], sel["lon"])
    except Exception:
        return None
    h, w = next(iter(scene.bands.values())).shape
    return (r, c) if 0 <= r < h and 0 <= c < w else None


def chips(scenes_, captions, row, col, metres=500, ncols=8):
    half = int(metres / scenes_[0].resolution)
    h, w = next(iter(scenes_[0].bands.values())).shape
    r0, r1, c0, c1 = max(0, row - half), min(h, row + half), max(0, col - half), min(w, col + half)
    cols = st.columns(min(ncols, len(scenes_)))
    for i, sc_ in enumerate(scenes_):
        img = I.true_color({b: v[r0:r1, c0:c1] for b, v in sc_.bands.items()})
        rr, cc = row - r0, col - c0
        img[max(0, rr - 2):rr + 3, max(0, cc - 2):cc + 3] = [1, 0.18, 0.58]
        cols[i % len(cols)].image(img, caption=captions[i], width="stretch", clamp=True)


def ponds_in(df, g):
    from shapely.geometry import Point
    if df is None or not len(df):
        return df
    return df[[g.contains(Point(lo, la)) if np.isfinite(la) else False for la, lo in zip(df["Lat"], df["Lon"])]]

resolution = 20
if live:
    import folium
    from streamlit_folium import st_folium

    if geom is not None:
        c = geom.centroid
        m = base_map([c.y, c.x], 11, draw=(method == "Draw on map"))
        M.add_aoi(m, geom)
        M.finish(m, geom.bounds)
    else:
        m = base_map(G.BD_CENTER, 7, draw=(method == "Draw on map"))
        M.finish(m)
    for p in ss.points if method == "Polygon from points" else []:
        folium.CircleMarker([p[0], p[1]], radius=4, color="#00e5ff", fill=True).add_to(m)
    out = st_folium(m, height=520, use_container_width=True, key=f"aoi_{method}",
                    returned_objects=["last_clicked", "last_active_drawing"]) or {}
    clk = out.get("last_clicked")
    if clk and clk != ss.get("_last_click"):
        ss._last_click = clk
        if click_mode == "circle":
            ss.circle_center = (clk["lat"], clk["lng"])
            st.rerun()
        elif click_mode == "points":
            ss.points.append((clk["lat"], clk["lng"]))
            st.rerun()
    if method == "Draw on map" and out.get("last_active_drawing") and out["last_active_drawing"] != ss.get("drawn"):
        ss.drawn = out["last_active_drawing"]
        st.rerun()

    if geom is not None:
        area = G.area_km2(geom)
        resolution = auto_resolution(area) if res_choice == "Auto" else int(res_choice)
        c = geom.centroid
        where = G.locate_admin(c.x, c.y)
        where_txt = f" · centre in {where['name']}, {where['district']} ({where['division']})" if where else ""
        st.markdown(f"**{aoi_label}** — {area:,.1f} km² · {resolution} m pixels{where_txt}")
        if area > MAX_AREA_KM2:
            st.error(f"The area is {area:,.0f} km². Choose a smaller area (≤ {MAX_AREA_KM2:,} km²), "
                     "for example a district or upazila instead of a division.")
            geom = None
        elif area * 1e6 / resolution ** 2 > 12e6:
            st.warning("Large area at this pixel size – loading can take several minutes.")
    else:
        st.info("Choose an area in the sidebar.")

run = st.button("▶ Run analysis", type="primary", width="stretch", disabled=live and geom is None)


# ============================================================================
# Change over time (time series)
# ============================================================================
def geotiff_bytes(arr, scene):
    import rasterio
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                      dtype="uint8" if arr.dtype == bool else arr.dtype.name, crs=scene.crs,
                      transform=scene.transform, compress="deflate") as dst:
            dst.write(arr.astype(dst.dtypes[0]), 1)
        return mem.read()


if ts_mode:
    @st.cache_data(show_spinner=False, max_entries=4)
    def get_ts_live(geom_wkt, start, end, interval, cloud, res, jrc):
        g = wkt.loads(geom_wkt)
        bbox = D.bbox_of(g)
        scenes, labels = D.load_timeseries(bbox, str(start), str(end), interval, cloud, res)
        h = min(s.bands["B04"].shape[0] for s in scenes)
        w = min(s.bands["B04"].shape[1] for s in scenes)
        inside = None
        for s in scenes:
            s.bands = {k: v[:h, :w] for k, v in s.bands.items()}
            inside = G.scene_mask(g, s) if inside is None else inside
            s.bands = {k: np.where(inside, v, np.nan).astype("float32") for k, v in s.bands.items()}
        occ = D.load_aux(bbox, scenes[-1])["water_occurrence"] if jrc else None
        return scenes, labels, occ

    @st.cache_data(show_spinner=False)
    def get_ts_demo():
        sc, lab, aux = D.demo_timeseries()
        return sc, lab, aux["water_occurrence"]

    if run:
        ss.go_ts = True
    if not ss.get("go_ts"):
        st.info("Pick an area and a time frame, then press **Run analysis**. "
                "Choose **Demo scene** to see a simulated 4-year example.")
        st.stop()
    try:
        with st.spinner("Downloading one cloud-free composite per period… (several minutes for long time frames)"
                        if live else "Building demo time series…"):
            if live:
                if geom is None:
                    st.stop()
                scenes, labels, occ = get_ts_live(geom.wkt, ts_start, ts_end, interval, max_cloud, resolution, use_jrc)
            else:
                scenes, labels, occ = get_ts_demo()
    except Exception as e:
        st.error(f"Could not load imagery: {e}")
        st.stop()
    if len(scenes) < 2:
        st.error("Fewer than two usable periods – widen the time frame or raise the cloud limit.")
        st.stop()

    res = TS.analyse(scenes, labels, persist, occ)
    hot = TS.hotspots(res, scenes[-1], min_patch)
    ref = scenes[-1]
    changed = res["ctype"] > 0
    valid_px = (res["cover"] > 0).any(0)
    ch_ha = changed.sum() * res["px_ha"]
    st.success(f"{len(labels)} periods: {labels[0]} → {labels[-1]} · {int(ref.resolution)} m pixels · "
               f"change must last {persist} period(s)")

    big = res["summary"].iloc[0] if len(res["summary"]) else None
    st.subheader(f"{ch_ha:,.0f} ha changed ({100 * changed.sum() / max(valid_px.sum(), 1):.1f}% of the area)"
                 + (f" – largest: {big['Change'].lower()} ({big['Area (ha)']:,.0f} ha)" if big is not None else ""))
    k1, k2, k3, k4 = st.columns(4)
    area = res["area"]
    k1.metric("Periods analysed", len(labels))
    k2.metric("Change patches", len(hot))
    k3.metric("Water area, last period (ha)", f"{area['Water'].iloc[-1]:,.0f}",
              f"{area['Water'].iloc[-1] - area['Water'].iloc[0]:+,.0f} since first")
    k4.metric("Vegetation, last period (ha)", f"{area['Vegetation / crops'].iloc[-1]:,.0f}",
              f"{area['Vegetation / crops'].iloc[-1] - area['Vegetation / crops'].iloc[0]:+,.0f} since first")

    tabs = st.tabs(["🗺️ Change map", "📈 Area over time", "🔥 Change hotspots", "📍 Point history", "⬇️ Export"])

    with tabs[0]:
        from streamlit_folium import st_folium

        c1, c2 = st.columns([2, 1])
        show_period = c1.select_slider("Image shown for period", labels, value=labels[-1])
        opacity = c2.slider("Layer opacity", 0.1, 1.0, 0.8, 0.05, key="ts_op")
        pi = labels.index(show_period)
        TLAYERS = {
            "Type of change": lambda: M.colorize_classes(res["ctype"], TS.CHANGE),
            "When it changed": lambda: M.colorize_continuous(res["when"].astype("float32"), "plasma", 0, len(labels) - 1,
                                                             mask=changed),
            "NDVI trend (greening / browning)": lambda: M.colorize_continuous(res["slope"], "PiYG", -0.05, 0.05),
            f"Cover – {labels[0]}": lambda: M.colorize_classes(res["cover"][0], TS.COVER),
            f"Cover – {show_period}": lambda: M.colorize_classes(res["cover"][pi], TS.COVER),
            f"True colour – {show_period}": lambda: M.colorize_rgb(I.true_color(scenes[pi].bands),
                                                                  np.isfinite(scenes[pi].bands["B04"])),
            f"True colour – {labels[0]}": lambda: M.colorize_rgb(I.true_color(scenes[0].bands),
                                                                 np.isfinite(scenes[0].bands["B04"])),
        }
        chosen = st.multiselect("Layers to add", list(TLAYERS),
                                default=[f"True colour – {show_period}", "Type of change"])
        inspect = selection_controls("tsmap")
        tm = base_map(G.BD_CENTER, 13)
        bounds = None
        if ref.transform is not None:
            for i, name in enumerate(chosen):
                bounds = M.add_raster(tm, TLAYERS[name](), ref, name, opacity, show=(i >= len(chosen) - 2))
        if live and geom is not None:
            M.add_aoi(tm, geom)
        if len(hot):
            M.add_hotspots(tm, hot, {v[0]: v[1] for v in TS.CHANGE.values()})
        sel = add_selection(tm, "tsmap")
        full = ((bounds[0][1], bounds[0][0], bounds[1][1], bounds[1][0]) if bounds
                else geom.bounds if live and geom is not None else None)
        M.finish(tm, selection_bounds(sel) or full)
        show_selectable_map(tm, "tsmap", inspect)
        st.markdown(M.legend_html("Type of change", TS.CHANGE), unsafe_allow_html=True)
        st.caption(f"'When it changed' runs from dark purple ({labels[0]}) to yellow ({labels[-1]}). "
                   "Zoom with the mouse wheel or +/−; the map zooms to your selection.")

        if sel and sel["kind"] == "point":
            px_ = sel_pixel(sel, ref)
            st.markdown(f"#### Selected point {sel['lat']:.5f}, {sel['lon']:.5f}")
            if px_ is None or not valid_px[px_]:
                st.warning("That point is outside the analysed area.")
            else:
                row, col = px_
                k = int(res["ctype"][row, col])
                st.markdown(f"**{TS.CHANGE[k][0]}**" + (f" – started {labels[res['when'][row, col]]}" if k else "")
                            + f" · cover went from **{TS.COVER[int(res['base'][row, col])][0].lower()}** to "
                              f"**{TS.COVER[int(res['final'][row, col])][0].lower()}**")
                hist = TS.point_history(res, row, col)
                st.line_chart(hist[["NDVI", "MNDWI"]], color=["#2e8b3a", "#1f6fd1"])
                st.caption("NDVI = greenness; MNDWI above 0 = water. Image timeline, 1 km around the point:")
                chips(scenes, labels, row, col)
        elif sel:
            g = wkt.loads(sel["wkt"])
            mk = G.scene_mask(g, ref) & valid_px
            st.markdown(f"#### Selected area: {mk.sum() * res['px_ha']:,.1f} ha")
            if not mk.any():
                st.warning("The shape does not overlap the analysed area.")
            else:
                chg = mk & (res["ctype"] > 0)
                hin = ponds_in(hot, g)
                a1, a2, a3 = st.columns(3)
                a1.metric("Changed", f"{chg.sum() * res['px_ha']:,.1f} ha", f"{100 * chg.sum() / mk.sum():.1f}% of selection",
                          delta_color="off")
                a2.metric("Change hotspots inside", len(hin))
                a3.metric("Periods", len(labels))
                rows_ = [{"Change": TS.CHANGE[k][0], "Area (ha)": round(((res["ctype"] == k) & mk).sum() * res["px_ha"], 1)}
                         for k in range(1, 10) if ((res["ctype"] == k) & mk).any()]
                cov = pd.DataFrame({TS.COVER[k][0]: [round(((c == k) & mk).sum() * res["px_ha"], 1) for c in res["cover"]]
                                    for k in range(1, 5)}, index=labels)
                c1, c2 = st.columns(2)
                c1.markdown("**Changes inside the shape**")
                c1.dataframe(pd.DataFrame(rows_), width="stretch", hide_index=True)
                c2.markdown("**Cover inside the shape per period (ha)**")
                c2.line_chart(cov, color=[TS.COVER[k][1] for k in range(1, 5)], height=240)
                if len(hin):
                    st.markdown("**Hotspots inside**")
                    st.dataframe(hin.drop(columns=["_row", "_col"]), width="stretch", hide_index=True)

    with tabs[1]:
        st.markdown("**Area of each cover type per period (ha)**")
        st.line_chart(area.drop(columns=["Cloud / no data (%)"]), color=[TS.COVER[k][1] for k in range(1, 5)])
        st.markdown("**When lasting changes started (ha per period)**")
        if len(res["by_period"].columns):
            bp = res["by_period"]
            colors = {v[0]: v[1][:7] for v in TS.CHANGE.values()}
            st.bar_chart(bp, color=[colors[c] for c in bp.columns])
        st.dataframe(area, width="stretch")
        cloudy = area[area["Cloud / no data (%)"] > 30].index.tolist()
        if cloudy:
            st.caption(f"Mostly cloudy: {', '.join(cloudy)}. Gaps are skipped when checking whether a change lasts.")

    with tabs[2]:
        if len(res["summary"]):
            st.markdown("**Summary by type of change**")
            st.dataframe(res["summary"], width="stretch", hide_index=True)
        if len(hot):
            types = st.multiselect("Show", sorted(hot["Change"].unique()), default=sorted(hot["Change"].unique()))
            view = hot[hot["Change"].isin(types)].drop(columns=["_row", "_col"])
            st.dataframe(view, width="stretch", hide_index=True)
            feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.Lon, r.Lat]},
                      "properties": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}}
                     for _, r in view.iterrows() if np.isfinite(r.Lat)]
            c1, c2 = st.columns(2)
            c1.download_button("Hotspots (CSV)", view.to_csv(index=False), "change_hotspots.csv", "text/csv",
                               width="stretch")
            c2.download_button("Hotspots (GeoJSON)", json.dumps({"type": "FeatureCollection", "features": feats}),
                               "change_hotspots.geojson", "application/geo+json", width="stretch")
        else:
            st.info("No lasting change patches found. Try a longer time frame or a smaller patch size.")

    with tabs[3]:
        c1, c2, c3 = st.columns([2, 1, 1])
        opts_ = ["Enter coordinates"] + [f"#{r.ID} {r.Change} – {r['Area (ha)']} ha ({r.When})" for _, r in hot.iterrows()]
        pick = c1.selectbox("Location", opts_, index=1 if len(hot) else 0)
        if pick == "Enter coordinates":
            lat = c2.number_input("Lat", value=float(hot.Lat.iloc[0]) if len(hot) else 24.59, format="%.5f")
            lon = c3.number_input("Lon", value=float(hot.Lon.iloc[0]) if len(hot) else 90.39, format="%.5f")
            try:
                row, col = TS.latlon_to_pixel(ref, lat, lon)
            except Exception:
                row, col = -1, -1
        else:
            r_ = hot.iloc[opts_.index(pick) - 1]
            row, col = int(r_["_row"]), int(r_["_col"])
        H_, W_ = res["ctype"].shape
        if 0 <= row < H_ and 0 <= col < W_:
            hist = TS.point_history(res, row, col)
            st.markdown(f"**{TS.CHANGE[int(res['ctype'][row, col])][0]}**"
                        + (f" – started {labels[res['when'][row, col]]}" if res["when"][row, col] >= 0 else ""))
            st.line_chart(hist[["NDVI", "MNDWI"]], color=["#2e8b3a", "#1f6fd1"])
            st.caption("NDVI = greenness; MNDWI above 0 = water.")
            st.markdown("**Image timeline (1 km around the point)**")
            half = int(500 / ref.resolution)
            r0, r1, c0, c1_ = max(0, row - half), min(H_, row + half), max(0, col - half), min(W_, col + half)
            cols = st.columns(min(8, len(labels)))
            for i, sc_ in enumerate(scenes):
                chip = I.true_color({b: v[r0:r1, c0:c1_] for b, v in sc_.bands.items()})
                cols[i % len(cols)].image(chip, caption=labels[i], width="stretch", clamp=True)
            st.dataframe(hist, width="stretch")
        else:
            st.warning("That point is outside the analysed area.")

    with tabs[4]:
        st.download_button("Area per period (CSV)", area.to_csv(), "area_over_time.csv", "text/csv")
        if ref.transform is not None:
            try:
                lay = {"change_type": res["ctype"], "change_period_index": res["when"],
                       "ndvi_trend": res["slope"].astype("float32"), "cover_first": res["cover"][0],
                       "cover_last": res["cover"][-1]}
                name = st.selectbox("GeoTIFF layer", list(lay))
                st.download_button(f"{name}.tif", geotiff_bytes(lay[name], ref), f"{name}.tif", "image/tiff")
                st.caption("change_type codes: " + "; ".join(f"{k} = {v[0]}" for k, v in TS.CHANGE.items())
                           + ". change_period_index: " + ", ".join(f"{i} = {l}" for i, l in enumerate(labels)) + ".")
            except ImportError:
                st.info("Install `rasterio` for GeoTIFF export.")
    st.stop()



# ----------------------------------------------------------------------------
# Loading (cached)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=6)
def get_live(geom_wkt, bs, be, as_, ae, cloud, res, cropland, jrc):
    g = wkt.loads(geom_wkt)
    bbox = D.bbox_of(g)
    before = D.load_sentinel2(bbox, str(bs), str(be), cloud, res, "Before")
    after = D.load_sentinel2(bbox, str(as_), str(ae), cloud, res, "After")
    h = min(before.bands["B04"].shape[0], after.bands["B04"].shape[0])
    w = min(before.bands["B04"].shape[1], after.bands["B04"].shape[1])
    for s in (before, after):
        s.bands = {k: v[:h, :w] for k, v in s.bands.items()}
    inside = G.scene_mask(g, after)
    for s in (before, after):
        s.bands = {k: np.where(inside, v, np.nan).astype("float32") for k, v in s.bands.items()}
    aux = D.load_aux(bbox, after) if (cropland or jrc) else {"cropland": None, "water_occurrence": None}
    if not cropland:
        aux["cropland"] = None
    if not jrc:
        aux["water_occurrence"] = None
    return before, after, aux


@st.cache_data(show_spinner=False)
def get_demo():
    return D.demo_scene()


if run:
    ss.go = True
if not ss.get("go"):
    st.info("Pick an area and two time periods, then press **Run analysis**. "
            "Choose **Demo scene** in the sidebar to see the app without downloading imagery.")
    st.stop()

try:
    with st.spinner("Searching and downloading Sentinel-2 imagery…" if live else "Building demo scene…"):
        if live:
            if geom is None:
                st.stop()
            before, after, aux = get_live(geom.wkt, before_start, before_end, after_start, after_end,
                                          max_cloud, resolution, use_cropland, use_jrc)
        else:
            before, after, aux = get_demo()
except Exception as e:
    st.error(f"Could not load imagery: {e}")
    st.stop()

idx_b, idx_a = I.compute_all(before.bands), I.compute_all(after.bands)
px = before.pixel_area_m2
occ = aux.get("water_occurrence")
extent = A.water_extent(idx_b, idx_a, occ)
wstatus = A.waterbody_status(idx_b, idx_a, after.bands, occ)
ponds = A.pond_inventory(wstatus, idx_a, after)
alg = A.algae_summary(wstatus, ponds, px)
cs = A.crop_condition(idx_b, idx_a, px, aux.get("cropland"), extent)
ls, shore = A.lake_condition(idx_b, idx_a, px)
lc, lb, la = A.land_change(idx_b, idx_a, px)
crop_after = A.classify_crop(idx_a, aux.get("cropland"), extent)
valid_a = np.isfinite(idx_a["NDVI"])

st.success(f"Before: {', '.join(before.dates[:6])}{' …' if len(before.dates) > 6 else ''}  ·  "
           f"After: {', '.join(after.dates[:6])}{' …' if len(after.dates) > 6 else ''}  ·  "
           f"{int(before.resolution)} m pixels"
           + ("" if occ is not None else "  ·  historic water layer not used"))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def show_pair(img_b, img_a, title, **kw):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, img, t in zip(axs, (img_b, img_a), ("Before", "After")):
        im = ax.imshow(img, **kw)
        ax.set_title(f"{title} – {t}")
        ax.axis("off")
    if "cmap" in kw:
        fig.colorbar(im, ax=axs, shrink=0.8)
    return fig


def show_classes(arrs, titles, legend, ncols=None):
    keys = sorted(legend)
    cmap = ListedColormap([legend[k][1][:7] if k else "#eeeeee" for k in keys])
    fig, axs = plt.subplots(1, len(arrs), figsize=(5.5 * len(arrs), 5), constrained_layout=True)
    axs = np.atleast_1d(axs)
    for ax, arr, t in zip(axs, arrs, titles):
        ax.imshow(arr, cmap=cmap, vmin=min(keys) - 0.5, vmax=max(keys) + 0.5, interpolation="nearest")
        ax.set_title(t)
        ax.axis("off")
    fig.legend(handles=[Patch(color=legend[k][1][:7], label=legend[k][0]) for k in keys if k],
               loc="lower center", ncol=ncols or 3, bbox_to_anchor=(0.5, -0.12), frameon=False)
    return fig


def show_summary(s: A.Summary):
    cols = st.columns(len(s.metrics))
    for c, (k, (v, dlt)) in zip(cols, s.metrics.items()):
        v = float(v) if isinstance(v, np.floating) else v
        c.metric(k, v, None if dlt is None else f"{float(dlt):+}")
    for n in s.notes:
        st.markdown(f"- {n}")
    for name, df in s.tables.items():
        st.markdown(f"**{name}**")
        st.dataframe(df, width="stretch")


def ponds_geojson(df: pd.DataFrame) -> str:
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["Lon"], r["Lat"]]},
              "properties": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}}
             for _, r in df.iterrows() if np.isfinite(r["Lat"])]
    return json.dumps({"type": "FeatureCollection", "features": feats})


tabs = st.tabs(["🗺️ Results map", "🟢 Algae & ponds", "💧 Lake condition", "🌾 Crop condition",
                "🔄 Land change", "🖼️ Imagery & indices", "⬇️ Export"])

# ---- Results map with layers -------------------------------------------------
with tabs[0]:
    if before.transform is None:
        st.info("This scene has no map position.")
    else:
        from streamlit_folium import st_folium

        opacity = st.slider("Result layer opacity", 0.1, 1.0, 0.8, 0.05)
        SHORE = {0: ("", "#00000000"), 1: ("", "#1f6fd1"), 2: ("", "#e8452c"), 3: ("", "#35c0c9")}
        LAYERS = {
            "True colour – before": lambda: M.colorize_rgb(I.true_color(before.bands), np.isfinite(idx_b["NDVI"])),
            "True colour – after": lambda: M.colorize_rgb(I.true_color(after.bands), valid_a),
            "Water-body status / algae": lambda: M.colorize_classes(wstatus, A.WATER_STATUS),
            "Crop condition – after": lambda: M.colorize_classes(crop_after, A.CROP_CLASSES),
            "Land cover – after": lambda: M.colorize_classes(la, A.LAND_CLASSES),
            "Land change (new class)": lambda: M.colorize_classes(
                np.where((lb > 0) & (la > 0) & (lb != la), la, 0), A.LAND_CLASSES),
            "Shoreline change": lambda: M.colorize_classes(shore, SHORE),
            "NDVI – after": lambda: M.colorize_continuous(idx_a["NDVI"], "RdYlGn", -0.2, 0.9),
            "ΔNDVI (after − before)": lambda: M.colorize_continuous(idx_a["NDVI"] - idx_b["NDVI"], "PiYG", -0.5, 0.5),
            "NDCI chlorophyll in water": lambda: M.colorize_continuous(idx_a["NDCI"], "viridis", -0.2, 0.4,
                                                                       mask=np.isin(wstatus, [1, 2, 3])),
            "FAI floating algae": lambda: M.colorize_continuous(idx_a["FAI"], "YlGn", -0.02, 0.15, mask=extent),
        }
        chosen = st.multiselect("Result layers to add (switch them on/off in the map's layer box)", list(LAYERS),
                                default=["True colour – after", "Water-body status / algae"])
        inspect = selection_controls("rmap")
        rm = base_map(G.BD_CENTER, 13)
        bounds = None
        with st.spinner("Preparing map layers…"):
            for i, name in enumerate(chosen):
                bounds = M.add_raster(rm, LAYERS[name](), after, name, opacity, show=(i >= len(chosen) - 2))
        if live and geom is not None:
            M.add_aoi(rm, geom)
        if len(ponds):
            M.add_ponds(rm, ponds, A.POND_COLORS)
        sel = add_selection(rm, "rmap")
        full = ((bounds[0][1], bounds[0][0], bounds[1][1], bounds[1][0]) if bounds
                else geom.bounds if live and geom is not None else None)
        M.finish(rm, selection_bounds(sel) or full)
        show_selectable_map(rm, "rmap", inspect)
        st.markdown(M.legend_html("Water-body status", A.WATER_STATUS), unsafe_allow_html=True)
        st.markdown(M.legend_html("Pond markers", {i + 1: kv for i, kv in enumerate(A.POND_COLORS.items())}),
                    unsafe_allow_html=True)

        if sel and sel["kind"] == "point":
            px_ = sel_pixel(sel, after)
            st.markdown(f"#### Selected point {sel['lat']:.5f}, {sel['lon']:.5f}")
            if px_ is None or not (np.isfinite(idx_a["NDVI"][px_]) or np.isfinite(idx_b["NDVI"][px_])):
                st.warning("That point is outside the analysed area.")
            else:
                r_, c_ = px_
                f3 = lambda v: "–" if not np.isfinite(v) else f"{v:.3f}"
                info = pd.DataFrame([
                    ("Water-body status (after)", A.WATER_STATUS[int(wstatus[r_, c_])][0]),
                    ("Crop condition (after)", A.CROP_CLASSES[int(crop_after[r_, c_])][0]),
                    ("Land cover", f"{A.LAND_CLASSES[int(lb[r_, c_])][0]} → {A.LAND_CLASSES[int(la[r_, c_])][0]}"),
                    ("NDVI greenness", f"{f3(idx_b['NDVI'][r_, c_])} → {f3(idx_a['NDVI'][r_, c_])}"),
                    ("MNDWI water (> 0 = water)", f"{f3(idx_b['MNDWI'][r_, c_])} → {f3(idx_a['MNDWI'][r_, c_])}"),
                    ("NDCI chlorophyll", f"{f3(idx_b['NDCI'][r_, c_])} → {f3(idx_a['NDCI'][r_, c_])}"),
                    ("FAI floating algae", f"{f3(idx_b['FAI'][r_, c_])} → {f3(idx_a['FAI'][r_, c_])}"),
                    ("NDTI turbidity", f"{f3(idx_b['NDTI'][r_, c_])} → {f3(idx_a['NDTI'][r_, c_])}"),
                ], columns=["Layer", "Before → after"])
                c1, c2 = st.columns([1, 1])
                c1.dataframe(info, width="stretch", hide_index=True)
                if len(ponds):
                    d = np.hypot((ponds["Lat"] - sel["lat"]) * 110.574, (ponds["Lon"] - sel["lon"]) * 101.2)
                    if d.min() < 0.3:
                        p_ = ponds.iloc[int(d.argmin())]
                        c1.info(f"In or next to water body #{int(p_['ID'])}: {p_['Status']}, {p_['Area (ha)']} ha, "
                                f"algae {p_['Algae (%)']}%.")
                with c2:
                    st.caption("True colour, 1 km around the point")
                    chips([before, after], ["Before", "After"], r_, c_, ncols=2)
        elif sel:
            g = wkt.loads(sel["wkt"])
            mk = G.scene_mask(g, after) & (np.isfinite(idx_a["NDVI"]) | np.isfinite(idx_b["NDVI"]))
            st.markdown(f"#### Selected area: {mk.sum() * px / 1e4:,.1f} ha")
            if not mk.any():
                st.warning("The shape does not overlap the analysed area.")
            else:
                ha_ = lambda m_: round(m_.sum() * px / 1e4, 1)
                pin = ponds_in(ponds, g)
                n_alg = int(pin["Status"].isin(["Algae-covered", "Algal bloom", "Partly algae-covered"]).sum()) if len(pin) else 0
                crop_m = mk & (crop_after > 0)
                a1, a2, a3, a4 = st.columns(4)
                a1.metric("Water bodies inside", len(pin), f"{n_alg} with algae", delta_color="off")
                a2.metric("Algae area", f"{ha_(mk & np.isin(wstatus, [3, 4]))} ha")
                a3.metric("Healthy crop", f"{100 * (crop_m & (crop_after == 5)).sum() / max(crop_m.sum(), 1):.0f}%")
                a4.metric("Land changed", f"{ha_(mk & (lb > 0) & (la > 0) & (lb != la))} ha")
                c1, c2 = st.columns(2)
                c1.markdown("**Water-body surface inside**")
                c1.dataframe(pd.DataFrame([{"Class": A.WATER_STATUS[k][0], "Area (ha)": ha_(mk & (wstatus == k))}
                                           for k in range(1, 7) if (mk & (wstatus == k)).any()]), width="stretch", hide_index=True)
                c2.markdown("**Crop condition inside (after)**")
                c2.dataframe(pd.DataFrame([{"Class": A.CROP_CLASSES[k][0], "Area (ha)": ha_(mk & (crop_after == k))}
                                           for k in range(1, 6) if (mk & (crop_after == k)).any()]), width="stretch", hide_index=True)
                if len(pin):
                    st.markdown("**Water bodies inside**")
                    st.dataframe(pin, width="stretch", hide_index=True)

# ---- Algae & ponds -------------------------------------------------------------
with tabs[1]:
    show_summary(alg)
    st.markdown("**Water bodies – most algae first**")
    if len(ponds):
        flt = st.multiselect("Show status", list(A.POND_COLORS), default=list(A.POND_COLORS))
        view = ponds[ponds["Status"].isin(flt)]
        st.dataframe(view, width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Pond list (CSV)", view.to_csv(index=False), "ponds_algae.csv", "text/csv",
                           width="stretch")
        c2.download_button("Pond points (GeoJSON)", ponds_geojson(view), "ponds_algae.geojson",
                           "application/geo+json", width="stretch")
    else:
        st.info("No water bodies found in this area.")
    st.pyplot(show_classes([wstatus], ["Water-body status – after"], A.WATER_STATUS))
    if occ is None and live:
        st.caption("Historic water (JRC) was not used, so ponds covered in both periods may be missed.")

with tabs[2]:
    show_summary(ls)
    shore_leg = {0: ("Land", "#f2efe6"), 1: ("Permanent water", "#1f6fd1"),
                 2: ("Water lost", "#e8452c"), 3: ("Water gained", "#35c0c9")}
    st.pyplot(show_classes([shore], ["Shoreline change"], shore_leg, ncols=4))

with tabs[3]:
    if aux.get("cropland") is not None:
        st.caption(f"Limited to ESA WorldCover cropland ({np.nanmean(aux['cropland']) * 100:.0f}% of the area); "
                   "water bodies are excluded.")
    show_summary(cs)
    st.pyplot(show_classes([A.classify_crop(idx_b, aux.get("cropland"), extent), crop_after],
                           ["Crop condition – Before", "Crop condition – After"], A.CROP_CLASSES))

with tabs[4]:
    show_summary(lc)
    chg = np.where((lb > 0) & (la > 0) & (lb != la), la, 0)
    st.pyplot(show_classes([lb, la, chg], ["Land cover – Before", "Land cover – After", "Changed pixels (new class)"],
                           A.LAND_CLASSES, ncols=4))

with tabs[5]:
    st.pyplot(show_pair(I.true_color(before.bands), I.true_color(after.bands), "True colour"))
    choice = st.selectbox("Index", list(I.ALL), help="NDVI vegetation · NDWI/MNDWI water · NDMI moisture · "
                                                    "NDTI turbidity · NDCI chlorophyll · FAI floating algae")
    rng = {"NDTI": (-0.5, 0.5), "FAI": (-0.05, 0.2)}.get(choice, (-1, 1))
    cmaps = {"NDVI": "RdYlGn", "NDWI": "Blues", "MNDWI": "Blues", "NDMI": "BrBG", "NDTI": "YlOrBr",
             "NDCI": "viridis", "FAI": "YlGn"}
    st.pyplot(show_pair(idx_b[choice], idx_a[choice], choice, cmap=cmaps[choice], vmin=rng[0], vmax=rng[1]))

with tabs[6]:
    rows = []
    for s in (alg, ls, cs, lc):
        for k, (v, dlt) in s.metrics.items():
            rows.append({"Section": s.title, "Metric": k, "Value": str(v),
                         "Change": "" if dlt is None else f"{float(dlt):+}"})
    report = pd.DataFrame(rows)
    st.dataframe(report, width="stretch", hide_index=True)
    st.download_button("Summary (CSV)", report.to_csv(index=False), "geowatch_summary.csv", "text/csv")
    if live and geom is not None:
        st.download_button("Area of interest (GeoJSON)",
                           json.dumps({"type": "Feature", "properties": {"name": aoi_label}, "geometry": mapping(geom)}),
                           "area_of_interest.geojson", "application/geo+json")
    layers = {f"{k}_before": v for k, v in idx_b.items()} | {f"{k}_after": v for k, v in idx_a.items()}
    layers |= {"water_status": wstatus, "landcover_before": lb, "landcover_after": la,
               "shoreline_change": shore, "crop_after": crop_after}
    if before.transform is not None:
        try:
            import rasterio

            name = st.selectbox("GeoTIFF layer", list(layers))
            arr = layers[name]
            with rasterio.MemoryFile() as mem:
                with mem.open(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                              dtype="uint8" if arr.dtype == bool else arr.dtype.name,
                              crs=before.crs, transform=before.transform, compress="deflate") as dst:
                    dst.write(arr.astype(dst.dtypes[0]), 1)
                tif = mem.read()
            st.download_button(f"{name}.tif", tif, f"{name}.tif", "image/tiff")
        except ImportError:
            st.info("Install `rasterio` for GeoTIFF export.")
    npz = io.BytesIO()
    np.savez_compressed(npz, **layers)
    st.download_button("All layers (NumPy .npz)", npz.getvalue(), "geowatch_layers.npz")
