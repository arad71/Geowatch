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
if live:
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
        rm = base_map(G.BD_CENTER, 13)
        bounds = None
        with st.spinner("Preparing map layers…"):
            for i, name in enumerate(chosen):
                bounds = M.add_raster(rm, LAYERS[name](), after, name, opacity, show=(i >= len(chosen) - 2))
        if live and geom is not None:
            M.add_aoi(rm, geom)
        if len(ponds):
            M.add_ponds(rm, ponds, A.POND_COLORS)
        if bounds:
            (s_, w_), (n_, e_) = bounds
            M.finish(rm, (w_, s_, e_, n_))
        elif live and geom is not None:
            M.finish(rm, geom.bounds)
        else:
            M.finish(rm)
        st_folium(rm, height=620, use_container_width=True, key="results_map", returned_objects=[])
        st.markdown(M.legend_html("Water-body status", A.WATER_STATUS), unsafe_allow_html=True)
        st.markdown(M.legend_html("Pond markers", {i + 1: kv for i, kv in enumerate(A.POND_COLORS.items())}),
                    unsafe_allow_html=True)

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
