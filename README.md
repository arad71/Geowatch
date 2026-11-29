# GeoWatch Bangladesh – land, crops, lakes and algae-covered ponds from satellite

A Streamlit web app that compares two time periods of free **Sentinel-2** imagery (10 m, every ~5 days) for any area in Bangladesh and reports:

| Tab | What it tells you |
|---|---|
| 🗺️ **Results map** | Interactive map with switchable base maps, boundaries and result layers, plus a marker for every pond/lake |
| 🟢 **Algae & ponds** | Every pond, beel and lake listed with its status (algae-covered, algal bloom, partly covered, clear, turbid, dried/infilled), area, % algae and location; CSV and GeoJSON download |
| 💧 **Lake condition** | Water area change, shoreline lost/gained, turbidity and chlorophyll |
| 🌾 **Crop condition** | Healthy / moderate / stressed / bare cropland, NDVI trend, water stress |
| 🔄 **Land change** | Land cover before/after and a transition matrix in hectares |
| 🖼️ **Imagery & indices** | True colour plus NDVI, NDWI, MNDWI, NDMI, NDTI, NDCI and FAI |
| ⬇️ **Export** | Summary CSV, area GeoJSON, any layer as GeoTIFF |

## Two kinds of analysis
- **Compare two dates**: a before/after comparison with the tabs listed above.
- **Change over time**: pick a time frame (e.g. 2022–2026) and one image per month, quarter, half-year, dry season or year. GeoWatch builds a cloud-free composite for every period and finds **any lasting change** in the area, not only in water bodies:

| Change type | Typical cause |
|---|---|
| Vegetation loss → bare / built-up | new buildings, roads, brick fields, tree felling |
| Vegetation gain | new orchards, recovery, char land greening |
| New water / flooding | new fish ponds or ghers, river erosion, waterlogging |
| Water loss → dried / bare | drained or dried ponds and beels |
| Water → vegetation | ponds filled in, beel land cropped |
| Became covered by algae / weeds | algae, duckweed, water hyacinth |
| Algae / weeds cleared | pond cleaning |
| Temporary change (reverted) | monsoon floods that receded |

  A pixel counts as changed only when its cover (water, bare/built-up, vegetation, floating algae/weeds) stays different for a set number of clear periods. Single harvests and cloudy images are ignored, and the change is dated from when the new cover began. Results: a change-type map, a "when it changed" map, an NDVI greening/browning trend, area per cover type over time, a hotspot list (type, area, date, from → to, coordinates; CSV and GeoJSON), and a point history with an image timeline for any location.

## Install and run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. Choose **Demo scene (offline)** to try it without downloading imagery.

## Choosing the area
| Method | How |
|---|---|
| **Administrative area** | Division → district (zila) → upazila/thana, from bundled boundaries for all 8 divisions, 64 districts and 544 upazilas/thanas |
| **Known place** | Haors, beels, lakes, fish-pond and shrimp-gher areas, farmland and cities, each with an adjustable radius |
| **Search place name** | Any place in Bangladesh (OpenStreetMap). Uses the place's outline when one exists, otherwise a circle |
| **Circle** | Type the centre or click the map, then set the radius |
| **Polygon from points** | Type `lat, lon` lines or click the map to add corners in order; Undo/Clear available |
| **Draw on map** | Rectangle, polygon, circle or marker tools on the map |
| **Upload GeoJSON** | Your own boundary file |

Analysis is clipped to the exact shape. Pixel size is picked automatically (10 m below 120 km², up to 60 m for large districts). Areas over 7,000 km² (divisions) are refused; pick a district or upazila.

## Inspecting results on the map
Every results map has a **Click on the map to** switch:
- **Inspect a point**: click anywhere to see what is there. In *Compare two dates* that means water-body status, crop condition, land cover before → after, NDVI, MNDWI, NDCI, FAI and NDTI, the nearest pond, and before/after image chips. In *Change over time* it means the type and date of change, an NDVI/MNDWI history and an image timeline.
- **Draw a circle, rectangle or polygon**: get a summary of everything inside the shape. In *Compare two dates*: water bodies and how many have algae, algae area, crop condition, land changed, and a list of ponds. In *Change over time*: area changed by type, hotspots inside, and the cover inside the shape over time.

The map zooms to the selection. **Clear selection** returns to the whole area.

## Map layers
- **Base maps:** Esri satellite, Sentinel-2 cloudless (EOX), OpenStreetMap, Esri topographic, OpenTopoMap terrain, CARTO light and dark
- **Reference overlays:** place names and roads; historic surface water 1984–2021 (JRC); division, district and upazila boundaries; known-place markers
- **Result layers:** true colour before/after, water-body status/algae, crop condition, land cover, land change, shoreline change, NDVI, ΔNDVI, chlorophyll (NDCI), floating algae (FAI), pond status markers with pop-ups
- Pick layers in the sidebar, then toggle them in the map's layer box. The map also has an opacity slider, fullscreen, a measuring tool (km / ha) and a live lat/lon readout.

## How algae-covered ponds are found
A pond fully covered by algae, duckweed or water hyacinth no longer *looks* like water: it is green like a field. So the app first decides where water normally is, then checks what covers it now.

1. **Water-body extent:** pixels that are water in either period, or water in ≥ 60% of observations since 1984 (JRC Global Surface Water). The JRC record catches ponds that were already covered in both periods.
2. **Status of each pixel in the after period:**

| Class | Rule (defaults, adjustable in the sidebar) |
|---|---|
| Clear open water | MNDWI > 0 |
| Turbid water | open water, NDTI > 0 |
| Algal bloom in water | open water, NDCI ≥ 0.10 or FAI ≥ 0.02 |
| **Covered by floating algae / weeds** | not open water, NDVI ≥ 0.25 **and SWIR (B11) < 0.15**. Water under the mat keeps SWIR low |
| Now vegetated land | NDVI ≥ 0.25 with dry-land SWIR: infilled pond, or crops on seasonally flooded land |
| Dried / bare bed | NDVI < 0.25 |

3. **Pond inventory:** connected water-body pixels are grouped into ponds. Each is labelled *Algae-covered* (≥ 50% covered), *Algal bloom* (≥ 50% bloom), *Partly algae-covered* (≥ 20% algae), *Dried/infilled*, *Turbid* or *Clear*.

Tips for Bangladesh
- Use **dry-season dates (Nov–Mar)**; monsoon images are mostly cloud.
- Use **10 m pixels for homestead and fish ponds**. Ponds smaller than ~30 × 30 m are unreliable.
- In **haors and beels**, compare the same season in both periods. Otherwise flood recession and boro rice show as change.
- Algae, duckweed and water hyacinth cannot be told apart at 10 m. Check flagged ponds on the ground.

## Data and credits
- Copernicus Sentinel-2 L2A through [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a). No account needed. Clouds are masked with the SCL band, and the baseline-04.00 reflectance offset is corrected.
- JRC Global Surface Water 1984–2021 (Pekel et al. 2016) and ESA WorldCover 2021, both through Planetary Computer.
- Administrative boundaries: geoBoundaries gbOpen BGD ADM3 (BBS / OCHA ROAP), CC BY 4.0. Districts and divisions are dissolved from upazilas. 118 upazilas/thanas that lacked district tags were assigned spatially (see `tools/fix_admin.py`); city thanas follow the source data.
- Place search: © OpenStreetMap contributors (Nominatim). Basemaps © Esri, EOX, OpenStreetMap, OpenTopoMap, CARTO.

## Limits
- All classes are rule-based. For decisions about individual ponds or fields, confirm on the ground or train a classifier on local samples.
- NDTI, NDCI and FAI are relative indicators, not calibrated concentrations.
- Known-place centres are approximate. Adjust the radius or draw the exact area.

## Project layout
```
app.py                       Streamlit interface
geowatch/aoi.py              Area selection: admin units, places, search, circle, points, drawing, GeoJSON
geowatch/data.py             Sentinel-2 composites (two dates or a time series), JRC water and WorldCover, demo scenes
geowatch/indices.py          Spectral indices incl. FAI
geowatch/analysis.py         Algae/water-body status, pond inventory, crop, lake and land-change analysis
geowatch/timeseries.py       Change over time: per-period cover, lasting-change detection, hotspots, point history
geowatch/mapping.py          Base maps, overlays, raster reprojection to the web map
geowatch/assets/             Bangladesh upazila boundaries (GeoJSON)
tools/fix_admin.py           How the boundary file was built
```
