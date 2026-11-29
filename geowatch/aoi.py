"""Area-of-interest tools, focused on Bangladesh.

Ways to define an area:
  * administrative unit – division, district (zila) or upazila/thana
  * known place – lakes, haors, beels, aquaculture and farming areas, cities
  * place-name search (OpenStreetMap Nominatim, restricted to Bangladesh)
  * circle – centre point + radius
  * polygon – list of points (typed, clicked on the map or drawn)
  * uploaded GeoJSON
All return a shapely geometry in WGS84 (lon/lat).
"""
from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

from shapely.geometry import Point, Polygon, shape, mapping
from shapely.ops import transform as shp_transform, unary_union

ASSET = Path(__file__).parent / "assets" / "bd_upazilas.geojson"
ADMIN_ATTRIBUTION = ("Boundaries: geoBoundaries gbOpen BGD ADM3 (BBS / OCHA ROAP), CC BY 4.0; "
                     "districts/divisions dissolved from upazilas")
BD_CENTER = (23.7, 90.35)

# Approximate centres – adjust the radius or draw your own area for precise work.
PLACES = {
    "Water bodies": {
        "Tanguar Haor (Sunamganj)": (25.13, 91.06, 8),
        "Hakaluki Haor (Moulvibazar)": (24.65, 92.05, 8),
        "Hail Haor / Baikka Beel (Sreemangal)": (24.36, 91.67, 5),
        "Chalan Beel (Natore–Sirajganj)": (24.42, 89.28, 8),
        "Arial Beel (Munshiganj)": (23.50, 90.20, 5),
        "Kaptai Lake (Rangamati)": (22.62, 92.20, 12),
        "Ramsagar Dighi (Dinajpur)": (25.56, 88.62, 1),
        "Foy's Lake (Chattogram)": (22.37, 91.79, 1.5),
        "Boga Lake (Bandarban)": (21.98, 92.47, 1),
        "Dhanmondi Lake (Dhaka)": (23.746, 90.375, 1),
        "Gulshan–Baridhara Lake (Dhaka)": (23.795, 90.418, 1.5),
        "Hatirjheel (Dhaka)": (23.758, 90.405, 1),
    },
    "Fish ponds & shrimp ghers": {
        "Trishal fish ponds (Mymensingh)": (24.58, 90.39, 4),
        "Muktagacha ponds (Mymensingh)": (24.76, 90.26, 4),
        "Paikgachha shrimp farms (Khulna)": (22.59, 89.33, 5),
        "Shyamnagar ghers (Satkhira)": (22.33, 89.10, 5),
        "Bagerhat Sadar ghers": (22.65, 89.79, 4),
    },
    "Farmland": {
        "Barind Tract – Godagari (Rajshahi)": (24.47, 88.33, 6),
        "Sherpur rice belt (Bogura)": (24.67, 89.42, 6),
        "Haor rice – Itna (Kishoreganj)": (24.52, 91.08, 6),
        "Teesta chars (Lalmonirhat–Kurigram)": (25.85, 89.55, 6),
    },
    "Cities": {
        "Dhaka": (23.81, 90.41, 8), "Chattogram": (22.36, 91.78, 8), "Khulna": (22.82, 89.55, 6),
        "Rajshahi": (24.37, 88.60, 6), "Sylhet": (24.89, 91.87, 6), "Barishal": (22.70, 90.37, 5),
        "Rangpur": (25.75, 89.25, 5), "Mymensingh": (24.75, 90.41, 5),
    },
}


# ----------------------------------------------------------------------------
# Administrative units
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _features():
    data = json.loads(ASSET.read_text(encoding="utf-8"))
    return [(f["properties"], shape(f["geometry"])) for f in data["features"]]


def divisions() -> list[str]:
    return sorted({p["division"] for p, _ in _features()})


def districts(division: str | None = None) -> list[str]:
    return sorted({p["district"] for p, _ in _features() if division in (None, p["division"])})


def upazilas(district: str) -> list[str]:
    names = [p["name"] for p, _ in _features() if p["district"] == district]
    return sorted(names)


@lru_cache(maxsize=256)
def admin_geometry(level: str, name: str, district: str | None = None):
    """level: 'division' | 'district' | 'upazila'."""
    if level == "upazila":
        gs = [g for p, g in _features() if p["name"] == name and p["district"] == district]
    else:
        gs = [g for p, g in _features() if p[level] == name]
    if not gs:
        raise KeyError(name)
    return unary_union([g.buffer(0.0005) for g in gs]).buffer(-0.0005)


@lru_cache(maxsize=4)
def admin_layer(level: str) -> dict:
    """GeoJSON FeatureCollection for map display (dissolved for district/division)."""
    if level == "upazila":
        feats = [{"type": "Feature", "properties": {"name": f"{p['name']} ({p['district']})"},
                  "geometry": mapping(g.simplify(0.001))} for p, g in _features()]
    else:
        names = divisions() if level == "division" else districts()
        feats = [{"type": "Feature", "properties": {"name": n},
                  "geometry": mapping(admin_geometry(level, n).simplify(0.002))} for n in names]
    return {"type": "FeatureCollection", "features": feats}


def locate_admin(lon: float, lat: float) -> dict | None:
    pt = Point(lon, lat)
    for p, g in _features():
        if g.contains(pt):
            return p
    return None


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def utm_epsg(lon: float, lat: float) -> int:
    return (32600 if lat >= 0 else 32700) + int(math.floor((lon + 180) / 6) + 1)


def _projectors(lon, lat):
    from pyproj import Transformer
    epsg = utm_epsg(lon, lat)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True).transform
    inv = Transformer.from_crs(epsg, 4326, always_xy=True).transform
    return fwd, inv


def circle(lat: float, lon: float, radius_km: float):
    fwd, inv = _projectors(lon, lat)
    return shp_transform(inv, shp_transform(fwd, Point(lon, lat)).buffer(radius_km * 1000, 64))


def area_km2(geom) -> float:
    c = geom.centroid
    fwd, _ = _projectors(c.x, c.y)
    return shp_transform(fwd, geom).area / 1e6


_NUM = r"[-+]?\d+(?:\.\d+)?"


def parse_points(text: str) -> list[tuple[float, float]]:
    """Parse one 'lat, lon' pair per line (also accepts spaces/semicolons).
    Values that look like lon,lat for Bangladesh (first > 80) are swapped."""
    pts = []
    for line in text.strip().splitlines():
        nums = [float(x) for x in re.findall(_NUM, line)]
        if len(nums) >= 2:
            a, b = nums[0], nums[1]
            lat, lon = (b, a) if abs(a) > 80 and abs(b) <= 90 else (a, b)
            pts.append((lat, lon))
    return pts


def polygon_from_points(points: list[tuple[float, float]]):
    if len(points) < 3:
        raise ValueError("Need at least 3 points to make an area.")
    poly = Polygon([(lon, lat) for lat, lon in points])
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area == 0:
        raise ValueError("Points do not enclose an area – check their order.")
    return poly


def from_drawing(feature: dict):
    """Convert a Leaflet.draw feature (polygon, rectangle, circle or marker)."""
    geom = feature.get("geometry") or {}
    props = feature.get("properties") or {}
    if geom.get("type") == "Point":
        lon, lat = geom["coordinates"]
        radius_m = props.get("radius") or 1000
        return circle(lat, lon, radius_m / 1000)
    return shape(geom)


def from_geojson(text: str):
    data = json.loads(text)
    if data.get("type") == "FeatureCollection":
        gs = [shape(f["geometry"]) for f in data["features"] if f.get("geometry")]
    elif data.get("type") == "Feature":
        gs = [shape(data["geometry"])]
    else:
        gs = [shape(data)]
    g = unary_union(gs)
    if g.geom_type in ("Point", "MultiPoint", "LineString", "MultiLineString"):
        g = g.buffer(0.005)
    return g


def search_place(query: str, limit: int = 6) -> list[dict]:
    """OpenStreetMap Nominatim search restricted to Bangladesh."""
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "jsonv2", "countrycodes": "bd", "limit": limit, "polygon_geojson": 1})
    req = urllib.request.Request(url, headers={"User-Agent": "GeoWatch-BD/1.1 (research app)"})
    with urllib.request.urlopen(req, timeout=15) as r:
        res = json.loads(r.read().decode())
    out = []
    for x in res:
        g = x.get("geojson")
        geom = shape(g) if g and g.get("type") in ("Polygon", "MultiPolygon") else None
        out.append({"name": x["display_name"], "lat": float(x["lat"]), "lon": float(x["lon"]), "geometry": geom})
    return out


def scene_mask(geom, scene):
    """Boolean array: True inside the area, on the scene's pixel grid."""
    import numpy as np
    from pyproj import Transformer
    from rasterio.features import geometry_mask

    h, w = next(iter(scene.bands.values())).shape
    if scene.transform is None:
        return np.ones((h, w), bool)
    to_scene = Transformer.from_crs(4326, scene.crs, always_xy=True).transform
    g = shp_transform(to_scene, geom)
    return geometry_mask([mapping(g)], out_shape=(h, w), transform=scene.transform, invert=True, all_touched=True)
