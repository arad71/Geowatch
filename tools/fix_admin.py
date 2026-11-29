import json, difflib, sys
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from shapely import STRtree
src, out = sys.argv[1], sys.argv[2]
pkg = src.rsplit("/", 1)[0]
F = json.load(open(src))["features"]
ups = json.load(open(f"{pkg}/bd-upazilas.json"))["upazilas"]
dists = {d["id"]: d for d in json.load(open(f"{pkg}/bd-districts.json"))["districts"]}
divs = {d["id"]: d["name"] for d in json.load(open(f"{pkg}/bd-divisions.json"))["divisions"]}
dist_div = {d["name"]: divs[d["division_id"]] for d in dists.values()}
G = [shape(f["geometry"]).buffer(0) for f in F]
GB = [g.buffer(0.003) for g in G]
tree = STRtree(G)
NB = [[j for j in tree.query(GB[i]) if j != i and GB[i].intersects(G[j])] for i in range(len(G))]
D = [f["properties"]["district_name"] or None for f in F]
orig = list(D)
DHAKA_THANAS = {"Adabor","Badda","Bangshal","Biman Bandar","Cantonment","Chak Bazar","Dakshinkhan","Darus Salam","Demra",
 "Dhanmondi","Gendaria","Gulshan","Hazaribagh","Jatrabari","Kadamtali","Kafrul","Kalabagan","Kamrangir Char","Khilgaon",
 "Khilkhet","Kotwali","Lalbagh","Mirpur","Mohammadpur","Motijheel","New Market","Pallabi","Paltan","Ramna","Rampura",
 "Sabujbagh","Shah Ali","Shahbagh","Sher-e-bangla Nagar","Shyampur","Sutrapur","Tejgaon","Tejgaon Ind. Area","Turag",
 "Uttara","Uttar Khan"}
for i, f in enumerate(F):
    c = G[i].representative_point()
    if f["properties"]["name"] in DHAKA_THANAS and 90.30 < c.x < 90.52 and 23.66 < c.y < 23.92:
        D[i] = "Dhaka"
fixed = {i for i, d in enumerate(D) if d == "Dhaka" and F[i]["properties"]["name"] in DHAKA_THANAS}

from collections import Counter
_nc = Counter(f["properties"]["name"] for f in F)
_lc = Counter(u["name"] for u in ups)
AMBIG = {i for i, f in enumerate(F) if _nc[f["properties"]["name"]] > 1 or _lc[f["properties"]["name"]] > 1}
def outliers():
    n = 0
    for i in range(len(G)):
        if D[i] and i not in fixed and i in AMBIG:
            same = [j for j in range(len(G)) if j != i and D[j] == D[i]]
            if same and not any(D[j] == D[i] for j in NB[i]):
                D[i] = None; n += 1
    return n
outliers()

def share(i):
    tot, by = 0.0, {}
    for j in NB[i]:
        a = GB[i].intersection(G[j]).area
        tot += a
        if D[j]:
            by[D[j]] = by.get(D[j], 0) + a
    return by, (sum(by.values()) / tot if tot else 0)

for _ in range(3):
    while True:
        todo = [i for i in range(len(G)) if not D[i]]
        if not todo:
            break
        scored = [(share(i), i) for i in todo]
        scored = [s for s in scored if s[0][0]]
        if not scored:
            break
        (by, frac), i = max(scored, key=lambda s: s[0][1])
        name = F[i]["properties"]["name"]
        cands = [(u["name"], dists[u["district_id"]]["name"]) for u in ups if dists[u["district_id"]]["name"] in by]
        best = max(cands, key=lambda x: difflib.SequenceMatcher(None, name.lower(), x[0].lower()).ratio(), default=None)
        r = difflib.SequenceMatcher(None, name.lower(), best[0].lower()).ratio() if best else 0
        D[i] = best[1] if r >= 0.8 else max(by, key=by.get)
    if not outliers():
        break

# Location-checked overrides: (name, lon_min, lon_max, lat_min, lat_max, district)
OVERRIDES = [("Sandwip", 91.3, 91.6, 22.3, 22.7, "Chattogram"), ("Kutubdia", 91.8, 91.95, 21.7, 21.95, "Cox's Bazar"),
             ("Sreepur", 90.2, 90.6, 24.0, 24.4, "Gazipur"), ("Singra", 89.0, 89.3, 24.4, 24.6, "Natore"),
             ("Zanjira", 90.1, 90.4, 23.3, 23.6, "Shariatpur")]
for i, f in enumerate(F):
    c = G[i].representative_point()
    for nm, x0, x1, y0, y1, d in OVERRIDES:
        if f["properties"]["name"] == nm and x0 < c.x < x1 and y0 < c.y < y1:
            D[i] = d
print("CHANGED vs source tags:")
for i in range(len(G)):
    if D[i] != orig[i]:
        c = G[i].representative_point()
        print(f"  {F[i]['properties']['name']:<22} {str(orig[i]):<12} -> {str(D[i]):<14} ({c.y:.2f}N {c.x:.2f}E)")
dissolved = {}
for i in range(len(G)):
    dissolved.setdefault(D[i], []).append(G[i])
print("districts:", len(dissolved))
print("unassigned:", [F[i]["properties"]["name"] for i in range(len(G)) if not D[i]])
for d, gs in sorted(dissolved.items(), key=lambda kv: str(kv[0])):
    u = unary_union([g.buffer(0.001) for g in gs])
    if u.geom_type == "MultiPolygon":
        big = sorted([p.area for p in u.geoms], reverse=True)
        if big[1] > 0.002:
            print("  non-contiguous:", d, [round(a, 4) for a in big[:4]])
feats = []
for i, f in enumerate(F):
    feats.append({"type": "Feature", "properties": {"name": f["properties"]["name"], "district": D[i], "division": dist_div[D[i]]},
                  "geometry": mapping(G[i].simplify(0.0004, preserve_topology=True))})
json.dump({"type": "FeatureCollection",
           "attribution": "Boundaries: geoBoundaries gbOpen BGD ADM3 (BBS / OCHA ROAP), CC BY 4.0. District tags: bangladesh-geojson (npm) + spatial cleaning.",
           "features": feats}, open(out, "w"), separators=(",", ":"))
