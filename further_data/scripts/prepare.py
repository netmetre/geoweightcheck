"""Build one analysis table per data set from the public files. No model is fitted here.

usage: python prepare.py DOWNLOAD_FOLDER TABLE_FOLDER
DOWNLOAD_FOLDER is filled by download.sh. Each table holds the predictors, the targets and the
region columns named in PROTOCOL.md, with one row per record.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])


def soil():
    """USDA laboratory records (KSSL) in the Open Soil Spectral Library, regions are states or counties."""
    from shapely.geometry import Point, Polygon, MultiPolygon
    topo = json.load(open(SRC / "usa/package/states-10m.json"))
    scale, move = np.array(topo["transform"]["scale"]), np.array(topo["transform"]["translate"])
    arcs = [np.cumsum(np.array(a), 0) * scale + move for a in topo["arcs"]]

    def ring(ids):
        parts = [arcs[i] if i >= 0 else arcs[~i][::-1] for i in ids]
        return np.vstack([parts[0]] + [p[1:] for p in parts[1:]])

    def shape(g):
        polys = [g["arcs"]] if g["type"] == "Polygon" else g["arcs"]
        return MultiPolygon([Polygon(ring(p[0]), [ring(h) for h in p[1:]]) for p in polys]).buffer(0)

    states = {g["properties"]["name"]: shape(g) for g in topo["objects"]["states"]["geometries"]}
    s = pd.read_csv(SRC / "ossl/site.csv.gz", low_memory=False)
    s = s[s["dataset.code_ascii_txt"] == "KSSL.SSL"]
    d = s.merge(pd.read_csv(SRC / "ossl/lab.csv.gz", low_memory=False), on="id.layer_uuid_txt")
    lon, lat = "longitude.county_wgs84_dd", "latitude.county_wgs84_dd"
    d = d[d[lon].notna() & d[lat].notna()]
    places = d[[lon, lat]].drop_duplicates()
    names = []
    for x, y in places.to_numpy():
        dist = {k: g.distance(Point(x, y)) for k, g in states.items()}
        best = min(dist, key=dist.get)
        names.append(best if dist[best] < .5 else None)
    d = d.merge(places.assign(state=names), on=[lon, lat])
    pd.DataFrame({k: dict(latitude=g.centroid.y, longitude=g.centroid.x) for k, g in states.items()}).T.round(3).rename_axis("state").to_csv(OUT / "state_places.csv")
    out = pd.DataFrame(dict(
        state=d.state, county=d[lon].round(4).astype(str) + "_" + d[lat].round(4).astype(str),
        clay=d["clay.tot_usda.a334_w.pct"], sand=d["sand.tot_usda.c60_w.pct"], organic_carbon=d["oc_usda.c729_w.pct"],
        ph=d["ph.h2o_usda.a268_index"], top=d["layer.upper.depth_usda_cm"], bottom=d["layer.lower.depth_usda_cm"],
        cec=d["cec_usda.a723_cmolc.kg"], bulk_density=d["bd_usda.a4_g.cm3"], water_1500kpa=d["wr.1500kPa_usda.a417_w.pct"]))
    out["cec"], out["bulk_density"], out["water_1500kpa"] = (out.cec.where(out.cec <= 200),
                                                             out.bulk_density.where(out.bulk_density <= 2.65), out.water_1500kpa.where(out.water_1500kpa <= 100))
    out.dropna(subset=["state", "clay", "sand", "organic_carbon", "ph", "top", "bottom"]).to_csv(OUT / "soil.csv.gz", index=False)


def same_glacier(p):
    """Joins identifiers of one glacier: the same name within 50 km, or over 30% of the points of one within 100 m of the other.

    Added after a review showed that surveys of one glacier were split over folds (DEVIATIONS.md).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    a = np.radians(p[["latitude", "longitude"]].to_numpy())
    p = p.assign(x=6371e3 * np.cos(a[:, 0]) * np.cos(a[:, 1]), y=6371e3 * np.cos(a[:, 0]) * np.sin(a[:, 1]), z=6371e3 * np.sin(a[:, 0]))
    thin = p.assign(i=(p.x // 50), j=(p.y // 50), k=(p.z // 50)).drop_duplicates(["glacier", "i", "j", "k"])
    ids = np.sort(thin.glacier.unique())
    code = pd.Series(range(len(ids)), index=ids)
    c = code[thin.glacier].to_numpy()
    near = cKDTree(thin[["x", "y", "z"]].to_numpy())
    pairs = near.query_pairs(100, output_type="ndarray")
    pairs = np.vstack([pairs, pairs[:, ::-1]])
    pairs = pairs[c[pairs[:, 0]] != c[pairs[:, 1]]]
    hit = pd.DataFrame(dict(point=pairs[:, 0], own=c[pairs[:, 0]], other=c[pairs[:, 1]])).drop_duplicates()
    share = hit.groupby(["own", "other"]).size() / np.bincount(c)[hit.groupby(["own", "other"]).size().index.get_level_values(0)]
    edges = list(share[share > .3].index)
    center = thin.groupby("glacier")[["x", "y", "z"]].mean().loc[ids].to_numpy()
    name = p.groupby("glacier").name.first().loc[ids].str.strip().str.upper()
    for _, k in name[name.notna()].groupby(name).groups.items():
        k = code[k].to_numpy()
        for i in k:
            edges += [(i, j) for j in k if j > i and np.linalg.norm(center[i] - center[j]) < 50e3]
    e = np.array(edges)
    _, group = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(ids),) * 2), directed=False)
    first = pd.Series(ids).groupby(group).transform("first")
    print("ice: identifiers", len(ids), "glaciers", first.nunique())
    return dict(zip(ids, first))


def ice():
    """Radar and borehole ice thickness (GlaThiDa), averaged over 100 m cells, regions are glaciers or surveys."""
    points, glaciers = [], []
    for f in sorted(glob.glob(str(SRC / "gla/data/**/point.csv"), recursive=True)):
        points.append(pd.read_csv(f, low_memory=False).assign(source=Path(f).parent.name))
    for f in sorted(glob.glob(str(SRC / "gla/data/**/glacier.csv"), recursive=True)):
        glaciers.append(pd.read_csv(f, low_memory=False).assign(source=Path(f).parent.name))
    p, g = pd.concat(points), pd.concat(glaciers)
    p = p[p.glacier_id.notna() & p.elevation.notna() & (p.thickness > 0) & (p.flag != "suspect")]
    p = p.merge(g[["source", "id", "area", "name"]].rename(columns={"id": "glacier_id"}), on=["source", "glacier_id"])
    p = p[p.area > 0]
    p["glacier"] = p.source + "_" + p.glacier_id.astype(int).astype(str)
    p["survey"] = p.source + "_" + p.survey_id.astype(int).astype(str)
    p["glacier"] = p.glacier.map(same_glacier(p))
    p["area"] = p.groupby("glacier").area.transform("max")
    north = p.latitude * 111320
    # one fixed cosine per glacier keeps the 100 m cells square
    east = p.longitude * 111320 * np.cos(np.radians(p.groupby("glacier").latitude.transform("mean")))
    p["cx"], p["cy"] = np.floor(east / 100), np.floor(north / 100)
    d = p.groupby(["glacier", "survey", "cx", "cy"], as_index=False).agg(
        thickness=("thickness", "mean"), elevation=("elevation", "mean"), latitude=("latitude", "mean"),
        longitude=("longitude", "mean"), area=("area", "first"))
    by = d.groupby("glacier")
    low, high = by.elevation.transform("min"), by.elevation.transform("max")
    d["log_area"] = np.log10(d.area)
    d["latitude"] = d.latitude.abs()
    d["relative_elevation"] = ((d.elevation - low) / (high - low).where(high > low)).fillna(.5)
    # distance to the center of the surveyed cells, in units of the square root of the area
    dx, dy = d.cx - by.cx.transform("mean"), d.cy - by.cy.transform("mean")
    d["center_distance"] = np.hypot(dx, dy) * .1 / np.sqrt(d.area)
    p.groupby("glacier")[["latitude", "longitude"]].mean().round(4).to_csv(OUT / "ice_places.csv")
    d[["glacier", "survey", "elevation", "relative_elevation", "center_distance", "log_area", "latitude", "longitude", "thickness"]].to_csv(OUT / "ice.csv.gz", index=False)


def respiration():
    """Annual soil respiration (SRDB), regions are countries or studies."""
    d = pd.read_csv(SRC / "srdb/data.csv", low_memory=False, encoding="latin1")
    d["Country"] = d.Country.str.strip()
    d["Country"] = d.Country.replace({
        "UK": "United Kingdom", "England": "United Kingdom", "Scotland": "United Kingdom", "Wales": "United Kingdom", "Korea": "South Korea",
        "Czechia": "Czech Republic", "Czechoslovakia": "Czech Republic", "Malyasia": "Malaysia", "Isreal": "Israel", "Florida": "USA",
        "Democratic Republic of the Congo": "Democratic Republic of Congo", "Republic of Congo": "Congo"})
    d = d[d.Rs_annual.between(0, 5000, inclusive="right") & d.Country.notna()]
    d = d[d.Manipulation.isna() | d.Manipulation.str.strip().str.lower().isin(["none", ""])]
    flag = d.Quality_flag.fillna("")
    d = d[~flag.str.contains("Q1[0-5]")]
    keep = d[["Latitude", "Longitude", "MAT", "MAP"]].notna().all(axis=1)
    d = d[keep]
    out = pd.DataFrame(dict(country=d.Country, study=d.Study_number.astype(str), latitude=d.Latitude.abs(), mat=d.MAT, map=d.MAP,
                            year=d.Study_midyear.fillna(d.Study_midyear.median()), respiration=d.Rs_annual))
    eco, leaf = d.Ecosystem_type.str.strip().str.lower(), d.Leaf_habit.str.strip().str.lower()
    for k in ("forest", "grassland", "agriculture", "wetland", "shrubland", "desert"):
        out[k] = (eco == k).astype(int)
    for k in ("evergreen", "deciduous"):
        out[k] = (leaf == k).astype(int)
    out = out.drop_duplicates()
    out.to_csv(OUT / "respiration.csv.gz", index=False)


def ocean():
    """Bottle samples of the World Ocean Database, 2008-2012, regions are 10-degree squares or cruises."""
    import netCDF4
    parts = []
    names = ["Temperature", "Salinity", "Oxygen", "Phosphate", "Silicate", "Nitrate"]
    for year in range(2008, 2013):
        f = netCDF4.Dataset(SRC / f"wod/osd_{year}.nc")
        f.set_auto_mask(False)
        size = lambda k: np.where(f[k + "_row_size"][:] > 0, f[k + "_row_size"][:], 0).astype(int)
        zn = size("z")
        cast, z = np.repeat(np.arange(len(zn)), zn), f["z"][:]
        t = pd.DataFrame(dict(cast=cast, depth=z, ok=f["z_WODflag"][:] == 0))
        first = np.r_[0, np.cumsum(zn)[:-1]]
        for k in names:
            n = size(k)
            assert ((n == zn) | (n == 0)).all()
            v, flag = f[k][:].astype(float), f[k + "_WODflag"][:]
            bad = np.repeat(f[k + "_WODprofileflag"][:], n) != 0
            v[(flag != 0) | bad | (v < -5) | (v > 1e6)] = np.nan
            col = np.full(len(z), np.nan)
            at = np.repeat(first, n) + np.arange(n.sum()) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
            col[at] = v
            t[k.lower()] = col
        for k, name in (("lat", "latitude"), ("lon", "longitude")):
            t[name] = np.repeat(f[k][:], zn)
        day = np.repeat(f["time"][:], zn)
        t["month"] = (pd.Timestamp("1770-01-01") + pd.to_timedelta(day, unit="D")).month
        cruise = netCDF4.chartostring(f["WOD_cruise_identifier"][:]).astype(str)
        t["cruise"] = np.repeat(np.char.strip(np.char.replace(cruise, "\x00", "")), zn)
        t["cast"] = str(year) + "_" + t.cast.astype(str)
        parts.append(t[t.ok].drop(columns="ok"))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.temperature.notna() & d.salinity.notna() & (d.depth >= 0)]
    for k, top in (("nitrate", 60), ("phosphate", 5), ("silicate", 250)):
        d[k] = d[k].where(d[k] <= top)
    casts = np.sort(d.cast.unique())
    d = d[d.cast.isin(np.random.default_rng(42).permutation(casts)[:len(casts) // 3])]
    square = lambda x: (np.floor(x / 10) * 10).astype(int).astype(str)
    d["square"] = square(d.latitude) + "_" + square(d.longitude)
    a = 2 * np.pi * (d.month - .5) / 12
    d["season_sin"], d["season_cos"] = np.sin(a) * np.sign(d.latitude), np.cos(a) * np.sign(d.latitude)
    d["abs_latitude"] = d.latitude.abs()
    d["log_depth"] = np.log10(d.depth + 10)
    d["year"] = d.cast.str[:4]
    d.drop(columns=["month", "depth"]).round(5).to_csv(OUT / "ocean.csv.gz", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (soil, ice, respiration, ocean):
        f()
        print(f.__name__, "done", flush=True)
