"""Replicate a geographic weighting comparison on the US EPA PM10 network."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyproj import Geod

from aggregation import effects

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "seasonal"))
from seasonal import Neighbors, forecast, sha


# Contiguous states and DC FIPS codes.
STATES = set("01 04 05 06 08 09 10 11 12 13 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56".split())
COLUMNS = {
    "State Code": "il", "County Code": "county", "Site Num": "site",
    "Date Local": "tarih", "Latitude": "lat", "Longitude": "lon",
    "Arithmetic Mean": "observed", "Sample Duration": "duration",
    "Units of Measure": "unit", "Event Type": "event",
    "Observation Percent": "percent", "Observation Count": "count", "POC": "poc",
}


class AQSNeighbors(Neighbors):
    def __init__(self, panel, observed):
        stations = panel.groupby("istasyon_id", sort=True)[["lon", "lat"]].median()
        i, j = np.triu_indices(len(stations), 1)
        lon, lat = stations.lon.to_numpy(), stations.lat.to_numpy()
        _, _, km = Geod(ellps="WGS84").inv(lon[i], lat[i], lon[j], lat[j])
        self.dist = np.full((len(stations), len(stations)), np.inf)
        self.dist[i, j] = self.dist[j, i] = km / 1000
        self.station = stations.index.get_indexer(panel.istasyon_id)
        _, self.day = np.unique(panel.tarih.to_numpy(), return_inverse=True)
        self.values = np.full((self.day.max()+1, len(stations)), np.nan)
        self.values[self.day, self.station] = np.log1p(observed)


def load(paths):
    panel = pd.concat([
        pd.read_csv(path, usecols=COLUMNS.keys(), low_memory=False, keep_default_na=False,
                    dtype={key: str for key in ("State Code", "County Code", "Site Num")})
        for path in paths
    ], ignore_index=True).rename(columns=COLUMNS)
    for column in ("lat", "lon", "observed", "percent", "count", "poc"):
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel = panel.loc[
        panel.il.isin(STATES) & panel.lat.between(24, 50) & panel.lon.between(-125, -66)
        & panel.observed.ge(0) & panel.duration.str.upper().isin(["24 HOUR", "24-HR BLK AVG"])
        & panel.unit.str.contains(r"25\s*[°]?\s*C", case=False, regex=True)
        & panel.event.str.upper().isin(["NONE", "NO EVENTS"])
    ].copy()
    assert len(panel) > 10000
    panel["istasyon_id"] = panel.il + "-" + panel.county + "-" + panel.site
    panel["tarih"] = pd.to_datetime(panel.tarih)
    key = ["istasyon_id", "tarih"]
    priority = ["percent", "count", "poc"]
    panel = panel.sort_values(priority, ascending=[False, False, True])
    panel = panel.merge(panel.drop_duplicates(key)[key + priority], on=key + priority,
                        validate="many_to_one")
    return panel.groupby(key + ["il"], as_index=False)[["lat", "lon", "observed"]].median()


def score(data):
    paired = data[["fusion", "idw"]].sub(data.observed, axis=0).abs()
    province = paired.groupby(data.il).mean()
    province["n"] = paired.groupby(data.il).size()
    weights = effects(province, "fusion", "idw", "2025", "PM10")
    difference = (province.idw - province.fusion).to_numpy()
    n = province.n.to_numpy()
    draws = np.random.default_rng(42).integers(len(n), size=(20000, len(n)))
    equal = difference[draws].mean(axis=1)
    pooled = (difference[draws]*n[draws]).sum(axis=1)/n[draws].sum(axis=1)
    return dict(
        n=len(data), stations=data.istasyon_id.nunique(), states=len(n),
        count_covariance=weights[6], weights=weights[7:],
        equal_bounds=np.quantile(equal, [.025, .975]).tolist(),
        pooled_bounds=np.quantile(pooled, [.025, .975]).tolist(),
        region_errors=province[["idw", "fusion"]].mean().to_dict(),
        pooled_errors=paired.mean().to_dict(),
    ), province


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    paths = [args.input / f"daily_81102_{year}.zip" for year in range(2022, 2026)]
    panel = load(paths)
    order = np.random.default_rng(42).permutation(sorted(STATES))
    groups = {str(state): i % 3 for i, state in enumerate(order)}
    held_out = panel.il.map(groups).to_numpy()
    is_train = panel.tarih.dt.year.to_numpy() < 2025
    angle = panel.tarih.dt.dayofyear.to_numpy() * (2 * np.pi / 365.25)
    x = np.column_stack((panel.lon, panel.lat, np.sin(angle), np.cos(angle))).astype("float32")
    y = panel.observed.to_numpy()
    neighbors = AQSNeighbors(panel, y)
    results = []
    folds = []
    for fold in range(3):
        train = np.flatnonzero(is_train & (held_out != fold))
        test = np.flatnonzero(~is_train & (held_out == fold))
        out = forecast(panel, x, y, neighbors, train, test, threads=6)
        assert len(out) == len(test)
        paired = out.dropna(subset=["idw"]).copy()
        assert not set(panel.iloc[train].istasyon_id) & set(paired.istasyon_id)
        folds.append(dict(fold=fold, train=len(train), test=len(test), matched=len(paired)))
        results.append(paired.assign(fold=fold))
        print(fold, len(train), len(test), len(paired), flush=True)
    result = pd.concat(results, ignore_index=True)
    assert not result.duplicated(["istasyon_id", "tarih"]).any()
    summary, province = score(result)
    summary.update(folds=folds, groups=groups, sha256={p.name: sha(p) for p in paths})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "AQS_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    province.to_csv(args.output / "AQS_state_scores.csv")
    result.to_parquet(args.output / "AQS_matched.parquet", index=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
