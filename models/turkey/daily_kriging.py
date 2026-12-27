"""Daily ordinary kriging of log concentration under the stored province folds."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit

def project(lon, lat, lon0=35.0, lat0=39.0, R=6371.0):
    lon, lat, lon0, lat0 = map(np.radians, (lon, lat, lon0, lat0))
    k = np.sqrt(2 / (1 + np.sin(lat0)*np.sin(lat) + np.cos(lat0)*np.cos(lat)*np.cos(lon-lon0)))
    return np.c_[R*k*np.cos(lat)*np.sin(lon-lon0), R*k*(np.cos(lat0)*np.sin(lat) - np.sin(lat0)*np.cos(lat)*np.cos(lon-lon0))]

model = lambda h, c0, c1, a: c0 + c1 * (1 - np.exp(-h / a))

def main():
    folder, meta, pollutant, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    design = sys.argv[5] if len(sys.argv) > 5 else "il"  # il: province folds, istasyon: station folds
    x = pd.read_parquet(folder / f"{pollutant}_{design}_idw.parquet")
    s = pd.read_parquet(meta).set_index("istasyon_id")
    lon, lat = [next(c for c in s.columns if c.lower() in names) for names in (("boylam", "lon", "longitude"), ("enlem", "lat", "latitude"))]
    ids = np.sort(x.istasyon_id.unique()); xy = project(s.loc[ids, lon].to_numpy(float), s.loc[ids, lat].to_numpy(float))
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    fold = x.groupby("istasyon_id").kat.first().loc[ids].to_numpy(); assert (x.groupby("istasyon_id").kat.nunique() == 1).all()
    Z = np.log1p(x.pivot(index="tarih", columns="istasyon_id", values="gozlem")[ids].astype(float)); days = Z.index; Z = Z.to_numpy()
    P = np.full(Z.shape, np.nan); fits = []
    edges = np.r_[0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300, 400, 500]
    for k in np.unique(fold):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        iu = np.triu_indices(len(tr), 1); h = D[np.ix_(tr, tr)][iu]; b = np.digitize(h, edges) - 1; ok = b < len(edges) - 1
        num, den, hs = (np.zeros(len(edges) - 1) for _ in range(3))
        for t in np.random.default_rng(42).choice(len(days), 300, replace=False):
            z = Z[t, tr]; g = (0.5 * (z[:, None] - z[None]) ** 2)[iu]; m = ok & np.isfinite(g)
            num += np.bincount(b[m], g[m], len(num)); den += np.bincount(b[m], minlength=len(num)); hs += np.bincount(b[m], h[m], len(num))
        g, hh = num / den, hs / den
        (c0, c1, a), _ = curve_fit(model, hh, g, p0=(g[0], g[-1] - g[0] + 1e-3, 100), sigma=1 / np.sqrt(den), bounds=([0, 1e-6, 1], [np.inf, np.inf, 3000]))
        fits.append((pollutant, k, c0, c1, a))
        G = model(D, c0, c1, a); np.fill_diagonal(G, 0)
        for t in range(len(days)):
            r = tr[np.isfinite(Z[t, tr])]; q = te[np.isfinite(Z[t, te])]
            if not len(q) or len(r) < 2: continue
            A = np.ones((len(r) + 1,) * 2); A[-1, -1] = 0; A[:-1, :-1] = G[np.ix_(r, r)]
            B = np.ones((len(r) + 1, len(q))); B[:-1] = G[np.ix_(r, q)]
            P[t, q] = Z[t, r] @ np.linalg.solve(A, B)[:-1]
    print(pd.DataFrame(fits, columns=["pollutant", "fold", "nugget", "partial_sill", "range_km"]).round(3).to_string())
    y = pd.DataFrame(np.expm1(P), index=days, columns=ids).stack().rename("tahmin").rename_axis(["tarih", "istasyon_id"]).reset_index()
    z = x.drop(columns="tahmin").merge(y, how="left", on=["tarih", "istasyon_id"])
    z.to_parquet(out / f"{pollutant}_{design}_ok.parquet"); print(pollutant, len(z), z.tahmin.isna().sum(), (z.tahmin - z.gozlem).abs().mean(), (x.tahmin - x.gozlem).abs().mean())
if __name__ == "__main__": main()
