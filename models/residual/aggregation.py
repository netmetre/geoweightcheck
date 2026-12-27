"""Reproduce how unequal station-day counts change a paired model comparison."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def effects(province, candidate, comparator, period, pollutant):
    values = province[comparator].to_numpy() - province[candidate].to_numpy()
    counts = province["n"].to_numpy()
    equal = values.mean()
    pooled = np.average(values, weights=counts)
    cov_term = np.mean((values-equal)*(counts-counts.mean()))/counts.mean()
    assert np.isclose(pooled, equal + cov_term)
    estimates = [np.average(values, weights=counts**gamma) for gamma in [0, .25, .5, .75, 1]]
    return [pollutant, period, candidate, comparator, len(counts), counts.sum(), cov_term, *estimates]


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("old", type=Path)
    cli.add_argument("seasonal", type=Path)
    cli.add_argument("residual", type=Path)
    cli.add_argument("output", type=Path)
    args=cli.parse_args()
    old=pd.read_csv(args.old)
    out=[]
    for pol,p in old.groupby("pollutant"):
        names=dict(environment_mae="environment", interpolation_mae="idw", fusion_mae="fusion")
        province=p.rename(columns=names)
        for comparator in ("environment","idw"):
            out.append(effects(province,"fusion",comparator,"2026-Aug-Oct",pol))
    for folder,period,y in [(args.seasonal,"2024-Dec--2025-Nov","observed"),
                            (args.residual,"2026-Jan-Jul","y")]:
        for file in sorted(folder.glob("*_matched.parquet")):
            pol=file.name.split("_")[0]
            frame=pd.read_parquet(file)
            choices=["environment","idw","fusion"]
            if folder==args.residual:
                choices.extend(["residual_adaptive","fixed_dev","residual_full","residual_fixed"])
            error=frame[choices].sub(frame[y],axis=0).abs()
            error["province"]=frame.il
            agg=error.groupby("province").mean()
            agg["n"]=error.groupby("province").size()
            for competitor in ("environment","idw"):
                out.append(effects(agg,"fusion",competitor,period,pol))
            if folder==args.residual:
                for competitor in ("fixed_dev","fusion","residual_fixed","residual_full"):
                    out.append(effects(agg,"residual_adaptive",competitor,period,pol))
    labels="pollutant period candidate comparator provinces station_days count_covariance gamma_0 gamma_025 gamma_050 gamma_075 gamma_100"
    pd.DataFrame(out,columns=labels.split()).to_csv(args.output,index=False)


if __name__=="__main__":
    main()

