"""Draw Fig. 1 (simulation), the last panel of Fig. 2 (records per province), Fig. 3 (benchmark),
Fig. 4 (wells), Fig. 5 (reversals against random assignment, and further data sets) and Fig. S1 of Supplementary File 1 (regional gains).

usage: python reproduce/figures.py OUTPUT_FOLDER   (run reproduce.py first)

The simulation results are read from reproduce/expected. The station maps of
Fig. 2 need the station data, which are not part of this repository.
"""
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
data = Path(__file__).resolve().parent / "data"
installed = {f.name for f in font_manager.fontManager.ttflist}
fonts = [f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in installed]
plt.rcParams.update({"font.family": fonts, "font.size": 8, "axes.labelsize": 8.5, "mathtext.fontset": "stix",
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
NAME = {"PM10": "PM$_{10}$", "NO2": "NO$_2$", "SO2": "SO$_2$", "O3": "O$_3$"}
STYLE = {"PM10": ("#0072B2", "o"), "NO2": ("#C44E00", "s"), "SO2": "", "O3": ("#7A3E8E", "D")}
STYLE["SO2"] = ("#5B5B5B", "^")
METHOD = {"idw": "IDW", "kriging": "Kriging", "ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost", "lgbm": "LightGBM", "lgbm_idw": "Fusion"}
M = pd.read_csv(data / "region_scores_full.csv")
M = M.rename(columns=lambda c: c.removeprefix("mae_"))


def tag(ax, s, x, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=10)


L = pd.read_csv(out / "table_all_pairs.csv")
SO = pd.read_csv(data.parent / "expected/simulated_order_changes.csv")
U = pd.read_csv(data.parent / "expected/simulated_unequal_spread.csv").query("rho == 0")


# Fig. 1
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6), layout="constrained", width_ratios=[1.15, 1])
x = np.linspace(0, 3.2, 200)
a.plot(x, [100 * NormalDist().cdf(-v) for v in x], color="#333", lw=1.1, label="normal formula")
for (r, m, c) in ((15, "o", "#0072B2"), (50, "s", "#C44E00"), (100, "^", "#7A3E8E")):
    g = SO[SO.regions == r]
    for j, (cv, h) in enumerate(g.groupby("cv")):
        a.scatter(h.lead_over_chance_sd + (j - 1) * .045, 100 * h.share_changing_order, marker=m, s=15, facecolor="white", edgecolor=c, lw=.8, label=f"{r} regions" if j == 0 else None)
a.set_xlabel("Lead ratio")
a.set_ylabel("Random assignments that\nchange the order (%)")
a.legend(loc="upper right")
tag(a, "a", -.2)
for col, c, m, dx in (("percentile_interval", "#C44E00", "s", -.24), ("chance_test", "#7A7A7A", "^", 0), ("studentized_test", "#0072B2", "o", .24)):
    for k, p in enumerate((-.5, 0, .5)):
        h = U[U.power == p]
        b.scatter(k + dx + np.linspace(-.07, .07, 9), 100 * h[col], marker=m, s=13, facecolor="white" if m == "^" else c, edgecolor=c, lw=.8)
b.axhline(5, color="#888", lw=.7, ls="--")
b.set_xticks([0, 1, 2], ["falls", "constant", "rises"])
b.set_xlabel("Spread of gains with record count")
b.set_ylabel("False positives (%)")
b.legend([Line2D([], [], ls="", marker="s", ms=4, color="#C44E00"), Line2D([], [], ls="", marker="^", ms=4, mfc="white", mec="#7A7A7A"), Line2D([], [], ls="", marker="o", ms=4, color="#0072B2")], ["percentile interval", "plain permutation", "studentized permutation"], loc="upper left", handletextpad=.1)
tag(b, "b", -.2)
fig.savefig(out / "Fig1.pdf")

# Fig. 3
fig = plt.figure(figsize=(6.6, 5.0), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.25])
axes = top.subplots(1, 4, sharey=True)


def dumbbell(a, e, q, color, labels):
    y = np.arange(len(e))[::-1]
    e, q = 100 * (e / e.min() - 1), 100 * (q / q.min() - 1)
    for k in range(len(e)):
        a.plot([e.iloc[k], q.iloc[k]], [y[k] + .13, y[k] - .13], color="#BBBBBB", lw=.8, zorder=1)
    a.scatter(e, y + .13, s=20, facecolor="white", edgecolor=color, lw=1, zorder=2)
    a.scatter(q, y - .13, s=20, color=color, zorder=2)
    a.axvline(0, color="#999", lw=.6, zorder=0)
    a.set_yticks(y, labels)
    a.margins(x=.08)


H = [Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="#333"), Line2D([], [], ls="", marker="o", ms=4.5, color="#333")]
for a, p in zip(axes, STYLE):
    g = M[M.pollutant == p]
    dumbbell(a, g[list(METHOD)].mean(), pd.Series(np.average(g[list(METHOD)], axis=0, weights=g.n), index=list(METHOD)), STYLE[p][0], list(METHOD.values()))
    a.set_title(NAME[p], fontsize=9)
top.legend(H, ["equal provinces", "pooled station-days"], loc="outside upper center", ncol=2)
top.supxlabel("MAE above the lowest (%)", fontsize=8.5)
tag(axes[0], "a", -.75, 1.05)
b, c = bottom.subplots(1, 2, width_ratios=[1.45, 1])
L["x"], L["y"] = L.lead_ratio, L["shift"] * np.sign(L["equal"]) / L.chance_sd
top_x = 5.2
for p, (col, m) in STYLE.items():
    g = L[(L.pollutant == p) & (L.x < top_x)]
    f = g.changes_order.astype(bool)
    b.scatter(g.x[~f], g.y[~f], s=17, marker=m, facecolor="white", edgecolor=col, lw=.9, label=NAME[p])
    b.scatter(g.x[f], g.y[f], s=22, marker=m, color=col)
b.fill_between([0, 3], [0, -3], [-3, -3], color="#C9D6DF", alpha=.5, lw=0, zorder=0)
b.text(.12, -2.75, "order changes", fontsize=8)
b.axhline(0, color="#888", lw=.7)
b.axvline(2, color="#888", lw=.7, ls="--")
b.set_xlim(-.05, top_x)
b.set_ylim(-3, 3)
b.set_xlabel("Lead ratio")
b.set_ylabel("Shift / $\\sigma_c$")
b.legend(loc="lower center", bbox_to_anchor=(.5, .98), handletextpad=.1, ncol=4, columnspacing=.8)
tag(b, "b", -.14)
N = pd.read_csv(out / "chance_distribution.csv")
c.bar(N.order_changes, N.share * 100, width=.85, color="#C9D6DF")
c.axvline(10, color="#C44E00", lw=1.4)
c.annotate("observed", (10, N.share.max() * 100), xytext=(4, 2), textcoords="offset points", color="#C44E00")
c.set_xlim(-1, 32)
c.set_xlabel("Pairs that change order")
c.set_ylabel("Random assignments (%)")
tag(c, "c", -.2)
fig.savefig(out / "Fig3.pdf")

# Fig. 4
D = pd.read_csv(data / "well_scores.csv")
K = {"depth_trend": "Depth trend", "linear": "Linear", "quadratic": "Quadratic", "knn": "Nearest neighbors", "rf": "Random forest", "extra_trees": "Extra trees", "lgbm": "LightGBM"}
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6), layout="constrained")
cols = ["mae_" + k for k in list(K)[2:]]
dumbbell(a, D[cols].mean(), pd.Series(np.average(D[cols], axis=0, weights=D.n), index=cols), "#0072B2", list(K.values())[2:])
a.set_xlabel("MAE above the lowest (%)")
a.legend(H, ["equal wells", "pooled samples"], loc="center right")
tag(a, "a", -.4)
g = D.mae_rf - D.mae_extra_trees
b.scatter(D.n, g, s=14, facecolor="white", edgecolor="#0072B2", lw=.9)
b.axhline(0, color="#999", lw=.6)
b.axhline(g.mean(), color="#5B5B5B", ls="--", lw=1, label="equal wells")
b.axhline(np.average(g, weights=D.n), color="#C44E00", lw=1.2, label="pooled")
b.set_xscale("log")
b.xaxis.set_major_locator(mt.FixedLocator([300, 1000, 3000]))
b.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{int(v):,}"))
b.xaxis.set_minor_formatter(mt.NullFormatter())
b.set_xlabel("Samples in well (log scale)")
b.set_ylabel("Gain of extra trees over\nrandom forest (µs/ft)")
b.set_ylim(-2.4, 1.5)
b.legend(loc="lower right", ncol=2)
tag(b, "b", -.24)
fig.savefig(out / "Fig4.pdf")

# Fig. 2, last panel
fig, ax = plt.subplots(figsize=(6.4, 1.75), layout="constrained")
for p, (c, m) in STYLE.items():
    g = M[M.pollutant == p].sort_values("n", ascending=False).reset_index(drop=True)
    ax.plot(g.index + 1, g.n, color=c, marker=m, ms=2.6, lw=.8, mfc="white", mew=.7, label=NAME[p])
    k = g.index[g.region == "İstanbul"][0]
    ax.plot(k + 1, g.n[k], color=c, marker=m, ms=5)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.set_xlabel("Province rank by number of records")
ax.set_ylabel("Station-days")
ax.legend(ncol=4, loc="upper right")
ax.text(0.005, .06, "(e)", transform=ax.transAxes)
fig.savefig(out / "Fig2_records_per_province.pdf")

# Fig. S1
D = pd.read_csv(data / "region_pairs.csv", dtype={"region": str})
S = [("US", "PM10", "US-2025", "PM$_{10}$, United States, 2025"), ("TR", "NO2", "2026-Jan-Jul", "NO$_2$, Türkiye, Jan–Jul 2026"),
     ("TR", "PM10", "2026-Aug-Oct", "PM$_{10}$, Türkiye, Aug–Oct 2026"), ("TR", "O3", "2026-Aug-Oct", "O$_3$, Türkiye, Aug–Oct 2026")]
LAB = {"06": "California", "56": "Wyoming", "04": "Arizona", "35": "New Mexico", "İstanbul": "Istanbul"}
fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.5), layout="constrained")
for k, (n, p, t, ti) in enumerate(S):
    a = ax.flat[k]
    g = D[(D.network == n) & (D.pollutant == p) & (D.period == t)]
    a.scatter(g.n, g.gain, s=14, facecolor="white", edgecolor="#0072B2", lw=.9)
    a.axhline(0, color="#999", lw=.6)
    a.axhline(g.gain.mean(), color="#5B5B5B", ls="--", lw=1, label="equal regions")
    a.axhline(np.average(g.gain, weights=g.n), color="#C44E00", lw=1.2, label="pooled")
    for r in g.itertuples():
        if r.region in LAB:
            a.scatter([r.n], [r.gain], s=18, color="#0072B2")
            pos = {"California": (4, -19), "Wyoming": (-5, 3), "Istanbul": (0, -11) if k == 3 else (0, 6), "New Mexico": (5, -3)}.get(LAB[r.region], (-4, 5))
            a.annotate(LAB[r.region], (r.n, r.gain), xytext=pos, textcoords="offset points", ha={"Istanbul": "center", "New Mexico": "left"}.get(LAB[r.region], "right"), fontsize=7.5)
    a.set_xscale("log")
    a.set_xlim(right=g.n.max() * 1.6)
    a.xaxis.set_major_locator(mt.FixedLocator([100, 300, 1000, 3000, 10000, 30000]))
    a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    a.xaxis.set_minor_formatter(mt.NullFormatter())
    a.set_title(ti, fontsize=8.5, loc="left")
    tag(a, "abcd"[k], -.16, 1.04)
    if k > 1:
        a.set_xlabel("Station-days in region (log scale)")
    if k % 2 == 0:
        a.set_ylabel("Gain of fusion over IDW (µg/m³)")
    if k == 0:
        a.legend(loc="upper left")
fig.savefig(out / "FigS1.pdf")

# Fig. 5
R = pd.read_csv(out / "table_reference_range.csv").query("error == 'mae'").iloc[::-1].reset_index(drop=True)
LABEL = {"PM10": "PM$_{10}$", "NO2": "NO$_2$", "SO2": "SO$_2$", "O3": "O$_3$", "well": "Sonic log, wells", "formation": "Sonic log, formations",
         "group": "Sonic log, groups", "bulk_density": "Soil bulk density", "cec": "Soil cation exchange", "water_1500kpa": "Soil water content",
         "thickness": "Ice thickness", "respiration": "Soil respiration", "nitrate": "Ocean nitrate", "oxygen": "Ocean oxygen",
         "phosphate": "Ocean phosphate", "silicate": "Ocean silicate"}
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.5), layout="constrained")
a.hlines(R.index, R.low, R.high, color="#B8C9D6", lw=5, label="95% range at random")
a.plot(R.expected, R.index, "|", color="#333", ms=7, mew=1.2, label="mean at random")
a.plot(R.reversed, R.index, "o", color="#C44E00", ms=4, label="observed")
a.set_yticks(R.index, [LABEL[k] for k in R.target])
a.tick_params(axis="y", length=0)
a.set_xticks(range(0, 13, 3))
a.set(xlabel="Reversed pairs of 21", xlim=(-.4, 13.5), ylim=(-.7, 15.7))
a.legend(loc="upper center", bbox_to_anchor=(.3, -.17), ncols=2, columnspacing=1, handletextpad=.4)
Q = pd.read_csv(data.parents[1] / "further_data/results/analysis/pairs.csv")
Q = Q[(Q.error == "mae") & (Q.dropped == "none") & (Q.level == "primary")]
Q["cv"] = Q.t / Q["lambda"]
KIND = {"soil": ("Soil properties", "#C44E00", "s"), "ice": ("Ice thickness", "#0072B2", "o"),
        "respiration": ("Soil respiration", "#5B5B5B", "^"), "ocean": ("Ocean chemistry", "#7A3E8E", "D")}
for k, (name, color, marker) in KIND.items():
    g = Q[Q.data == k]
    b.scatter(g.cv[~g.reversed], g.t[~g.reversed], s=11, marker=marker, facecolor="white", edgecolor=color, lw=.6)
    b.scatter(g.cv[g.reversed], g.t[g.reversed], s=19, marker=marker, color=color, edgecolor="black", lw=.5, zorder=3)
x = np.linspace(.6, 4, 60)
b.plot(x, 2 * x, color="#333", lw=1)
b.axhline(1.96, color="#333", lw=.8, ls="--")
b.text(4.03, 8, "ratio 2", va="center")
b.text(4.03, 1.96, "|t| 1.96", va="center")
b.set(yscale="log", ylim=(.012, 60), xlim=(.6, 4), xlabel="Coefficient of variation of record counts", ylabel="|t| of regional gains")
b.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
b.legend(handles=[Line2D([], [], ls="", marker=m, color=c, ms=4.5, label=n) for n, c, m in KIND.values()],
         loc="upper center", bbox_to_anchor=(.5, -.17), ncols=2, columnspacing=1, handletextpad=.2)
tag(a, "a", -.55)
tag(b, "b", -.18)
fig.savefig(out / "Fig5.pdf")
