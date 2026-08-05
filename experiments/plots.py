"""Generate report figures from results/*.csv into figures/*.pdf"""
from __future__ import annotations
import json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(HERE, "results")
FIG  = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 8, "figure.dpi": 150})

KEY = ["solver", "heuristic", "size", "win_tile", "depth", "weights"]

def load(name):
    df = pd.read_csv(os.path.join(RES, f"{name}.csv"), keep_default_na=False)  # "null" is a heuristic name
    
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce").fillna(-1)
    return df.drop_duplicates(subset=KEY, keep="last")


def fig_depth():
    df = load("depth")
    ok = df[df.status == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    styles = {("mcd", 3): ("C0", "o", "3x3 MCD"), ("mcd_dist", 3): ("C0", "s", "3x3 MCD+dist"),
              ("mcd", 4): ("C1", "o", "4x4 MCD"), ("mcd_dist", 4): ("C1", "s", "4x4 MCD+dist")}
    for (h, size), (c, m, lab) in styles.items():
        g = ok[(ok.heuristic == h) & (ok["size"] == size)].sort_values("depth")
        ls = "-" if h == "mcd" else "--"
        axes[0].plot(g.depth, g.best_tile, marker=m, ms=3.5, color=c, ls=ls, label=lab)
        axes[1].plot(g.depth, g.time_s.clip(lower=1e-3), marker=m, ms=3.5, color=c, ls=ls, label=lab)
    axes[0].set_ylabel("best tile reached"); axes[0].set_yscale("log", base=2)
    axes[1].set_ylabel("wall time (s)"); axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("lookahead depth $d$"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "depth_sweep.pdf"))
    print("depth_sweep ok")


def fig_targets():
    df = load("targets")
    ok = df[df.status == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for solver, m, name in (("solve_det", "o", "Milestone IDA*"),
                            ("solve_greedy_h", "s", "Greedy-h (d=4)")):
        g = ok[ok.solver == solver].sort_values("win_tile")
        axes[0].plot(g.win_tile, g.h_calls, marker=m, ms=4, label=name)
        axes[1].plot(g.win_tile, g.moves, marker=m, ms=4, label=name)
    axes[0].set_ylabel("nodes ($h$ evaluations)"); axes[0].set_yscale("log")
    axes[1].set_ylabel("solution length (moves)")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_xlabel("win target $W$ (4x4)")
        ax.grid(alpha=.3); ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "target_scaling.pdf"))
    print("target_scaling ok")


def fig_weights():
    df = load("weights_grid")
    df["w"] = df["weights"].apply(json.loads)
    df["up"] = df.w.apply(lambda w: w["UP"]); df["left"] = df.w.apply(lambda w: w["LEFT"])
    ups = sorted(df.up.unique()); lefts = sorted(df.left.unique())
    M = np.full((len(lefts), len(ups)), np.nan)
    for _, r in df.iterrows():
        i, j = lefts.index(r["left"]), ups.index(r["up"])
        if r.status == "ok" and r.won == 1:
            M[i, j] = r.h_calls / 1000.0
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    im = ax.imshow(M, cmap="viridis_r", aspect="auto", origin="lower")
    for i in range(len(lefts)):
        for j in range(len(ups)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "×", ha="center", va="center", color="crimson", fontsize=9)
            else:
                ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center",
                        color="white" if M[i,j] > 500 else "black", fontsize=6)
    ax.set_xticks(range(len(ups)), ups); ax.set_yticks(range(len(lefts)), lefts)
    ax.set_xlabel("$w(\\mathrm{UP})$"); ax.set_ylabel("$w(\\mathrm{LEFT})$")
    fig.colorbar(im, ax=ax, label="knodes to win ($W{=}1024$)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "weights_heatmap.pdf"))
    print("weights_heatmap ok")


if __name__ == "__main__":
    fig_depth(); fig_targets(); fig_weights()
