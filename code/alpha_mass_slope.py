#!/usr/bin/env python3
"""
alpha_mass_slope.py — Paper B utility

Compute mass-slope α(dt) for drift magnitude D from a merged CSV (validation_all.csv).
- D = tail-median of |energy_drift| over the last tail_frac of TRAIN rows in each (arch,norm,dt,seed,mass_scale).
- Per-seed α: prefer symmetric estimator with masses {0.5,2.0}; fallback to OLS(log D vs log M) with ≥2 masses.
- Aggregate across seeds with bootstrap CIs.

Outputs:
  1) tables/mass_slope_alpha.csv
  2) tables/mass_slope_alpha.tex
  3) figs/fig_mass_slope_alpha.png
"""

import argparse, os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _tail_median_abs(v: pd.Series, tail_frac: float) -> float:
    n = int(v.shape[0])
    if n <= 0:
        return float("nan")
    k = max(1, int(math.ceil(tail_frac * n)))
    tail = v.iloc[-k:]
    return float(np.median(np.abs(tail.values)))

def _ensure_numeric(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def compute_drift_df(df: pd.DataFrame, metric: str, tail_frac: float) -> pd.DataFrame:
    need = ["split","arch","norm","dt","seed","mass_scale","epoch",metric]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"CSV missing required columns: {miss}")
    df = df.copy()
    df = _ensure_numeric(df, ["dt","seed","mass_scale","epoch",metric])
    df["split"] = df["split"].astype(str).str.lower()
    df["arch"]  = df["arch"].astype(str).str.lower()
    df["norm"]  = df["norm"].astype(str).str.lower()
    # train-only, last epoch per (arch,norm,dt,seed,mass)
    df = df[df["split"].eq("train")]
    sort_cols = ["arch","norm","dt","seed","mass_scale","epoch"]
    if "iter" in df.columns:
        df["iter"] = pd.to_numeric(df["iter"], errors="coerce")
        sort_cols.append("iter")
    df = df.sort_values(sort_cols, kind="mergesort")
    keys = ["arch","norm","dt","seed","mass_scale"]
    rows = []
    for key, g in df.groupby(keys, sort=False, dropna=False):
        rows.append(tuple(list(key) + [_tail_median_abs(g[metric], tail_frac), int(g.shape[0])]))
    return pd.DataFrame(rows, columns=keys + ["D","n_steps"])

def alpha_from_masses(mass: np.ndarray, D: np.ndarray):
    m = mass.astype(float); d = D.astype(float)
    ok = np.isfinite(m) & np.isfinite(d) & (m>0) & (d>0)
    m, d = m[ok], d[ok]
    if m.size < 2:
        return float("nan"), "insufficient"
    def _has(val, arr, tol=1e-8): return np.any(np.abs(arr-val) <= tol)
    if _has(0.5,m) and _has(2.0,m):
        d2  = float(d[np.argmin(np.abs(m-2.0))])
        d05 = float(d[np.argmin(np.abs(m-0.5))])
        if d2>0 and d05>0:
            return (math.log(d2) - math.log(d05)) / math.log(4.0), "sym(0.5,2.0)"
    # OLS fallback on log–log
    x = np.log(m); y = np.log(d)
    xmu = float(x.mean()); denom = float(((x-xmu)**2).sum())
    if denom <= 0: return float("nan"), "degenerate"
    a = float(((x-xmu)*(y-float(y.mean()))).sum() / denom)
    return a, "ols"

def compute_alpha_per_seed(Ddf: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (arch,norm,dt,seed), g in Ddf.groupby(["arch","norm","dt","seed"], sort=False):
        mg = (g[["mass_scale","D"]].dropna().groupby("mass_scale",as_index=False)["D"].median())
        a, method = alpha_from_masses(mg["mass_scale"].values, mg["D"].values)
        out.append([arch,norm,dt,seed,a,method,int(mg.shape[0])])
    return pd.DataFrame(out, columns=["arch","norm","dt","seed","alpha","method","n_masses"])

def bootstrap_summary(alpha_df: pd.DataFrame, n_boot: int, ci: float, rng_seed: int|None):
    rng = np.random.default_rng(rng_seed)
    rows = []
    for (arch,norm,dt), g in alpha_df.groupby(["arch","norm","dt"], sort=False):
        vals = g["alpha"].replace([np.inf,-np.inf], np.nan).dropna().values
        n = int(vals.size)
        if n==0:
            rows.append([arch,norm,dt,0,float("nan"),float("nan"),float("nan")]); continue
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            boots[i] = float(np.mean(rng.choice(vals, size=n, replace=True)))
        lo = float(np.quantile(boots, (1-ci)/2))
        hi = float(np.quantile(boots, 1-(1-ci)/2))
        mean = float(vals.mean())
        rows.append([arch,norm,dt,n,mean,lo,hi])
    return pd.DataFrame(rows, columns=["arch","norm","dt","n_seeds","alpha_mean","alpha_ci_lo","alpha_ci_hi"])

def write_latex_table(df: pd.DataFrame, out_tex: str):
    sdf = df.copy(); sdf["dt"] = pd.to_numeric(sdf["dt"], errors="coerce")
    sdf = sdf.sort_values(by=["arch","dt","norm"], kind="mergesort")
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lllcc}")
    lines.append(r"\toprule")
    lines.append(r"Arch & Norm & $dt$ & $n_{\mathrm{seeds}}$ & $\alpha$ (95\% CI) \\")
    lines.append(r"\midrule")
    for _,r in sdf.iterrows():
        n = int(r["n_seeds"]) if pd.notna(r["n_seeds"]) else 0
        if np.isfinite([r["alpha_mean"], r["alpha_ci_lo"], r["alpha_ci_hi"]]).all():
            sval = f"{r['alpha_mean']:.2f} [{r['alpha_ci_lo']:.2f}, {r['alpha_ci_hi']:.2f}]"
        else:
            sval = r"---"
        lines.append(f"{r['arch']} & {r['norm']} & {r['dt']} & {n} & {sval} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\caption{Mass-slope $\alpha$ for drift magnitude $D$ vs mass $M$ at certified $dt^\ast$. Per-seed slopes use symmetric $\{0.5,2.0\}$ when available, else OLS; we report mean $\alpha$ with bootstrap 95\% CIs across seeds.}")
    lines.append(r"\label{tab:mass_slope_alpha}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w", encoding="utf-8") as f: f.write("\n".join(lines))

def make_figure(df: pd.DataFrame, out_fig: str):
    sdf = df.copy(); sdf["dt"] = pd.to_numeric(sdf["dt"], errors="coerce")
    norm_order = ["gn","bn-freeze","bn(train)"]
    def _nk(v): v=str(v).lower(); return norm_order.index(v) if v in norm_order else len(norm_order)
    sdf = sdf.sort_values(by=["arch","dt","norm"], key=lambda c: c.map(_nk) if c.name=="norm" else c, kind="mergesort")
    labels, y, ylo, yhi = [], [], [], []
    for _,r in sdf.iterrows():
        labels.append(f"{r['arch']} — {r['norm']} — dt={r['dt']}")
        y.append(float(r["alpha_mean"]) if pd.notna(r["alpha_mean"]) else np.nan)
        ylo.append(float(r["alpha_ci_lo"]) if pd.notna(r["alpha_ci_lo"]) else np.nan)
        yhi.append(float(r["alpha_ci_hi"]) if pd.notna(r["alpha_ci_hi"]) else np.nan)
    x = np.arange(len(labels))
    y = np.asarray(y, dtype=float); ylo = np.asarray(ylo); yhi = np.asarray(yhi)
    yerr = np.vstack([y - ylo, yhi - y])
    plt.figure()
    plt.errorbar(x, y, yerr=yerr, fmt="o")
    plt.axhline(0.5, linestyle="--")  # √M reference if that's your anchor
    plt.ylabel("Mass-slope α (log D vs log M)")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    plt.savefig(out_fig, dpi=200); plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--metric", default="energy_drift")
    ap.add_argument("--tail-frac", type=float, default=0.2)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--csv-out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, low_memory=False)
    Ddf = compute_drift_df(df, metric=args.metric, tail_frac=args.tail_frac)
    alpha_df = compute_alpha_per_seed(Ddf)
    summary = bootstrap_summary(alpha_df, n_boot=args.n_boot, ci=args.ci, rng_seed=args.seed)
    os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
    summary.to_csv(args.csv_out, index=False)
    write_latex_table(summary, args.tex)
    make_figure(summary, args.fig)
    print("=== alpha(dt*) summary ===")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
