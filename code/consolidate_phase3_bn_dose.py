#!/usr/bin/env python3

"""
consolidate_phase3_bn_dose.py — Consolidate BN momentum dose–response runs (Phase 3).

Scans one or more root directories (default: outputs/phase3) for run folders of the form:
  outputs/phase3/decay_0.90/seed_3/manifest.json
  outputs/phase3/decay_0.90/seed_3/metrics_*.jsonl

It extracts per-run probe metrics from the *test* rows:
  - round_trip_error_negdt (preferred) and round_trip_error (fallback)
  - symplectic_form_error (Ω-invariance) and volume_logdet_ratio (supportive proxy)
and computes the drift magnitude D as the tail-median of |energy_drift| from *train* rows.

Then it aggregates by bn_momentum_decay (EMA decay) across seeds to compute means
and bootstrap 95% CIs for each metric. It writes:

  1) tables/phase3_runs.csv            — per-run metrics (one row per seed/decay)
  2) tables/phase3_summary.csv         — per-decay means + 95% CIs + n_seeds
  3) tables/phase3_summary.tex         — LaTeX table (Booktabs)
  4) figs/phase3_negdt.png             — NEG-dt vs decay (mean ± 95% CI)
  5) figs/phase3_omega.png             — Ω-error vs decay (mean ± 95% CI)
  6) figs/phase3_drift.png             — |ΔH| tail-median vs decay (mean ± 95% CI)

Usage (PowerShell example):
  python .\scripts\consolidate_phase3_bn_dose.py `
    --roots outputs\phase3 `
    --out-csv tables\phase3_runs.csv `
    --out-summary tables\phase3_summary.csv `
    --out-tex tables\phase3_summary.tex `
    --fig-negdt figs\phase3_negdt.png `
    --fig-omega figs\phase3_omega.png `
    --fig-drift figs\phase3_drift.png `
    --tail-frac 0.2 `
    --n-boot 10000 `
    --ci 0.95

Notes:
- Requires manifest.json to contain bn_momentum_decay_arg (as emitted by the trainer).
- If round_trip_error_negdt isn't present, falls back to round_trip_error.
- If symplectic_form_error is absent, uses volume_logdet_ratio as *supportive* (not gated).
- The trainer columns and probe design follow train_symplectic_rtvol.py.  # fileciteturn0file0
"""
import argparse, os, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows

def harvest_run(run_dir: Path, tail_frac: float, metric: str):
    # manifest
    mpath = run_dir / "manifest.json"
    if not mpath.exists():
        return None
    with open(mpath, "r", encoding="utf-8") as f:
        man = json.load(f)

    # metrics
    jls = sorted(run_dir.glob("metrics_*.jsonl"))
    if not jls:
        return None
    rows = []
    for jl in jls:
        rows.extend(read_jsonl(jl))
    if not rows:
        return None
    df = pd.DataFrame(rows)

    # Normalize columns
    for c in ["split","epoch","iter","round_trip_error","round_trip_error_negdt",
              "symplectic_form_error","volume_logdet_ratio","energy_drift","loss","acc"]:
        if c in df.columns:
            # try numeric where appropriate
            if c not in ("split",):
                df[c] = pd.to_numeric(df[c], errors="coerce")
    # Per-run aggregates
    # NEG-dt (prefer) / round_trip (fallback) from test rows
    test = df[df.get("split","").astype(str).str.lower().eq("test")].copy()
    # Choose the last epoch per run (or median if multi-epoch) — robust
    def robust_pick(s):
        if s.dropna().empty: return float("nan")
        # prefer last non-NaN
        last = s.dropna().iloc[-1]
        return float(last)
    negdt = robust_pick(test.get("round_trip_error_negdt", pd.Series(dtype=float)))
    rt    = robust_pick(test.get("round_trip_error", pd.Series(dtype=float)))
    negdt_used = negdt if np.isfinite(negdt) else rt

    omega = robust_pick(test.get("symplectic_form_error", pd.Series(dtype=float)))
    vol   = robust_pick(test.get("volume_logdet_ratio", pd.Series(dtype=float)))

    # Drift magnitude D from train rows (tail-median |energy_drift|)
    train = df[df.get("split","").astype(str).str.lower().eq("train")].copy()
    D = float("nan")
    if not train.empty and "energy_drift" in train.columns:
        n = train.shape[0]
        k = max(1, int(math.ceil(tail_frac * n)))
        tail = train["energy_drift"].tail(k).astype(float)
        D = float(np.median(np.abs(tail.values)))

    out = {
        "run_dir": str(run_dir),
        "arch": man.get("arch"),
        "norm": man.get("norm"),
        "dt": man.get("dt"),
        "mass_scale": man.get("mass_scale"),
        "seed": man.get("seed"),
        "bn_momentum_decay": man.get("bn_momentum_decay_arg"),
        "bn_momentum": man.get("bn_momentum"),
        "probe_bn_mode": man.get("probe_bn_mode", None),
        "negdt": negdt_used,
        "round_trip_error": rt,
        "round_trip_error_negdt": negdt,
        "omega_error": omega,
        "volume_logdet_ratio": vol,
        "drift_tail_median": D,
    }
    return out

def crawl_roots(roots, tail_frac, metric):
    rows = []
    for root in roots:
        root = Path(root)
        if not root.exists(): continue
        # typical structure: root/decay_*/seed_*/...
        for decay_dir in root.glob("decay_*"):
            for seed_dir in decay_dir.glob("seed_*"):
                r = harvest_run(seed_dir, tail_frac, metric)
                if r: rows.append(r)
        # also allow direct listing of run dirs under root
        for seed_dir in root.glob("**/seed_*"):
            r = harvest_run(seed_dir, tail_frac, metric)
            if r: rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["run_dir","arch","norm","dt","mass_scale","seed",
                                     "bn_momentum_decay","bn_momentum","probe_bn_mode",
                                     "negdt","round_trip_error_negdt","round_trip_error",
                                     "omega_error","volume_logdet_ratio","drift_tail_median"])
    df = pd.DataFrame(rows)
    # normalize decay type and sort
    df["bn_momentum_decay"] = pd.to_numeric(df["bn_momentum_decay"], errors="coerce")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")
    return (df.sort_values(["bn_momentum_decay","seed"]).reset_index(drop=True))

def bootstrap_mean_ci(values, n_boot=10000, ci=0.95, seed=1234):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    n = v.size
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        boots[i] = float(rng.choice(v, size=n, replace=True).mean())
    lo = float(np.quantile(boots, (1-ci)/2))
    hi = float(np.quantile(boots, 1 - (1-ci)/2))
    mean = float(v.mean())
    return mean, lo, hi, n

def summarize(df_runs, n_boot, ci, seed):
    # aggregate by decay
    groups = []
    for decay, g in df_runs.groupby("bn_momentum_decay", dropna=True, sort=True):
        row = {"bn_momentum_decay": decay}
        for key, col in {
            "negdt": "negdt",
            "omega_error": "omega_error",
            "drift_tail_median": "drift_tail_median",
            # Keep supportive proxies too (optional in table)
            "round_trip_error": "round_trip_error",
            "volume_logdet_ratio": "volume_logdet_ratio",
        }.items():
            m, lo, hi, n = bootstrap_mean_ci(g[col].values, n_boot=n_boot, ci=ci, seed=seed)
            row[f"{key}_mean"] = m
            row[f"{key}_ci_lo"] = lo
            row[f"{key}_ci_hi"] = hi
            row[f"{key}_n"] = n
        groups.append(row)
    return pd.DataFrame(groups).sort_values("bn_momentum_decay").reset_index(drop=True)

def write_latex_table(df_sum: pd.DataFrame, out_tex: str):
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"EMA Decay & NEG-dt (95\% CI) & $\varepsilon_\Omega$ (95\% CI) & $D$ tail-med (95\% CI) \\")
    lines.append(r"\midrule")
    for _, r in df_sum.iterrows():
        decay = r["bn_momentum_decay"]
        f = lambda a,b,c: ("---" if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c))
                           else f"{a:.3e} [{b:.3e}, {c:.3e}]")
        neg_s = f(r["negdt_mean"], r["negdt_ci_lo"], r["negdt_ci_hi"])
        omg_s = f(r["omega_error_mean"], r["omega_error_ci_lo"], r["omega_error_ci_hi"])
        d_s   = f(r["drift_tail_median_mean"], r["drift_tail_median_ci_lo"], r["drift_tail_median_ci_hi"])
        lines.append(f"{decay:.2f} & {neg_s} & {omg_s} & {d_s} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\caption{Phase 3 BN momentum dose–response. Mean $\pm$ 95\% bootstrap CI across seeds for NEG-dt (reverse-map fallback used when NEG-dt missing), symplectic-form error $\varepsilon_\Omega$, and drift magnitude $D$ (tail-median of $|\Delta H|$ over the last 20\% of train steps).}")
    lines.append(r"\label{tab:bn_dose_response}")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    Path(out_tex).parent.mkdir(parents=True, exist_ok=True)
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def plot_with_ci(df_sum: pd.DataFrame, xcol: str, y_mean: str, y_lo: str, y_hi: str, out_png: str, ylabel: str, dashed_y: float|None=None):
    x = df_sum[xcol].values
    y = df_sum[y_mean].values
    ylo = df_sum[y_lo].values
    yhi = df_sum[y_hi].values
    yerr = np.vstack([y - ylo, yhi - y])
    plt.figure()
    plt.errorbar(x, y, yerr=yerr, fmt="o-")
    if dashed_y is not None and np.isfinite(dashed_y):
        plt.axhline(dashed_y, linestyle="--")
    plt.xlabel("BN EMA decay (higher = slower stats)")
    plt.ylabel(ylabel)
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["outputs/phase3"])
    ap.add_argument("--metric", default="energy_drift", help="Drift metric column (default: energy_drift)")
    ap.add_argument("--tail-frac", type=float, default=0.2)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-csv", default="tables/phase3_runs.csv")
    ap.add_argument("--out-summary", default="tables/phase3_summary.csv")
    ap.add_argument("--out-tex", default="tables/phase3_summary.tex")
    ap.add_argument("--fig-negdt", default="figs/phase3_negdt.png")
    ap.add_argument("--fig-omega", default="figs/phase3_omega.png")
    ap.add_argument("--fig-drift", default="figs/phase3_drift.png")
    args = ap.parse_args()

    runs = crawl_roots(args.roots, args.tail_frac, args.metric)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_csv, index=False)

    summary = summarize(runs, n_boot=args.n_boot, ci=args.ci, seed=args.seed)
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_summary, index=False)

    write_latex_table(summary, args.out_tex)

    # Plots: each in its own chart (matplotlib default colors, no subplots)
    plot_with_ci(summary, "bn_momentum_decay", "negdt_mean", "negdt_ci_lo", "negdt_ci_hi", args.fig_negdt, ylabel="NEG-dt (lower is better)")
    plot_with_ci(summary, "bn_momentum_decay", "omega_error_mean", "omega_error_ci_lo", "omega_error_ci_hi", args.fig_omega, ylabel=r"Symplectic $\varepsilon_\Omega$ (lower is better)")
    plot_with_ci(summary, "bn_momentum_decay", "drift_tail_median_mean", "drift_tail_median_ci_lo", "drift_tail_median_ci_hi", args.fig_drift, ylabel=r"$D$ (tail-median $|\Delta H|$)")

    print("=== Phase 3 consolidation complete ===")
    print(f"Per-run CSV   : {args.out_csv}")
    print(f"Summary CSV   : {args.out_summary}")
    print(f"LaTeX table   : {args.out_tex}")
    print(f"Figures       : {args.fig_negdt} | {args.fig_omega} | {args.fig_drift}")

if __name__ == "__main__":
    main()
