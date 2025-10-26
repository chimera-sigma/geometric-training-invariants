#!/usr/bin/env python3
"""
Build a small-dt acceptance table (NEG--dt and Ω-invariance) for ResNet-18.

Features
--------
- Reads either a merged CSV (validation_all.csv) OR walks raw run_dir to read metrics_*.jsonl
- Classifies conditions by metadata (norm, bn_freeze, bn_calibrated) → GN (32g) / BN-freeze / BN(train)
- Prefers true acceptance columns when present:
    round_trip_error_negdt  > round_trip_error
    symplectic_form_error   > volume_logdet_ratio
- Supports normalized Ω-error: ||J^T Ω J - Ω||_F / sqrt(2q)
  (q read from {vol_probe_q, omega_pairs, q} if present; else pass --q)

Usage
-----
  # from merged CSV -> tables/rtvol_accept.tex
  python scripts/build_acceptance_table.py \
      --csv outputs/paper2_v2/validation_all.csv \
      --out tables/rtvol_accept.tex

  # force normalized Ω with q=16 if not in CSV
  python scripts/build_acceptance_table.py \
      --csv outputs/paper2_v2/validation_all.csv \
      --out tables/rtvol_accept.tex --normalize-omega --q 16

  # OR compute directly from raw metrics under run_dir if CSV is not trustworthy
  python scripts/build_acceptance_table.py \
      --metrics --roots outputs/accept_v2_refresh_omega/resnet18_gn \
                outputs/accept_v2_refresh_omega/resnet18_bnfreeze \
                outputs/accept_v2_refresh_omega/resnet18_bn \
      --out tables/rtvol_accept.tex --normalize-omega
"""

from __future__ import annotations
import argparse, os, json, glob, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd

# ---------- helpers ----------

def median_iqr(x: pd.Series) -> str:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return "--"
    med = float(np.median(x))
    q1, q3 = np.percentile(x, [25, 75])
    iqr = float(q3 - q1)
    # compact formatting (3 sig for med, 2 for IQR)
    return f"{med:.3g} ({iqr:.2g})"

def cond_label(row: pd.Series) -> str | None:
    n = str(row.get("norm", "")).lower()
    if n.startswith("gn"):
        return "GN (32g)"
    if n.startswith("bn"):
        fr  = str(row.get("bn_freeze", "")).lower()
        cal = str(row.get("bn_calibrated", "")).lower()
        if fr in {"stats", "both"} or cal in {"true", "1"}:
            return "BN-freeze"
        return "BN(train)"
    return None

def pick(prefer: str, fallback: str, cols) -> str:
    return prefer if prefer in cols else fallback

def read_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    return df

def read_metrics_roots(roots: list[str]) -> pd.DataFrame:
    """
    Walk each root, read manifest.json (if present) and metrics_*.jsonl, join rows.
    Emit a flat DataFrame union of keys.
    """
    rows = []
    for root in roots:
        for run_dir in sorted(Path(root).rglob("manifest.json")):
            run = run_dir.parent
            manifest = {}
            try:
                manifest = json.loads(run_dir.read_text(encoding="utf-8"))
            except Exception:
                pass
            manifest_flat = flatten(manifest)
            manifest_flat["run_dir"] = str(run)

            metrics_files = sorted(run.glob("metrics_*.jsonl"))
            if not metrics_files:
                # still emit manifest-only row so we see the run
                rows.append(manifest_flat | {"split": None})
                continue
            for mf in metrics_files:
                try:
                    for line in mf.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        if not isinstance(rec, dict):
                            continue
                        rows.append(manifest_flat | rec | {"run_dir": str(run)})
                except Exception:
                    continue
    return pd.DataFrame(rows)

def flatten(d: dict, prefix: str = "", sep: str = "_") -> dict:
    out = {}
    for k, v in d.items():
        kk = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, kk, sep))
        else:
            out[kk] = v
    return out

def extract_q_like(df: pd.DataFrame) -> int | None:
    for cand in ["vol_probe_q", "omega_pairs", "q"]:
        if cand in df.columns:
            try:
                qq = pd.to_numeric(df[cand], errors="coerce").dropna()
                if not qq.empty:
                    # use the mode or median as representative
                    return int(np.median(qq))
            except Exception:
                pass
    return None

def normalize_omega(series: pd.Series, q: int | None) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    if q is None or q <= 0 or not math.isfinite(q):
        warnings.warn("Ω normalization requested but q is unknown; leaving raw values.")
        return vals
    denom = math.sqrt(2.0 * q)
    return vals / denom

# ---------- LaTeX emit ----------

TBL_HEADER = r"""
\begin{table}[H]
\centering
\caption{Small-$\dt$ acceptance summary (ResNet-18). Medians across seeds with IQR in parentheses.
NEG--$\dt$ round-trip and $\Omega$-invariance are lower-is-better.}
\label{tab:rtvol_accept}
\setlength{\tabcolsep}{6pt}
\sisetup{round-mode=places,round-precision=3,detect-weight=true}
\begin{tabular}{l l l}
\toprule
\textbf{Condition} & \textbf{Round-trip} $\downarrow$ & $\boldsymbol{\Omega}$\textbf{-invariance} $\downarrow$\\
\midrule
""".lstrip("\n")

TBL_FOOTER = r"""
\bottomrule
\end{tabular}
\end{table}
""".rstrip("\n")

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", help="Path to merged validation_all.csv")
    g.add_argument("--metrics", action="store_true", help="Walk run_dir roots and read metrics_*.jsonl")

    ap.add_argument("--roots", nargs="+", help="Run roots (when using --metrics)")
    ap.add_argument("--out", required=True, help="Output LaTeX file, e.g., tables/rtvol_accept.tex")
    ap.add_argument("--normalize-omega", action="store_true", help="Normalize Ω as ||...||_F/sqrt(2q)")
    ap.add_argument("--q", type=int, default=None, help="Override q if not present in data")
    args = ap.parse_args()

    if args.csv:
        df = read_csv(args.csv)
    else:
        if not args.roots:
            ap.error("--metrics requires --roots")
        df = read_metrics_roots(args.roots)

    # focus on test rows (probe outputs)
    test = df[df.get("split", "").astype(str).str.lower().eq("test")].copy()
    if test.empty:
        raise SystemExit("No test rows found. Ensure --csv includes probe outputs or use --metrics with roots that have probes.")

    # classify condition
    test["cond"] = test.apply(cond_label, axis=1)
    counts = test["cond"].value_counts(dropna=False)
    print("Condition counts:\n", counts.to_string(), "\n")

    # pick columns and (optionally) normalize Ω
    cols = set(test.columns)
    rt_col = pick("round_trip_error_negdt", "round_trip_error", cols)
    om_col = pick("symplectic_form_error", "volume_logdet_ratio", cols)

    # normalize Ω if requested
    if args.normalize_omega and om_col in test.columns:
        q = args.q if args.q else extract_q_like(test)
        if q is None:
            warnings.warn("Could not infer q; Ω column left unnormalized.")
        else:
            print(f"[info] Normalizing Ω with q={q} → divide by sqrt(2q).")
        test[om_col] = normalize_omega(test[om_col], q)

    # build rows in a stable order
    rows = []
    for c in ["GN (32g)", "BN-freeze", "BN(train)"]:
        g = test[test["cond"] == c]
        rt  = median_iqr(g[rt_col])  if rt_col in g.columns else "--"
        omg = median_iqr(g[om_col])  if om_col in g.columns else "--"
        rows.append((c, rt, omg))

    # emit LaTeX
    body = "\n".join(f"{c} & {rt} & {om} \\\\" for (c, rt, om) in rows)
    tex = f"{TBL_HEADER}{body}{TBL_FOOTER}"
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(tex, encoding="utf-8")
    print(f"[OK] wrote {outp}")

if __name__ == "__main__":
    main()
