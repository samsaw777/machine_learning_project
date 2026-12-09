"""Turn the final-experiment CSVs into evidence tables (markdown) and figures. No model fitting.

Usage: python scripts/summarize_final.py --results results/final
Writes: <results>/final_tables.md and <results>/figures/*.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# same validated palette as scripts/make_plots.py (light surface; aqua/yellow < 3:1 contrast,
# so every figure direct-labels on the axis and the numbers are also given as tables)
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8985"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "font.size": 9.5, "axes.titlesize": 10.5, "figure.facecolor": "white",
                     "axes.facecolor": "white", "legend.frameon": False})

PAPER = {  # paper_reference.md (NeurIPS 2018, Adult rows)
    "catboost_ordered_logloss": 0.270, "catboost_ordered_zero_one": 0.127,
    "plain_vs_ordered": (+1.1, -0.1),
    "ts_vs_ordered": {"naive_te": (+1.1, +0.8), "holdout_te": (+2.1, +2.0), "loo_te": (+5.5, +3.7)},
    "ordered_time_ratio": 1.7,
    "amazon": {"catboost": (0.139, 0.044), "plain_vs_ordered": (-0.6, -1.5),
               "ts_vs_ordered": {"naive_te": (+40, +32), "holdout_te": (+8.3, +8.3), "loo_te": (+4.5, +5.6)}},
}
POINT_ORDER = ["official", "amazon", "baseline", "rarity_8000", "noise_0.2", "noise_0.4", "unseen_0.3", "null_check"]
VARIANT_ORDER = ["naive_te", "holdout_te", "loo_te", "oof_te", "ordered_te", "ordered_te_x4"]


def load(res: Path, sub: str):
    d = res / sub
    if not d.exists():
        return None, None
    m = pd.concat([pd.read_csv(f) for f in sorted(d.glob("metrics_by_seed_*.csv"))], ignore_index=True)
    runs = sum((json.loads(f.read_text()) for f in sorted(d.glob("runs_*.json"))), [])
    m["zero_one"] = 1 - m["accuracy@0.5"]
    return m, pd.DataFrame(runs)


def ms(s: pd.Series, nd=4) -> str:
    s = s.dropna()
    if len(s) == 0:
        return "NA"
    return f"{s.mean():.{nd}f} ± {s.std(ddof=1):.{nd}f}" if len(s) > 1 else f"{s.mean():.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def rel(a: float, b: float) -> str:
    return f"{100 * (a / b - 1):+.1f}%"


def points_present(df):
    return [p for p in POINT_ORDER if p in set(df["point"])]


# ------------------------------------------------------------------ ablation tables
def ablation_tables(m: pd.DataFrame, runs: pd.DataFrame) -> list[str]:
    out = ["## A. CatBoost ablation and stopping rules (items 1 + 2)\n"]
    te = m[m.split == "test"]
    fit = runs.assign(fit_s=runs["timing"].apply(lambda t: t["model_fit_s"]))
    for pt in points_present(te):
        sub = te[te.point == pt]
        ds = sub.dataset.iloc[0]
        rows = []
        for meth, g in sub.groupby("method", sort=False):
            if meth == "oracle_p_true":
                continue
            r = fit[(fit.point == pt) & (fit.method == meth)]
            rows.append({"method": meth, "test AUC": ms(g.roc_auc), "test log loss": ms(g.log_loss),
                         "test zero-one": ms(g.zero_one), "iterations used": ms(r.n_iter.astype(float), 0),
                         "fit time s": ms(r.fit_s, 1)})
        orc = sub[sub.method == "oracle_p_true"]
        note = f" Oracle test AUC {ms(orc.roc_auc)}, log loss {ms(orc.log_loss)}." if len(orc) else ""
        out.append(f"### {ds}: {pt} (mean ± sd over {sub.seed.nunique()} seeds).{note}\n")
        out.append(md_table(pd.DataFrame(rows)) + "\n")

    # Plain vs Ordered, per point, paired by seed
    out.append("### Plain vs Ordered boosting: relative change of Plain vs Ordered (mean of per-seed ratios)\n")
    rows = []
    for pt in points_present(te):
        for ctr in ("default", "ctr1"):
            for stop in ("early", "fixed"):
                p = te[(te.point == pt) & (te.method == f"catboost_Plain_{ctr}_{stop}")].set_index("seed")
                o = te[(te.point == pt) & (te.method == f"catboost_Ordered_{ctr}_{stop}")].set_index("seed")
                if p.empty or o.empty:
                    continue
                rl = 100 * (p.log_loss / o.log_loss - 1)
                rz = 100 * (p.zero_one / o.zero_one - 1)
                da = p.roc_auc - o.roc_auc
                fp = fit[(fit.point == pt) & (fit.method == f"catboost_Plain_{ctr}_{stop}")].set_index("seed").fit_s
                fo = fit[(fit.point == pt) & (fit.method == f"catboost_Ordered_{ctr}_{stop}")].set_index("seed").fit_s
                rows.append({"point": pt, "ctr": ctr, "stopping": stop,
                             "Δ log loss % (per seed)": " / ".join(f"{v:+.1f}" for v in rl),
                             "mean Δ log loss %": f"{rl.mean():+.2f}", "mean Δ zero-one %": f"{rz.mean():+.2f}",
                             "mean Δ AUC (Plain − Ordered)": f"{da.mean():+.4f}",
                             "fit time Ordered / Plain": f"{(fo / fp).mean():.2f}×"})
    out.append(md_table(pd.DataFrame(rows)) + "\n")
    out.append(f"Paper (Table 3, Adult): Plain log loss {PAPER['plain_vs_ordered'][0]:+.1f}%, zero-one "
               f"{PAPER['plain_vs_ordered'][1]:+.1f}% vs Ordered; Ordered ≈{PAPER['ordered_time_ratio']}× slower "
               "(Epsilon, supplementary C.2). Paper (Table 3, Amazon): Plain "
               f"{PAPER['amazon']['plain_vs_ordered'][0]:+.1f}% / {PAPER['amazon']['plain_vs_ordered'][1]:+.1f}%.\n")

    # stopping-rule effect for HGB
    out.append("### HGB: fixed 300 iterations vs validation-selected iterations (Δ = valsel − fixed, mean over seeds)\n")
    rows = []
    for pt in points_present(te):
        for enc in ("naive_te", "oof_te", "ordered_te"):
            f_ = te[(te.point == pt) & (te.method == f"{enc}+hgb_fixed")].set_index("seed")
            v_ = te[(te.point == pt) & (te.method == f"{enc}+hgb_valsel")].set_index("seed")
            if f_.empty or v_.empty:
                continue
            it = fit[(fit.point == pt) & (fit.method == f"{enc}+hgb_valsel")].n_iter
            rows.append({"point": pt, "encoder": enc, "Δ test AUC": f"{(v_.roc_auc - f_.roc_auc).mean():+.4f}",
                         "Δ test log loss": f"{(v_.log_loss - f_.log_loss).mean():+.4f}",
                         "selected iterations": "/".join(str(int(i)) for i in it)})
    out.append(md_table(pd.DataFrame(rows)) + "\n")
    return out


# ------------------------------------------------------------------ encoder-variant tables
def variant_tables(m: pd.DataFrame, runs: pd.DataFrame) -> list[str]:
    out = ["## B. Target-statistic variants with the same HGB (item 3)\n"]
    te = m[m.split == "test"]
    tr = m[m.split == "train_resub"]
    for pt in points_present(te):
        sub = te[te.point == pt]
        rows = []
        for prior in ("0.5", "base_rate"):
            for v in VARIANT_ORDER:
                g = sub[(sub.method == v) & (sub.prior.astype(str) == prior)]
                if g.empty:
                    continue
                gr = tr[(tr.point == pt) & (tr.method == v) & (tr.prior.astype(str) == prior)]
                rr = runs[(runs.point == pt) & (runs.method == v) & (runs.prior.astype(str) == prior)]
                rows.append({"prior": prior, "variant": v, "test AUC": ms(g.roc_auc), "test log loss": ms(g.log_loss),
                             "test zero-one": ms(g.zero_one), "train (resub) AUC": ms(gr.roc_auc),
                             "rows used to fit model": int(rr.n_model_fit_rows.mean())})
        orc = sub[sub.method == "oracle_p_true"]
        note = f" Oracle test AUC {ms(orc.roc_auc)}." if len(orc) else ""
        out.append(f"### {sub.dataset.iloc[0]}: {pt}.{note}\n")
        out.append(md_table(pd.DataFrame(rows)) + "\n")

    # paper Table 4 analogue: relative to ordered_te (same prior), Adult
    out.append("### Paper Table 4 analogue: change relative to ordered TS (log loss / zero-one), mean of per-seed ratios\n")
    rows = []
    for pt in points_present(te):
        for prior in ("0.5", "base_rate"):
            o = te[(te.point == pt) & (te.method == "ordered_te") & (te.prior.astype(str) == prior)].set_index("seed")
            if o.empty:
                continue
            row = {"point": pt, "prior": prior}
            for v in ("naive_te", "holdout_te", "loo_te", "oof_te", "ordered_te_x4"):
                g = te[(te.point == pt) & (te.method == v) & (te.prior.astype(str) == prior)].set_index("seed")
                rl = (100 * (g.log_loss / o.log_loss - 1)).mean()
                rz = (100 * (g.zero_one / o.zero_one - 1)).mean()
                row[v] = f"{rl:+.1f}% / {rz:+.1f}%"
            rows.append(row)
    out.append(md_table(pd.DataFrame(rows)) + "\n")
    p = PAPER["ts_vs_ordered"]
    out.append(f"Paper (Table 4, Adult, inside CatBoost Ordered mode): greedy {p['naive_te'][0]:+.1f}% / {p['naive_te'][1]:+.1f}%, "
               f"holdout {p['holdout_te'][0]:+.1f}% / {p['holdout_te'][1]:+.1f}%, "
               f"leave-one-out {p['loo_te'][0]:+.1f}% / {p['loo_te'][1]:+.1f}%. "
               "Paper (Table 4, Amazon): greedy +40% / +32%, holdout +8.3% / +8.3%, leave-one-out +4.5% / +5.6%.\n")
    return out


def audit_section(res: Path) -> list[str]:
    out = ["## C. Audit, hardware and cost (item 4)\n"]
    for sub in ("ablation", "encoder_variants"):
        for f in sorted((res / sub).glob("manifest_*.json")):
            mf = json.loads(f.read_text())
            hw = mf["env"].get("hardware", {})
            out.append(f"- **{sub}** ({', '.join(mf['datasets'])}): runtime {mf['runtime_s'] / 60:.1f} min, "
                       f"peak RSS {mf['peak_rss_mb']:.0f} MB; {hw.get('cpu')} · {hw.get('logical_cpus')} logical CPUs · "
                       f"{hw.get('ram_gb')} GB RAM · GPU used: {hw.get('gpu_used')}; label audit: {mf['label_audit']}")
    log = res / "pytest_log.txt"
    if log.exists():
        out.append(f"- tests: `{log.read_text().strip().splitlines()[-1]}`")
    return out + [""]


# ------------------------------------------------------------------ figures
def fig_plain_vs_ordered(m: pd.DataFrame, figs: Path):
    te = m[m.split == "test"]
    pts = points_present(te)
    vals, errs = [], []
    for pt in pts:
        p = te[(te.point == pt) & (te.method == "catboost_Plain_default_early")].set_index("seed")
        o = te[(te.point == pt) & (te.method == "catboost_Ordered_default_early")].set_index("seed")
        r = 100 * (p.log_loss / o.log_loss - 1)
        vals.append(r.mean())
        errs.append(r.std(ddof=1) if len(r) > 1 else 0)
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(pts) + 1.4))
    y = np.arange(len(pts))[::-1]
    ax.barh(y, vals, height=0.55, color=BLUE, xerr=errs, error_kw=dict(ecolor=MUTED, lw=1, capsize=3))
    paper_pts = [(pt, v) for pt, v in (("official", PAPER["plain_vs_ordered"][0]),
                                        ("amazon", PAPER["amazon"]["plain_vs_ordered"][0])) if pt in pts]
    if paper_pts:
        ax.plot([v for _, v in paper_pts], [y[pts.index(pt)] for pt, _ in paper_pts], marker="D", ms=8,
                color=ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none",
                label="paper's value (Table 3)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, ["adult" if p == "official" else "amazon" if p == "amazon" else f"synthetic: {p}" for p in pts])
    ax.set_xlabel("test log loss of Plain relative to Ordered, % (positive = Ordered better)")
    fig.suptitle("CatBoost Plain vs Ordered boosting (default CTRs, early stopping), mean ± sd over seeds",
                 x=0.01, ha="left", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:+.1f}%", (v, yi), xytext=(4 if v >= 0 else -4, 6), textcoords="offset points",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(figs / "final_plain_vs_ordered.png", dpi=200)
    plt.close(fig)


def fig_variants(m: pd.DataFrame, figs: Path):
    te = m[m.split == "test"]
    pts = points_present(te)
    fig, axes = plt.subplots(1, len(pts), figsize=(2.3 * len(pts) + 1.2, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(VARIANT_ORDER))[::-1]
    for ax, pt in zip(axes, pts):
        for prior, color, marker, dy in (("0.5", BLUE, "o", 0.12), ("base_rate", ORANGE, "s", -0.12)):
            means = [te[(te.point == pt) & (te.method == v) & (te.prior.astype(str) == prior)].log_loss.mean()
                     for v in VARIANT_ORDER]
            ax.plot(means, y + dy, marker=marker, ms=6.5, linestyle="none", color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=f"prior {prior}")
        ax.set_title("adult" if pt == "official" else pt, loc="left")  # amazon keeps its name
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_yticks(y, VARIANT_ORDER)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=2)
    fig.suptitle("Target-statistic variants + same HGB: test log loss (lower is better; own x-scale per panel)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(figs / "final_encoder_variants_logloss.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    res = Path(ap.parse_args().results)
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    md = ["# Final-experiment tables (generated by scripts/summarize_final.py; do not edit by hand)\n",
          "Higher AUC is better; lower log loss and zero-one loss (= 1 − accuracy@0.5) are better. "
          "± is the sample sd over seeds (run-to-run variation, not a confidence interval).\n"]
    am, ar = load(res, "ablation")
    if am is not None:
        md += ablation_tables(am, ar)
        fig_plain_vs_ordered(am, figs)
    vm, vr = load(res, "encoder_variants")
    if vm is not None:
        md += variant_tables(vm, vr)
        fig_variants(vm, figs)
    md += audit_section(res)
    (res / "final_tables.md").write_text("\n".join(md))
    print(f"wrote {res / 'final_tables.md'} and figures in {figs}")


if __name__ == "__main__":
    main()
