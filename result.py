#!/usr/bin/env python3
"""
Plot and summarize the baseline comparison written by model/baselines.py.

  python result.py            # reads data/baseline_results.csv and data/threshold_sweep.csv
                              # (and data/ablation_results.csv, data/time_since_change.csv if present)

Writes:
  data/summary.csv                     mean ± std per model, plus Welch t-tests vs LightGBM
  data/fig_coverage_tradeoff.png       error and GO-when-STOP vs coverage, every model
  data/fig_matched_coverage.png        error and GO-when-STOP with every model at 50% coverage
  data/ablation_summary.csv            what each feature group adds, Welch t-tests vs the full model
  data/fig_ablation.png                added error / GO-when-STOP when each feature group is removed
  data/fig_time_since_change.png       error and coverage in the seconds after a light changes
Each figure is also written as a vector .pdf next to its .png, for the written report.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NAMES = {"rule": "Rule baseline", "majority": "Majority class", "logreg": "Logistic regression",
         "rf": "Random forest", "mlp": "MLP", "gru": "GRU (2 s history)", "lgbm": "LightGBM"}
LEARNED = ["logreg", "rf", "mlp", "gru", "lgbm"]
# LightGBM (the main model) and the GRU (best challenger) get color; other baselines recede to gray.
COLOR = {"lgbm": "#d98e04", "gru": "#3b6ea8", "logreg": "#a6a6a6", "rf": "#7a7a7a", "mlp": "#4f4f4f",
         "rule": "#191919"}
STYLE = {"logreg": ":", "rf": "--", "mlp": "-."}   # gray baselines differ in shade, line style and marker
MARKER = {"gru": "o", "logreg": "s", "rf": "^", "mlp": "v"}   # LightGBM is the only line without markers
MIN_COV = 0.10   # below this a threshold commits on too few rows for a stable rate
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})   # embed TrueType, not Type 3, in the PDF copies


def save(fig, name):
    """PNG for the README, vector PDF for the written report."""
    fig.savefig(f"{DATA}/{name}.png", dpi=200)
    fig.savefig(f"{DATA}/{name}.pdf")
    plt.close(fig)


def summarize(res):
    g = res.groupby("model", sort=False)
    out = g[["coverage", "accuracy", "go_when_stop", "acc_matched", "go_when_stop_matched",
             "latency_ms", "train_s"]].mean()
    std = g[["accuracy", "go_when_stop", "acc_matched", "go_when_stop_matched"]].std().add_suffix("_std")
    out = out.join(std)
    out["n_seeds"] = g.size()
    ref = res[res.model == "lgbm"]
    for col in ["acc_matched", "go_when_stop_matched"]:
        p = {}
        for m in LEARNED:
            if m == "lgbm":
                continue
            p[m] = stats.ttest_ind(ref[col], res[res.model == m][col], equal_var=False).pvalue
        out[f"{col}_p_vs_lgbm"] = pd.Series(p)
    out.index = [NAMES.get(i, i) for i in out.index]
    return out


def fig_tradeoff(sweep, res):
    s = sweep.groupby(["model", "thr"], as_index=False)[["coverage", "accuracy", "go_when_stop"]].mean()
    rule = res[res.model == "rule"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, label in [(axes[0], "accuracy", "Error rate when committed (%)"),
                           (axes[1], "go_when_stop", "GO-when-STOP rate (%)")]:
        for m in ["logreg", "rf", "mlp", "gru", "lgbm"]:
            d = s[(s.model == m) & (s.coverage >= MIN_COV)].sort_values("coverage")
            y = (1 - d[col]) if col == "accuracy" else d[col]
            # markers keep the lines apart in grayscale; staggered so overlapping curves don't stack them
            i = list(MARKER).index(m) if m in MARKER else 0
            mk = dict(marker=MARKER[m], ms=4, markevery=(0.02 * i, 0.08)) if m in MARKER else {}
            ax.plot(d.coverage * 100, y * 100, color=COLOR[m], lw=2, label=NAMES[m],
                    ls=STYLE.get(m, "-"), zorder=3 if m in ("lgbm", "gru") else 2, **mk)
        ry = (1 - rule.accuracy) if col == "accuracy" else rule.go_when_stop
        ax.scatter([rule.coverage * 100], [ry * 100], s=60, marker="D", color=COLOR["rule"],
                   edgecolor="white", linewidth=2, zorder=4, label=NAMES["rule"])
        ax.axvline(50, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
        ax.set_xlabel("Coverage: % of test examples the model commits on")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(bottom=0)
    axes[0].set_title("Error vs. coverage", loc="left", color=TEXT, fontweight="bold")
    axes[1].set_title("Dangerous GO calls vs. coverage", loc="left", color=TEXT, fontweight="bold")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_coverage_tradeoff")


def fig_matched(res):
    g = res[res.model.isin(LEARNED)].groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    order = (1 - mean.acc_matched).sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, label in [(axes[0], "acc_matched", "Error rate at 50% coverage (%)"),
                           (axes[1], "go_when_stop_matched", "GO-when-STOP at 50% coverage (%)")]:
        v = (1 - mean.loc[order, col]) if col == "acc_matched" else mean.loc[order, col]
        e = std.loc[order, col]
        y = np.arange(len(order))
        ax.barh(y, v * 100, xerr=e * 100, height=0.6, color=[COLOR[m] for m in order],
                edgecolor="white", linewidth=2, error_kw=dict(ecolor=MUTED, lw=1, capsize=3))
        pad = max(v * 100) * 0.03
        for yi, vi, ei in zip(y, v, e):
            ax.text((vi + ei) * 100 + pad, yi, f"{vi * 100:.2f}%", va="center", color=TEXT, fontsize=9)
        ax.set_yticks(y, [NAMES[m] for m in order])
        ax.set_xlabel(label)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(v * 100) * 1.3)
    axes[0].set_title("Error when committed", loc="left", color=TEXT, fontweight="bold")
    axes[1].set_title("Dangerous GO calls", loc="left", color=TEXT, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_matched_coverage")


ABL_NAMES = {"drop_approach": "Without own-lane approach", "drop_crossing": "Without own-lane crossing",
             "drop_conflicting": "Without conflicting traffic", "drop_opposing": "Without opposing traffic",
             "drop_parallel": "Without parallel traffic", "own_lane_only": "Own lane only",
             "other_lanes_only": "Other lanes only"}


def summarize_ablation(abl):
    """Error / GO-when-STOP at matched coverage per config, change vs. the full model, Welch p vs. full."""
    abl = abl.assign(err_matched=1 - abl.acc_matched)
    ref = abl[abl.config == "all"]
    rows = []
    for cfg, d in abl.groupby("config", sort=False):
        r = dict(config=cfg, n_features=d.n_features.iloc[0], n_seeds=len(d))
        for col in ["err_matched", "go_when_stop_matched"]:
            r[col] = d[col].mean()
            r[f"{col}_std"] = d[col].std()
            r[f"{col}_delta"] = d[col].mean() - ref[col].mean()
            r[f"{col}_p_vs_all"] = (np.nan if cfg == "all" else
                                    stats.ttest_ind(ref[col], d[col], equal_var=False).pvalue)
        rows.append(r)
    return pd.DataFrame(rows).set_index("config")


def signed(v):
    """Change in points to 2 decimals, as in the report's ablation table: '+0.32', '−0.01', '0.00'."""
    return "0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "−")


def fig_ablation(summ):
    s = summ.drop(index="all").sort_values("err_matched_delta")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    y = np.arange(len(s))
    for ax, col, label in [(axes[0], "err_matched", "Added error at 50% coverage (points)"),
                           (axes[1], "go_when_stop_matched", "Added GO-when-STOP at 50% coverage (points)")]:
        v, e = s[f"{col}_delta"] * 100, s[f"{col}_std"] * 100
        ax.barh(y, v, xerr=e, height=0.6, color="#5a636b", edgecolor="white", linewidth=2,
                error_kw=dict(ecolor=MUTED, lw=1, capsize=3))
        span = max(v.abs().max() + e.max(), 0.1)
        for yi, vi, ei in zip(y, v, e):
            ax.text(vi + ei + span * 0.03 if vi >= 0 else vi - ei - span * 0.03, yi,
                    signed(vi),
                    va="center", ha="left" if vi >= 0 else "right", color=TEXT, fontsize=9)
        ax.axvline(0, color=MUTED, lw=0.8)
        # leave room on the left only when a bar is negative (its label sits left of it)
        left = (v - e).min() - span * 0.25 if v.min() < 0 else -span * 0.02
        ax.set_xlim(left, v.max() + e.max() + span * 0.3)
        ax.set_xlabel(label)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [ABL_NAMES[c] for c in s.index])
    axes[0].set_title("Error when committed", loc="left", color=TEXT, fontweight="bold")
    axes[1].set_title("Dangerous GO calls", loc="left", color=TEXT, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_time_since_change(tsc):
    styles = {"turned_green": ("Light just turned green (label GO)", "#191919", "-"),
              "turned_red": ("Green just ended: yellow, then red (label STOP)", "#d98e04", "-")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (label, color, ls) in styles.items():
        d = tsc[tsc.transition == k].sort_values("seconds")
        for ax, col in [(axes[0], "error"), (axes[1], "coverage")]:
            ax.plot(d.seconds, d[col] * 100, color=color, ls=ls, lw=2, marker="o", ms=5, label=label)
    none = tsc[tsc.transition == "none"].iloc[0]
    for ax, col in [(axes[0], "error"), (axes[1], "coverage")]:
        ax.axhline(none[col] * 100, color=MUTED, lw=1, ls=(0, (2, 3)),
                   label="No change seen in the scenario")
        ticks = sorted(tsc.seconds.dropna().unique())
        ax.set_xticks([t for t in ticks if t == int(t)],
                      [f"{int(t)}+" if t == max(ticks) else f"{int(t)}" for t in ticks if t == int(t)])
        ax.set_xlabel("Seconds since the light changed")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Error rate when committed (%)")
    axes[1].set_ylabel("Coverage (%)")
    axes[0].set_title("Error after a change", loc="left", color=TEXT, fontweight="bold")
    axes[1].set_title("How often it commits", loc="left", color=TEXT, fontweight="bold")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig_time_since_change")


def main():
    res = pd.read_csv(f"{DATA}/baseline_results.csv")
    sweep = pd.read_csv(f"{DATA}/threshold_sweep.csv")
    summary = summarize(res)
    summary.to_csv(f"{DATA}/summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(4).to_string())
    fig_tradeoff(sweep, res)
    fig_matched(res)
    print(f"\nsaved {DATA}/summary.csv, fig_coverage_tradeoff.png, fig_matched_coverage.png")

    # written by model/analysis.py
    if os.path.exists(f"{DATA}/ablation_results.csv"):
        abl = summarize_ablation(pd.read_csv(f"{DATA}/ablation_results.csv"))
        abl.to_csv(f"{DATA}/ablation_summary.csv")
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print("\n" + abl.round(4).to_string())
        fig_ablation(abl)
        print(f"saved {DATA}/ablation_summary.csv, fig_ablation.png")
    if os.path.exists(f"{DATA}/time_since_change.csv"):
        fig_time_since_change(pd.read_csv(f"{DATA}/time_since_change.csv"))
        print(f"saved {DATA}/fig_time_since_change.png")


if __name__ == "__main__":
    main()
