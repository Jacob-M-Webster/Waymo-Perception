#!/usr/bin/env python3
"""
Scenario-level bootstrap confidence intervals for the main results.

  python bootstrap.py --feats feats --out ../data --reps 2000

The seed-to-seed spread reported by baselines.py and analysis.py holds the test set fixed. Rows
from one scenario are strongly correlated, so this script measures test-set uncertainty instead:
every model is trained once (seed 0), its decision on every test row is fixed, and the test
scenarios are resampled with replacement --reps times. A difference between two models is
bootstrapped in pairs (both are scored on the same resample), so scenarios that are hard for
both models do not widen it.

Settings (same features, split and no-evidence rule as baselines.py):
  threshold   rule baseline and LightGBM at --thr and 0.9; LightGBM's GO-when-STOP also split
              into true red and true yellow
  matched     every learned model at --match-cov coverage, and its difference from LightGBM
  ablation    LightGBM per feature-group config at --match-cov coverage, and its difference from
              the full model

Writes:
  <out>/bootstrap_ci.csv   one row per (setting, model, metric): the estimate on the full test set,
                           the 95% percentile interval, and for differences a two-sided bootstrap p
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from analysis import STATE_GROUPS, configs
from baselines import GRU, MLP, dense_matrix, fit_lgbm, fit_torch, load, predict_torch, sequences
from train import META, no_evidence, rule_baseline

import lightgbm as lgb

GO, STOP, ABSTAIN = 0, 1, -1          # column order of sorted(labels) = ["GO", "STOP"]


def decisions(prob, noev, thr=None, cov=None):
    """Per-row decision: GO / STOP / ABSTAIN. Either a confidence threshold, or commit on the `cov`
    fraction of ALL rows the model is most confident about (baselines.at_coverage)."""
    pred = prob.argmax(1)
    if thr is not None:
        keep = ~noev & (prob.max(1) >= thr)
    else:
        conf = np.where(noev, -1.0, prob.max(1))
        keep = np.zeros(len(prob), bool)
        keep[np.argsort(-conf, kind="stable")[:int(round(cov * len(prob)))]] = True
        keep &= ~noev
    return np.where(keep, pred, ABSTAIN)


def per_scenario(dec, y, sid, n_scen, state=None):
    """Counts per scenario, so one bootstrap replicate is a weighted sum over scenarios."""
    commit, stop = dec != ABSTAIN, y == STOP
    cols = dict(rows=np.ones(len(dec), bool), commit=commit, correct=commit & (dec == y),
                stop_commit=commit & stop, go_on_stop=commit & stop & (dec == GO))
    if state is not None:
        for name, codes in STATE_GROUPS.items():
            s = np.isin(state, codes)
            cols[f"{name}_commit"] = cols["stop_commit"] & s
            cols[f"{name}_go"] = cols["go_on_stop"] & s
    return {k: np.bincount(sid, weights=v.astype(np.float64), minlength=n_scen) for k, v in cols.items()}


def metric_values(sums, W):
    """Metrics for each row of the scenario-weight matrix W (one row per replicate)."""
    t = {k: W @ v for k, v in sums.items()}
    out = dict(coverage=t["commit"] / t["rows"], error=1 - t["correct"] / t["commit"],
               go_when_stop=t["go_on_stop"] / t["stop_commit"])
    for name in STATE_GROUPS:
        if f"{name}_commit" in t:
            out[f"go_when_stop_{name}"] = t[f"{name}_go"] / t[f"{name}_commit"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", default="../data")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--thr", type=float, default=0.8)
    ap.add_argument("--match-cov", type=float, default=0.5)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df, split = load(a.feats, a.test_frac)
    tr, va, te = split == "train", split == "val", split == "test"
    feats = [c for c in df.columns if c not in META]
    y = df.label.map({"GO": GO, "STOP": STOP}).to_numpy(np.int64)
    y_te = y[te]
    noev = no_evidence(df[te]).to_numpy()
    sid, scen = pd.factorize(df.scenario_id[te])
    S = len(scen)
    print(f"test: {te.sum():,} rows in {S:,} scenarios | {a.reps} resamples | device {device}")

    # ------------------------------------------------ fixed per-row decisions, seed 0
    dec, state_of = {}, {}
    raw_tr, raw_va, raw_te = df.loc[tr, feats], df.loc[va, feats], df.loc[te, feats]

    rule = rule_baseline(df[te])
    dec[("threshold", "rule")] = np.select([rule == "GO", rule == "STOP"], [GO, STOP], ABSTAIN)
    b = fit_lgbm(raw_tr, y[tr], raw_va, y[va], a.seed)
    p_lgbm = b.predict(raw_te, num_iteration=b.best_iteration)
    dec[("threshold", f"lgbm_thr{a.thr}")] = decisions(p_lgbm, noev, thr=a.thr)
    dec[("threshold", "lgbm_thr0.9")] = decisions(p_lgbm, noev, thr=0.9)
    state_of[("threshold", f"lgbm_thr{a.thr}")] = df.raw_state.to_numpy()[te]

    prob = {"lgbm": p_lgbm}
    X = dense_matrix(df, feats, tr)
    Xseq = sequences(df, X)
    torch_models = {"logreg": lambda: nn.Linear(X.shape[1], 2), "mlp": lambda: MLP(X.shape[1]),
                    "gru": lambda: GRU(Xseq.shape[2])}
    for name, make in torch_models.items():
        Z = Xseq if name == "gru" else X
        m = fit_torch(make(), Z[tr], y[tr], Z[va], y[va], a.seed, device)
        prob[name] = predict_torch(m, Z[te], device)
        print(f"trained {name}")
    params = dict(objective="binary", boosting="rf", num_leaves=255, min_data_in_leaf=100,
                  feature_fraction=0.6, bagging_fraction=0.632, bagging_freq=1, seed=a.seed, verbose=-1)
    p1 = lgb.train(params, lgb.Dataset(raw_tr, y[tr]), 200).predict(raw_te)
    prob["rf"] = np.c_[1 - p1, p1]
    for name in ["logreg", "rf", "mlp", "gru", "lgbm"]:
        dec[("matched", name)] = decisions(prob[name], noev, cov=a.match_cov)

    for name, cols in configs(feats).items():
        if name == "all":
            p = p_lgbm
        else:
            bb = fit_lgbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va], a.seed)
            p = bb.predict(df.loc[te, cols], num_iteration=bb.best_iteration)
        dec[("ablation", name)] = decisions(p, noev, cov=a.match_cov)
        print(f"trained ablation config {name}")

    # ------------------------------------------------ bootstrap over scenarios
    rng = np.random.default_rng(a.seed)
    W = rng.multinomial(S, np.full(S, 1.0 / S), size=a.reps).astype(np.float64)
    ones = np.ones((1, S))
    sums = {k: per_scenario(d, y_te, sid, S, state_of.get(k)) for k, d in dec.items()}
    point = {k: metric_values(s, ones) for k, s in sums.items()}
    reps = {k: metric_values(s, W) for k, s in sums.items()}
    refs = {"matched": "lgbm", "ablation": "all"}

    rows = []
    for (setting, model), vals in reps.items():
        for metric, r in vals.items():
            rows.append(dict(setting=setting, model=model, metric=metric, kind="value",
                             estimate=point[(setting, model)][metric][0],
                             ci_lo=np.percentile(r, 2.5), ci_hi=np.percentile(r, 97.5), p_boot=np.nan))
            ref = refs.get(setting)
            if ref and model != ref and metric in ("error", "go_when_stop"):
                d = r - reps[(setting, ref)][metric]
                rows.append(dict(setting=setting, model=model, metric=metric, kind=f"minus_{ref}",
                                 estimate=point[(setting, model)][metric][0] - point[(setting, ref)][metric][0],
                                 ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                                 p_boot=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    out = pd.DataFrame(rows)
    out.to_csv(f"{a.out}/bootstrap_ci.csv", index=False)
    show = out.assign(**{c: out[c] * 100 for c in ["estimate", "ci_lo", "ci_hi"]})
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(show.round(3).to_string(index=False))
    print(f"\nsaved {a.out}/bootstrap_ci.csv (rates as fractions; differences are model minus reference)")


if __name__ == "__main__":
    main()
