#!/usr/bin/env python3
"""
Two analyses of the main LightGBM model, on the same features, split and abstention rule as baselines.py.

  python analysis.py --feats feats --out ../data --seeds 5

1. Feature-group ablation: retrain LightGBM without each group of features (and with only
   own-lane or only other-lane features) and measure what is lost.
2. Dangerous GO calls split by the true signal state: red vs. yellow (both are labeled STOP).
3. Error vs. time since the light changed: how the full model does in the seconds after a lane's
   light turns green or red.

Writes:
  <out>/ablation_results.csv     one row per (config, seed): metrics at --thr and at --match-cov coverage
  <out>/danger_by_state.csv      GO calls on true-STOP rows, red vs. yellow
  <out>/time_since_change.csv    one row per (transition, seconds since change): rows, coverage, error
"""
import argparse
import os

import numpy as np
import pandas as pd

from baselines import abstain, at_coverage, fit_lgbm, load, metrics, STEP_T
from train import META, no_evidence

GROUPS = {
    "approach": ["n_app", "n_app_prev", "n_app_stopped", "app_frac_stopped", "app_mean_spd",
                 "lead_dist", "lead_spd", "lead_dspd"],
    "crossing": ["n_crs", "n_crs_prev", "crs_mean_spd"],
    "conflicting": ["conf_n_crs", "conf_n_app_stopped", "conf_max_spd"],
    "opposing": ["opp_n_crs"],
    "parallel": ["par_n_crs", "par_n_app_stopped"],
}
OWN = ["approach", "crossing"]
OTHER = ["conflicting", "opposing", "parallel"]
# Waymo LaneState codes behind the STOP label (scenario.proto TrafficSignalLaneState.State)
STATE_GROUPS = {"red": [1, 4, 7],        # ARROW_STOP, STOP, FLASHING_STOP
                "yellow": [2, 5, 8]}     # ARROW_CAUTION, CAUTION, FLASHING_CAUTION
HZ = 10          # scenario steps per second
MAX_DT = 6.0     # rows further than this from a change are pooled into one bucket


def configs(feats):
    grouped = sum(GROUPS.values(), [])
    missing = set(feats) ^ set(grouped)
    if missing:
        raise ValueError(f"feature groups don't match the data's feature columns: {sorted(missing)}")
    out = {"all": feats}
    for g in GROUPS:
        out[f"drop_{g}"] = [f for f in feats if f not in GROUPS[g]]
    out["own_lane_only"] = sum((GROUPS[g] for g in OWN), [])
    out["other_lanes_only"] = sum((GROUPS[g] for g in OTHER), [])
    return out


def time_since_change(df):
    """Seconds since this lane's label last flipped, and which way it flipped.
    Rows are sorted by scenario, lane, t (load() does this). A change counts only between
    consecutive samples exactly STEP_T steps apart; a gap (dropped UNKNOWN rows) or the start of
    the lane's record starts a new segment where no change has been seen yet."""
    same = ((df.scenario_id == df.scenario_id.shift()) & (df.lane_id == df.lane_id.shift())
            & (df.t - df.t.shift() == STEP_T))
    flip = same & (df.label != df.label.shift())
    event = flip | ~same
    t_event = df.t.where(event).ffill()
    kind = pd.Series(np.where(flip, np.where(df.label == "GO", "turned_green", "turned_red"), "none"),
                     index=df.index).where(event).ffill()
    dt = (df.t - t_event) / HZ
    return dt.to_numpy(), kind.to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", default="../data")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--thr", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--match-cov", type=float, default=0.5)
    ap.add_argument("--parts", default="ablation,timing",
                    help="'ablation' retrains every feature-group config (slow); the state and "
                         "time-since-change breakdowns always run on the full model, seed 0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, split = load(a.feats, a.test_frac)
    tr, va, te = split == "train", split == "val", split == "test"
    feats = [c for c in df.columns if c not in META]
    classes = sorted(df.label.unique())                      # ["GO", "STOP"]
    y = df.label.map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
    y_te = df.label.to_numpy(dtype=object)[te]
    noev = no_evidence(df[te]).to_numpy()                     # same abstention rows for every config
    print(f"{len(df):,} rows | train {tr.sum():,} | val {va.sum():,} | test {te.sum():,}")

    # ------------------------------------------------ 1. ablation
    rows, full_prob = [], None
    for name, cols in (configs(feats).items() if "ablation" in a.parts else []):
        for seed in range(a.seeds):
            b = fit_lgbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va], seed)
            prob = b.predict(df.loc[te, cols], num_iteration=b.best_iteration)
            if name == "all" and seed == 0:
                full_prob = prob
            c, ac, dg = metrics(y_te, abstain(prob, classes, noev, a.thr))
            _, ac_m, dg_m = at_coverage(y_te, prob, classes, noev, a.match_cov)
            rows.append(dict(config=name, n_features=len(cols), seed=seed, coverage=c, accuracy=ac,
                             go_when_stop=dg, acc_matched=ac_m, go_when_stop_matched=dg_m))
            print(f"{name:<17} seed {seed}  coverage {c:6.1%}  acc {ac:6.1%}  GwS {dg:6.2%}  "
                  f"| @{a.match_cov:.0%}: err {1 - ac_m:6.2%}  GwS {dg_m:6.2%}")
    if rows:
        pd.DataFrame(rows).to_csv(f"{a.out}/ablation_results.csv", index=False)
    if full_prob is None:
        b = fit_lgbm(df.loc[tr, feats], y[tr], df.loc[va, feats], y[va], 0)
        full_prob = b.predict(df.loc[te, feats], num_iteration=b.best_iteration)
    pred = abstain(full_prob, classes, noev, a.thr)

    # ------------------------------------------------ 2. dangerous calls by the true signal state
    # STOP merges red and yellow (CAUTION). Split them back apart using Waymo's raw lane state.
    state = df.raw_state.to_numpy()[te]
    committed_stop = (pred != None) & (y_te == "STOP")  # noqa: E711
    out = []
    for name, codes in STATE_GROUPS.items():
        sel = committed_stop & np.isin(state, codes)
        danger = sel & (pred == "GO")
        out.append(dict(true_state=name, committed_rows=int(sel.sum()), go_calls=int(danger.sum()),
                        go_when_stop=danger.sum() / max(sel.sum(), 1)))
    by_state = pd.DataFrame(out)
    by_state["share_of_go_calls"] = by_state.go_calls / by_state.go_calls.sum()
    assert by_state.committed_rows.sum() == committed_stop.sum(), "every STOP state must be in a group"
    by_state.to_csv(f"{a.out}/danger_by_state.csv", index=False)
    print(by_state.round(4).to_string(index=False))

    # ------------------------------------------------ 3. time since change (full model, seed 0)
    dt, kind = time_since_change(df)
    dt, kind = dt[te], kind[te]
    bucket = np.where(kind == "none", np.nan, np.minimum(dt, MAX_DT))
    out = []
    for k in ["turned_green", "turned_red", "none"]:
        sel_k = kind == k
        for d in (np.unique(bucket[sel_k]) if k != "none" else [np.nan]):
            sel = sel_k & ((bucket == d) if k != "none" else True)
            c, ac, dg = metrics(y_te[sel], pred[sel])
            out.append(dict(transition=k, seconds=d, rows=int(sel.sum()), coverage=c,
                            error=1 - ac, go_when_stop=dg))
    tsc = pd.DataFrame(out)
    assert tsc.rows.sum() == te.sum(), "time-since-change buckets must cover every test row"
    tsc.to_csv(f"{a.out}/time_since_change.csv", index=False)
    with pd.option_context("display.width", 160):
        print(tsc.round(4).to_string(index=False))
    print(f"\nsaved {a.out}/ablation_results.csv, {a.out}/time_since_change.csv")


if __name__ == "__main__":
    main()
