#!/usr/bin/env python3
"""
Compare LightGBM against stronger baselines on the same features, split and abstention rule.

  python baselines.py --feats feats --out ../data --seeds 3

Models:
  rule        hand-written rules (same as train.py)
  majority    always predict the most common training class
  logreg      logistic regression (PyTorch)
  rf          random forest (LightGBM in random-forest mode)
  mlp         2-layer MLP (PyTorch)
  gru         GRU over the lane's last 4 samples (2 s of history) (PyTorch)
  lgbm        LightGBM gradient boosting (the main model, same params as train.py)

Every learned model abstains on the same no-evidence rows as train.py, and otherwise commits
only when its top class probability >= --thr. Learned models run with --seeds random seeds.

Writes:
  <out>/baseline_results.csv   one row per (model, seed) at --thr, plus accuracy / GO-when-STOP
                               with every model forced to the same coverage (--match-cov)
  <out>/threshold_sweep.csv    coverage / accuracy / GO-when-STOP per (model, seed, threshold)
"""
import argparse
import glob
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from train import META, no_evidence, rule_baseline

SEQ_LEN = 4        # samples of history per lane for the GRU (0.5 s apart -> 2 s)
STEP_T = 5         # steps between consecutive samples (extract_features.STEP)
THRESHOLDS = np.round(np.arange(0.50, 0.995, 0.01), 2)


# ---------------------------------------------------------------- data

def load(feats_dir, test_frac):
    df = pd.concat([pd.read_parquet(p) for p in glob.glob(f"{feats_dir}/*.parquet")],
                   ignore_index=True)
    df.loc[df.label == "CAUTION", "label"] = "STOP"   # same as train.py --merge-caution
    df = df.sort_values(["scenario_id", "lane_id", "t"]).reset_index(drop=True)
    shards = sorted(df.shard.unique())
    n_test = max(1, int(round(len(shards) * test_frac)))
    test_shards, rest = set(shards[-n_test:]), shards[:-n_test]
    val_shards = set(rest[-max(1, len(rest) // 10):])
    split = np.where(df.shard.isin(test_shards), "test",
                     np.where(df.shard.isin(val_shards), "val", "train"))
    return df, split


def dense_matrix(df, feats, train_mask):
    """NaN -> 0 plus a missing-indicator column, then standardize with train statistics."""
    X = df[feats].astype("float32")
    nan_cols = [c for c in feats if X[c].isna().any()]
    miss = X[nan_cols].isna().astype("float32").add_suffix("_missing")
    X = pd.concat([X.fillna(0.0), miss], axis=1).to_numpy(np.float32)
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0) + 1e-6
    return (X - mu) / sd


def sequences(df, X):
    """[n, SEQ_LEN, d] history per row (oldest first), zero-padded where the lane has no earlier sample.
    A mask channel marks which positions are real."""
    n, d = X.shape
    out = np.zeros((n, SEQ_LEN, d + 1), np.float32)
    key = df.scenario_id.astype(str) + ":" + df.lane_id.astype(str)
    idx = np.arange(n)
    t = df.t.to_numpy()
    for k in range(SEQ_LEN):                         # k = how many samples back
        src = idx - k
        ok = src >= 0
        ok[ok] &= (key.to_numpy()[src[ok]] == key.to_numpy()[idx[ok]]) & \
                  (t[src[ok]] == t[idx[ok]] - k * STEP_T)
        pos = SEQ_LEN - 1 - k
        out[ok, pos, :d] = X[src[ok]]
        out[ok, pos, d] = 1.0
    return out


# ---------------------------------------------------------------- models

class MLP(nn.Module):
    def __init__(self, d, hidden=(128, 64)):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GRU(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.gru = nn.GRU(d, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


def fit_torch(model, Xtr, ytr, Xva, yva, seed, device, epochs=20, batch=4096, lr=1e-3, patience=3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva).to(device), torch.from_numpy(yva).to(device)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b].to(device)), ytr_t[b].to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(Xva_t[i:i + 65536]), yva_t[i:i + 65536]).item() * len(Xva_t[i:i + 65536])
                     for i in range(0, len(Xva_t), 65536)) / len(Xva_t)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_torch(model, X, device):
    with torch.no_grad():
        out = [torch.softmax(model(torch.from_numpy(X[i:i + 65536]).to(device)), 1).cpu().numpy()
               for i in range(0, len(X), 65536)]
    return np.concatenate(out)


def latency_torch(model, X, device, n=1000):
    """Mean ms per single-row prediction (batch size 1), like an online decision."""
    x = torch.from_numpy(X[:1]).to(device)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(n):
            model(torch.from_numpy(X[i:i + 1]).to(device))
        if device == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def latency_lgb(booster, X, n=1000):
    for i in range(20):
        booster.predict(X[i:i + 1])
    t0 = time.perf_counter()
    for i in range(n):
        booster.predict(X[i:i + 1])
    return (time.perf_counter() - t0) / n * 1e3


def fit_lgbm(Xtr, ytr, Xva, yva, seed):
    """The main model: same parameters as train.py, early stopping on the validation shards."""
    params = dict(objective="multiclass", num_class=2, learning_rate=0.05,
                  num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, seed=seed, verbose=-1)
    return lgb.train(params, lgb.Dataset(Xtr, ytr), 2000, valid_sets=[lgb.Dataset(Xva, yva)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


# ---------------------------------------------------------------- metrics

def metrics(y, pred):
    """y, pred: arrays of 'GO'/'STOP'; pred may contain None (abstain)."""
    commit = pred != None  # noqa: E711
    cov = commit.mean()
    acc = (pred[commit] == y[commit]).mean() if commit.any() else np.nan
    ts = commit & (y == "STOP")
    danger = (pred[ts] == "GO").mean() if ts.any() else np.nan
    return cov, acc, danger


def at_coverage(y, prob, classes, noev, target):
    """Commit on the `target` fraction of ALL test rows the model is most confident about
    (never on no-evidence rows). Puts every model at the same coverage for a fair comparison."""
    conf = np.where(noev, -1.0, prob.max(1))
    k = int(round(target * len(y)))
    keep = np.zeros(len(y), bool)
    keep[np.argsort(-conf, kind="stable")[:k]] = True
    keep &= ~noev
    pred = np.array(classes, dtype=object)[prob.argmax(1)]
    pred[~keep] = None
    return metrics(y, pred)


def abstain(prob, classes, noev, thr):
    pred = np.array(classes, dtype=object)[prob.argmax(1)]
    pred[noev | (prob.max(1) < thr)] = None
    return pred


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", default="../data")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--thr", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--match-cov", type=float, default=0.5,
                    help="coverage at which all models are also compared head to head")
    ap.add_argument("--models", default="rule,majority,logreg,rf,mlp,gru,lgbm")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = a.models.split(",")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df, split = load(a.feats, a.test_frac)
    tr, va, te = split == "train", split == "val", split == "test"
    feats = [c for c in df.columns if c not in META]
    classes = sorted(df.label.unique())                      # ["GO", "STOP"]
    y = df.label.map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
    y_te = df.label.to_numpy(dtype=object)[te]
    noev = no_evidence(df[te]).to_numpy()
    print(f"{len(df):,} rows | train {tr.sum():,} | val {va.sum():,} | test {te.sum():,} | device {device}")

    X = dense_matrix(df, feats, tr)
    Xseq = sequences(df, X) if "gru" in want else None

    results, sweep = [], []

    def record(name, seed, prob, latency_ms=np.nan, train_s=np.nan, pred=None):
        acc_m = dg_m = np.nan
        if pred is None:
            pred = abstain(prob, classes, noev, a.thr)
            for thr in THRESHOLDS:
                c, ac, dg = metrics(y_te, abstain(prob, classes, noev, thr))
                sweep.append(dict(model=name, seed=seed, thr=thr, coverage=c, accuracy=ac, go_when_stop=dg))
            _, acc_m, dg_m = at_coverage(y_te, prob, classes, noev, a.match_cov)
        c, ac, dg = metrics(y_te, pred)
        results.append(dict(model=name, seed=seed, coverage=c, accuracy=ac, go_when_stop=dg,
                            acc_matched=acc_m, go_when_stop_matched=dg_m,
                            latency_ms=latency_ms, train_s=train_s))
        print(f"{name:<9} seed {seed}  coverage {c:6.1%}  acc {ac:6.1%}  GO-when-STOP {dg:6.2%}  "
              f"| @{a.match_cov:.0%} cov: acc {acc_m:6.1%} GwS {dg_m:6.2%}  "
              f"latency {latency_ms:6.3f} ms  train {train_s:6.1f} s")

    if "rule" in want:
        record("rule", 0, None, pred=rule_baseline(df[te]))
    if "majority" in want:
        major = np.bincount(y[tr]).argmax()
        prob = np.zeros((te.sum(), 2), np.float32)
        prob[:, major] = 1.0
        record("majority", 0, prob)

    for seed in range(a.seeds):
        if "logreg" in want:
            t0 = time.perf_counter()
            m = fit_torch(nn.Linear(X.shape[1], 2), X[tr], y[tr], X[va], y[va], seed, device)
            record("logreg", seed, predict_torch(m, X[te], device),
                   latency_torch(m, X[te], device), time.perf_counter() - t0)
        if "mlp" in want:
            t0 = time.perf_counter()
            m = fit_torch(MLP(X.shape[1]), X[tr], y[tr], X[va], y[va], seed, device)
            record("mlp", seed, predict_torch(m, X[te], device),
                   latency_torch(m, X[te], device), time.perf_counter() - t0)
        if "gru" in want:
            t0 = time.perf_counter()
            m = fit_torch(GRU(Xseq.shape[2]), Xseq[tr], y[tr], Xseq[va], y[va], seed, device)
            record("gru", seed, predict_torch(m, Xseq[te], device),
                   latency_torch(m, Xseq[te], device), time.perf_counter() - t0)
        raw_tr, raw_va, raw_te = df.loc[tr, feats], df.loc[va, feats], df.loc[te, feats]
        if "rf" in want:
            t0 = time.perf_counter()
            params = dict(objective="binary", boosting="rf", num_leaves=255, min_data_in_leaf=100,
                          feature_fraction=0.6, bagging_fraction=0.632, bagging_freq=1,
                          seed=seed, verbose=-1)
            b = lgb.train(params, lgb.Dataset(raw_tr, y[tr]), 200)
            p1 = b.predict(raw_te)
            record("rf", seed, np.c_[1 - p1, p1], latency_lgb(b, raw_te.to_numpy()), time.perf_counter() - t0)
        if "lgbm" in want:
            t0 = time.perf_counter()
            b = fit_lgbm(raw_tr, y[tr], raw_va, y[va], seed)
            record("lgbm", seed, b.predict(raw_te, num_iteration=b.best_iteration),
                   latency_lgb(b, raw_te.to_numpy()), time.perf_counter() - t0)

    res = pd.DataFrame(results)
    res.to_csv(f"{a.out}/baseline_results.csv", index=False)
    pd.DataFrame(sweep).to_csv(f"{a.out}/threshold_sweep.csv", index=False)
    print(f"\nsummary @ thr={a.thr} (mean ± std over seeds):")
    g = res.groupby("model", sort=False)
    print(pd.concat([g.mean(numeric_only=True).drop(columns="seed").round(4),
                     g.std(numeric_only=True)[["accuracy", "go_when_stop", "acc_matched",
                                               "go_when_stop_matched"]].add_suffix("_std").round(4)],
                    axis=1).to_string())
    print(f"\nsaved {a.out}/baseline_results.csv, {a.out}/threshold_sweep.csv")


if __name__ == "__main__":
    main()
