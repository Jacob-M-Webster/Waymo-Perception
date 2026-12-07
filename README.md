# Waymo Perception
## Inferring Traffic Signal State from Vehicle Behavior

Machine Learning Systems (CSCE 585)

## Group Info
- Jacob Webster
  - Email: jmw86@email.sc.edu

## Project Summary/Abstract
When the power goes out, traffic lights go dark and autonomous vehicles (AVs) can no longer read the signal. They often stall at the intersection and wait for remote help. This project trains a model that infers each lane's signal phase (GO / STOP) purely from how the surrounding vehicles behave: whether they are queued, accelerating or crossing. Using per-lane behavioral features from the Waymo Open Motion Dataset, a LightGBM classifier with abstention is **95.0% accurate when it commits** at a 0.8 confidence threshold, and it calls GO on a true STOP only **2.5%** of the time. When the model isn't confident, it abstains so the vehicle can fall back to a safe all-way stop.

## Problem Description
- Problem description: For every signal-controlled lane *l* at time *t*, predict the signal phase *y* ∈ {GO, STOP} using only the observed motion of other vehicles at or before *t*. The model may abstain when it isn't confident, and the key safety metric is the rate of predicting GO when the true light is STOP.
- Motivation
  - Dark signals during power outages (e.g. the [December 2025 San Francisco blackout](https://www.sfcta.org/blogs/san-francisco-board-supervisors-hold-hearing-waymo-operations-during-december-2025-blackout)) left AVs stalled at intersections, blocking traffic and pulling in human operators.
  - Human drivers handle dark signals by reading other drivers. An AV can do the same from the trajectories it already perceives.
  - A confidence-aware model gives the vehicle a principled middle layer between "signal known" and "treat as all-way stop".
- Challenges
  - Label leakage: the Waymo car's own track and every signal-state field must be kept out of the features, or the model learns the answer rather than the behavior.
  - Ambiguous evidence: a queue that hasn't started moving on a fresh green looks identical to a red, and a car first in line has no traffic ahead to read.
  - Safety asymmetry: a false GO is far more dangerous than a false STOP, so the model has to abstain rather than guess.

## Contribution

I built a machine-learning system that infers traffic signal state from surrounding vehicle behavior, so an autonomous vehicle has a fallback when it can't see the light:
- A behavioral feature pipeline that turns raw Waymo Open Motion scenarios into per-(lane, timestep) features describing approach queues, crossing traffic and conflicting/opposing/parallel lanes. It uses no signal labels from other lanes and leaves out the Waymo car's own track.
- A LightGBM classifier with abstention (a no-evidence rule plus a confidence threshold), evaluated on scenario-disjoint test shards for coverage, accuracy when committed, and the dangerous GO-when-STOP rate. It is compared against a hand-written rule baseline.
- Tools that map lane-level predictions to intersection approaches (N/E/S/W), run the model over full scenarios, and export scenes for visual replay.

## Method

### Data
[Waymo Open Motion Dataset](https://waymo.com/open/data/motion/) `scenario/training` split: 1000 shards of about 490 scenarios each, every scenario 9.1 s long at 10 Hz. We compiled the Waymo protos locally (`model/waymo_open_dataset/`) and read the uncompressed TFRecords with a lightweight pure-Python reader, so TensorFlow isn't needed. Shards 0–49 give about 2M rows from about 16k scenarios.

### Labels
Waymo lane states are collapsed to `STOP` (stop / arrow stop / flashing stop), `CAUTION` (yellow variants) and `GO` (go / arrow go), and `UNKNOWN` states are dropped. Training uses `--merge-caution`, which folds CAUTION into STOP and leaves two classes: `GO`, `STOP`.

### Features
There is one row per (scenario, signal-controlled lane, timestep), sampled every 0.5 s with 1 s of history. Positions are measured in each lane's stop-line frame:
- **Own-lane approach zone** (40 m before the line to 2 m past it): vehicle count, stopped count, fraction stopped, mean speed, and the lead vehicle's distance, speed and 1 s speed change.
- **Own-lane crossing zone** (2–30 m past the line): crossing count, mean speed, and counts from 1 s earlier.
- **Context from other lanes within 60 m**, based on behavior only: conflicting (60–120°), opposing (>150°) and parallel (<20°) traffic.

### Model and Abstention
- **Rule baseline:** STOP if the lead car is stopped near the line or conflicting traffic is crossing. GO if own-lane or parallel traffic is crossing.
- **LightGBM** multiclass classifier (learning rate 0.05, 63 leaves), early-stopped on a validation split.
- **Learned baselines** (added after midpoint feedback that the rule baseline was too weak): majority class, logistic regression, random forest, a 2-layer MLP, and a GRU that sees the lane's last 4 samples (2 s of history). All of them use the same features, the same split and the same abstention rule.
- **Abstention:** the model abstains if there is no behavioral evidence at all (about 30% of rows), or if its top class probability is below the threshold (default 0.8).
- **Split:** by shard, so the splits are scenario-disjoint: train on shards 0–35, validate on 36–39, test on 40–49.

## Results
All results are on test shards 40–49, measured per timestep. *Coverage* is the fraction of rows where a method commits to a prediction. *GO-when-STOP* is the fraction of committed predictions on true-STOP rows that say GO, which is the dangerous error.

### LightGBM at a fixed confidence threshold

| Method | Coverage | Accuracy when committed | GO-when-STOP |
|---|---|---|---|
| Rule baseline | 53.8% | 83.9% | 19.0% |
| LightGBM, thr 0.8 | 52.2% | 95.0% | 2.5% |
| LightGBM, thr 0.9 | 42.8% | 97.1% | 1.3% |

### Comparison with learned baselines
At a fixed threshold, each model commits on a different share of rows, so here every model is forced to commit on exactly **50% of test rows** (its most confident ones). Values are the mean ± std over 5 seeds, and p-values come from Welch's t-test against LightGBM.

| Model | Error at 50% coverage | p vs. LightGBM | GO-when-STOP at 50% coverage | p vs. LightGBM | Latency per decision |
|---|---|---|---|---|---|
| Logistic regression | 6.66 ± 0.01% | < 0.001 | 2.28 ± 0.04% | < 0.001 | 0.035 ms (GPU) |
| Random forest | 5.16 ± 0.02% | < 0.001 | 2.33 ± 0.02% | < 0.001 | 0.040 ms (CPU) |
| MLP | 4.64 ± 0.05% | < 0.001 | 2.22 ± 0.15% | 0.35 | 0.103 ms (GPU) |
| **LightGBM** | **4.39 ± 0.03%** | – | 2.15 ± 0.03% | – | 0.136 ms (CPU) |
| GRU (2 s history) | 4.31 ± 0.08% | 0.10 | **1.92 ± 0.10%** | 0.006 | 0.168 ms (GPU) |

The seed statistics hold the test set fixed, and rows from one scenario are correlated, so `bootstrap.py` also resamples the 3,236 test scenarios (2,000 times, seed-0 models, paired differences in `data/bootstrap_ci.csv`). It agrees with the table above with one exception: logistic regression's higher GO-when-STOP rate is not significant across test scenarios (+0.06 points, 95% CI −0.08 to +0.21). The GRU's error is within −0.13 to +0.16 points of LightGBM's, so the gap is small, and its lower GO-when-STOP rate holds (−0.20 points, 95% CI −0.33 to −0.08).

![Error and GO-when-STOP rate at 50% coverage for each learned model](data/fig_matched_coverage.png)

*Figure 1. Error rate (left) and GO-when-STOP rate (right) when every model commits on the same 50% of test rows. Error bars show ± 1 std over 5 seeds. LightGBM (amber) and the GRU (blue) are the most accurate. The GRU makes the fewest dangerous GO calls.*

![Error and GO-when-STOP rate vs. coverage for each model](data/fig_coverage_tradeoff.png)

*Figure 2. Error rate (left) and GO-when-STOP rate (right) as the confidence threshold is swept, plotted against coverage. The rule baseline (◆) is a single point because it has no confidence score. All learned models follow nearly the same trade-off curve, with logistic regression clearly worse on accuracy.*

**Findings:**
- **Against learned baselines, the model choice matters much less than the rule baseline suggested.** LightGBM's lead over the rules was 11 points of accuracy. Over the weakest learned baseline (logistic regression), it is 2.3 points of error, and it ties the GRU on accuracy (p = 0.10). Most of the performance comes from the features and the abstention rule.
- **History helps safety.** The GRU, which sees 2 s of lane history, is the only model with significantly fewer dangerous GO calls than LightGBM (1.92% vs. 2.15%, p = 0.006).
- **Latency is not a constraint.** Every model decides in under 0.2 ms at batch size 1, more than 500× inside a ~100 ms control cycle. LightGBM needs no GPU.

The most important features (by gain) are `par_n_crs`, `lead_dspd`, `par_n_app_stopped`, `lead_spd` and `conf_max_spd`.

### Which evidence matters: feature-group ablation
LightGBM is retrained without each feature group, using the same abstention rule and the same 50% matched coverage (5 seeds, Welch's t-test against the full model).

| Features | Error at 50% coverage | GO-when-STOP at 50% coverage |
|---|---|---|
| **All 17 features** | **4.39%** | **2.15%** |
| Without own-lane approach | 10.26% (+5.87) | 2.96% (+0.81) |
| Without conflicting traffic | 5.53% (+1.14) | 2.77% (+0.63) |
| Without parallel traffic | 5.29% (+0.90) | 2.51% (+0.37) |
| Without own-lane crossing | 4.71% (+0.32) | 2.14% (n.s.) |
| Without opposing traffic | 4.40% (n.s.) | 2.15% (n.s.) |
| Own lane only | 8.85% (+4.47) | 4.11% (+1.97) |
| Other lanes only | 12.13% (+7.74) | 4.66% (+2.51) |

All changes are significant at p < 0.001 except those marked n.s. (p > 0.3).

![Added error and GO-when-STOP when each feature group is removed](data/fig_ablation.png)

*Figure 3. Added error (left) and added GO-when-STOP (right), in percentage points, when a feature group is removed. Error bars show ± 1 std over 5 seeds.*

- **The queue in the car's own lane is the core signal.** Removing it more than doubles the error.
- **Other lanes are what make the model safe.** Using only the own lane nearly doubles the dangerous GO calls (2.15% → 4.11%). Cross traffic (conflicting) and the neighbouring lanes (parallel) each add independent evidence. Neither source is enough alone: together they halve the error of the better single source.
- **Opposing traffic adds nothing** once the other groups are present, and own-lane crossing adds very little.

### Where the dangerous calls come from: yellow lights
Training merges yellow (CAUTION) into STOP. Splitting LightGBM's committed true-STOP rows (threshold 0.8) back into red and yellow using Waymo's raw lane state:

| True light | Committed rows | GO calls | GO-when-STOP | Share of all GO-when-STOP errors |
|---|---|---|---|---|
| Red | 148,660 | 1,668 | **1.1%** | 43% |
| Yellow | 3,376 | 2,174 | 64.4% | **57%** |

Yellow is only 2% of the committed STOP rows but causes 57% of the dangerous calls. This is expected: during a yellow, traffic legitimately keeps moving, so the scene looks like GO. **On a true red, the model says GO only 1.1% of the time.** Most of the remaining risk is a labeling question (should a yellow count as STOP?), not a perception failure.

### Error vs. time since the light changed
![Error and coverage in the seconds after a light changes](data/fig_time_since_change.png)

*Figure 4. LightGBM (threshold 0.8) error and coverage, by seconds since the lane's light last changed. Rows with no change seen in the 9 s scenario are the dotted line (2.9% error).*

- **After green:** error is 96% at the moment of the change, 18% after 2 s, and under 10% after 3 s, while the queue starts moving. This error is always in the safe direction (STOP when it is GO).
- **After green ends:** error stays above 50% for 2.5 s and falls below 10% after about 5 s, the length of a typical yellow plus the time for cross traffic to start. These are the dangerous calls from the table above.
- Coverage dips only modestly after a change (44% at the moment the light turns green and 32% one second later, against 53% with no change), so the model does not reliably abstain on these ambiguous rows.

### Known Limitations
- **Transitions are the weak point.** After a light turns green, the model takes about 3 s to fall below 10% error (safe direction). After green ends, it takes about 5 s (dangerous direction, mostly during the yellow). See Figure 4.
- **First car in line has no evidence ahead**, so the model abstains and the vehicle falls back to an all-way stop.
- **Turning traffic is undercounted**, because the crossing zone is a straight corridor.
- **Visibility-limited labels:** Waymo only labels lights its own car can see, so `UNKNOWN` means "not visible", not "dark".

## References
1. S. Ettinger et al., "Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021.
2. G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
3. Waymo, "Waymo Open Dataset." [https://waymo.com/open/](https://waymo.com/open/)
4. San Francisco County Transportation Authority, "San Francisco Board of Supervisors Hold Hearing on Waymo Operations During December 2025 Blackout." [sfcta.org](https://www.sfcta.org/blogs/san-francisco-board-supervisors-hold-hearing-waymo-operations-during-december-2025-blackout)

BibTeX for all references is in [`references.bib`](references.bib).

---

## Dependencies
- Python 3 (tested with 3.14)
- numpy, pandas, pyarrow, lightgbm, protobuf
- For the baseline comparison and plots: torch, scipy, matplotlib
- LightGBM runs on CPU. The PyTorch baselines use a CUDA GPU if one is available (results above were run on an RTX 5080, with the CPU timings on an Intel Core Ultra 9 285K) and fall back to CPU otherwise.
- Do **not** install `waymo-open-dataset-*`. The needed protos are already compiled into `model/waymo_open_dataset/`.

*TODO: add `pyproject.toml` and `uv.lock` (uv package manager) as required by the course.*

## Directory Structure
```
|- data
|   |- baseline_results.csv  # per (model, seed): coverage, accuracy, GO-when-STOP, latency
|   |- threshold_sweep.csv   # per (model, seed, threshold): coverage, accuracy, GO-when-STOP
|   |- summary.csv           # mean ± std per model and t-tests vs. LightGBM
|   |- ablation_*.csv        # feature-group ablation results and summary
|   |- danger_by_state.csv   # GO-when-STOP split into red vs. yellow
|   |- time_since_change.csv # error and coverage by seconds since the light changed
|   |- bootstrap_ci.csv      # scenario-level bootstrap 95% CIs for the main results
|   |- fig_*.png             # figures produced by result.py
|- model
|   |- extract_features.py   # scenario shards -> per-(lane, timestep) feature parquet files
|   |- train.py              # rule baseline + LightGBM, abstention sweep, saves model.txt
|   |- baselines.py          # LightGBM vs. learned baselines, 5 seeds, writes data/*.csv
|   |- analysis.py           # feature-group ablation, red vs. yellow, error vs. time since change
|   |- bootstrap.py          # scenario-level bootstrap confidence intervals
|   |- model.txt             # trained LightGBM model
|   |- approaches.py         # groups lanes into N/E/S/W approaches, exports scenes/timelines
|   |- predict_scene.py      # runs the model on every step of one scenario
|   |- find_demo.py          # ranks scenarios in a shard as demo candidates
|   |- waymo_open_dataset/   # compiled Waymo protos
|- presentation
|   |- Waymo_Perception_Final.pptx / .pdf   # final presentation slides
|- result.py                 # summary table, t-tests and figures from data/*.csv
|- Project_Proposal.md
|- README.md
|- references.bib
```

## How to Run
1. Download the [Waymo Open Motion Dataset](https://waymo.com/open/data/motion/) `scenario/training` shards. You must accept Waymo's license terms, and the dataset is **not** included in this repo.
2. Install dependencies:
   ```bash
   pip install numpy pandas pyarrow lightgbm protobuf
   ```
3. Run all commands from the `model/` directory so the `waymo_open_dataset` protos resolve:
   ```bash
   cd model
   python -c "from waymo_open_dataset.protos import scenario_pb2; print('ok')"
   ```
4. Extract features. Test on a small subset first, then scale up. Extraction is resumable and skips shards that are already done:
   ```bash
   python extract_features.py --data <path>/scenario/training --out feats --shards 0 --max-scenarios 50 --workers 1
   python extract_features.py --data <path>/scenario/training --out feats --shards 0-49 --workers 12
   ```
5. Train and evaluate. This prints the baseline, threshold sweep, confusion matrix and feature importances, then writes `model.txt` and `test_preds.parquet`:
   ```bash
   python train.py --feats feats --merge-caution --thr 0.8
   ```
6. Compare LightGBM against the learned baselines (5 seeds, about 5 minutes with a GPU). This writes `data/baseline_results.csv` and `data/threshold_sweep.csv`:
   ```bash
   python baselines.py --feats feats --out ../data --seeds 5
   ```
   Then run the feature-group ablation and the red/yellow and time-since-change breakdowns (about 15 minutes). This writes `data/ablation_results.csv`, `data/danger_by_state.csv` and `data/time_since_change.csv`:
   ```bash
   python analysis.py --feats feats --out ../data --seeds 5
   ```
   Then compute scenario-level bootstrap confidence intervals (a few minutes with a GPU). This writes `data/bootstrap_ci.csv`:
   ```bash
   python bootstrap.py --feats feats --out ../data --reps 2000
   ```
7. Build the summary table, significance tests and figures from those results (run from the repo root):
   ```bash
   cd ..
   python result.py
   ```
8. Run the model on a single held-out scenario (shards ≥ 40) and compare it with ground truth (from `model/`):
   ```bash
   python find_demo.py --shard <path>/scenario/training/training.tfrecord-00040-of-01000 --model model.txt
   python approaches.py --shard <shard> --index <i> --scene scene.json --export timeline.json
   python predict_scene.py --shard <shard> --index <i> --model model.txt --scene scene.json
   ```


## Demo
- Course video presentation (5 min): *TODO: add YouTube link*
- Presentation slides: [PDF](presentation/Waymo_Perception_Final.pdf) · [PowerPoint](presentation/Waymo_Perception_Final.pptx)

## Acknowledgments
- This project grew out of WayFinder, a hackathon project started with Megan Mendez, Zhiting Li and Anthony Le at ShellHacks 2026, which explored using surrounding traffic behavior as a fallback when an autonomous vehicle cannot see the traffic light. The features, models, experiments and analysis in this repository are my own.
- Waymo, for the Open Motion Dataset.
