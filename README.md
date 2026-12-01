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
- **Abstention:** the model abstains if there is no behavioral evidence at all (about 30% of rows), or if its top class probability is below the threshold (default 0.8).
- **Split:** by shard, so the splits are scenario-disjoint: train on shards 0–35, validate on 36–39, test on 40–49.

## Results
Test shards 40–49, measured per timestep:

| Method | Coverage | Accuracy when committed | GO-when-STOP (dangerous) |
|---|---|---|---|
| Rule baseline | 53.8% | 83.9% | 19.0% |
| LightGBM, thr 0.8 | 52.2% | 95.0% | 2.5% |
| LightGBM, thr 0.9 | 42.8% | 97.1% | 1.3% |

*Coverage* is the fraction of rows where the method commits to a prediction. *GO-when-STOP* is the fraction of committed predictions on true-STOP rows that say GO.

The most important features (by gain) are `par_n_crs`, `lead_dspd`, `par_n_app_stopped`, `lead_spd` and `conf_max_spd`.

### Known Limitations
- **~2 s lag after a light turns green.** A queue that hasn't started moving looks like a red, so the model briefly stays on STOP. This error is always in the safe direction.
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
- Python 3
- numpy, pandas, pyarrow, lightgbm, protobuf
- CPU only (LightGBM does not need a GPU)
- Do **not** install `waymo-open-dataset-*`. The needed protos are already compiled into `model/waymo_open_dataset/`.

*TODO: add `pyproject.toml` and `uv.lock` (uv package manager) as required by the course.*

## Directory Structure
```
|- model
|   |- extract_features.py   # scenario shards -> per-(lane, timestep) feature parquet files
|   |- train.py              # rule baseline + LightGBM, abstention sweep, saves model.txt
|   |- model.txt             # trained LightGBM model
|   |- approaches.py         # groups lanes into N/E/S/W approaches, exports scenes/timelines
|   |- predict_scene.py      # runs the model on every step of one scenario
|   |- find_demo.py          # ranks scenarios in a shard as demo candidates
|   |- waymo_open_dataset/   # compiled Waymo protos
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
6. Run the model on a single held-out scenario (shards ≥ 40) and compare it with ground truth:
   ```bash
   python find_demo.py --shard <path>/scenario/training/training.tfrecord-00040-of-01000 --model model.txt
   python approaches.py --shard <shard> --index <i> --scene scene.json --export timeline.json
   python predict_scene.py --shard <shard> --index <i> --model model.txt --scene scene.json
   ```

*TODO: add the course-required `run.py` and `result.py` entry points, and save results to `data/`.*

## Demo
- Course video presentation (5 min): *TODO: add YouTube link*
- Presentation slides (PDF): *TODO: add link*

## Acknowledgments
- Waymo, for the Open Motion Dataset.
