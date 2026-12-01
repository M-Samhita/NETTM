# NETTM v2 - status report

## What was wrong
* `extract_flows.py` / `live_monitor.py` built one-way flows with `dbytes=0`, `dpkts=0`, `state="CON"`, `service="unknown"`
  and all `ct_*`, `swin`, `stcpb`, jitter, RTT fields set to 0 - nothing like the UNSW-NB15 flows the model trained on.
  Result: 169/169 captured flows and 102/102 live alerts were "anomalies", almost all ordinary HTTPS/DNS.
* About **93% of your captured packets are IPv6** (QUIC/TCP); the old scripts skipped everything that was not IPv4.

## What changed (paper-style)
1. Real bidirectional flow builder, IPv4+IPv6, Argus-compatible formulas (checked against UNSW rows) + `ct_*` counters.
2. Preprocessing as in the paper: cleaning, duplicate removal, correlation filter (>0.95), low-variance filter, Min-Max scaling fit on training data.
3. AE-GMM (autoencoder on normal traffic, 32-d latent, 3-component full-covariance GMM, energy score, 95th-percentile threshold)
   plus XGBoost (200 trees) and Logistic Regression on [reconstruction error + latent + GMM energy].
4. Evaluation with accuracy/precision/recall/F1/AUC/AUPRC, bootstrap mean+/-std, ROC/PR curves, confusion matrices.
5. Local adaptation: the first 70% (by time) of your `normal_traffic.pcapng` flows were added as benign training data;
   the last 30% was held out.

## Results - UNSW-NB15 held-out test (random 30% split, n=516,121, 3.5% attacks)
| Model | Accuracy | Precision | Recall | F1 | AUC | AUPRC |
|---|---|---|---|---|---|---|
| AE-GMM | 0.937 | 0.294 | 0.581 | 0.390 | 0.916 | 0.246 |
| AE-GMM-XGBoost | 0.986 | 0.708 | 0.997 | 0.828 | 0.998 | 0.952 |
| AE-GMM-Logistic Regression | 0.974 | 0.571 | 0.984 | 0.723 | 0.991 | 0.705 |

Same ordering as the paper (standalone AE-GMM weakest, XGBoost best). **Numbers are not comparable to the paper's**: different
split (random split of raw files 1-3 vs. the official 175k/82k sets), duplicates removed, and realistic 3.5% attack rate
(the paper's sets are attack-heavy, which flatters precision). Very high AUC on a random split can also reflect near-duplicate leakage.

## Results - your network and synthetic attacks
Final rule (XGB >= 0.99 OR recon >= site threshold 0.00642):
| Test | Result |
|---|---|
| Benign flows flagged (934 held-out/extra flows) | 0.54% (calibration set - see caveats) |
| Synthetic port scan (400 flows) | 95.8% detected |
| Synthetic SYN flood (1,500 flows) | 100% |
| Synthetic UDP flood | 100% |
| Synthetic SSH brute force (150 flows) | 91.3% |
| UNSW-NB15 attacks (strict setting) | recall 62.6%, precision 97.0% |

The paper's own AE-GMM rule flagged 39-56% of your normal flows (domain shift), and plain XGBoost@0.5 flagged 2-7%, so I added
a **site-calibrated reconstruction-error detector** (not in the paper). `results/alert_policy_comparison.csv` lists every option tried.

## Honest limitations
* **Tiny calibration data**: 3.3 min (1,958 flows) baseline + 1.6 min test capture, assumed benign (I cannot verify). The 0.54% false-alarm
  figure is measured on the same flows that set the threshold. At ~10 flows/s even 0.5% is a few alerts per minute before rate limiting.
  Record hours of normal use with `collect_baseline.py` and recalibrate.
* **Synthetic attacks** were crafted by me (`make_synthetic_test_traffic.py`), not produced by real tools. I chose the 99.5/0.99 policy after
  comparing six options on them, so the detection rates are somewhat optimistic. Test on a lab network you own.
* **Not tested here**: live sniffing and Windows notifications (sandbox has no capture access). Replay mode runs the identical code path.
* Deviations from the paper: scikit-learn MLP autoencoder (ReLU, no BatchNorm/Dropout), log1p before Min-Max, only flow-measurable features
  (ports, TTLs, TCP windows/sequence numbers dropped because they are dataset artifacts), extra recon-error detector.
* Flows are scored after they end or go idle (15 s), so alerts lag by up to ~15 s. Pickled model depends on library versions (README step 5).
