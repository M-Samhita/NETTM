# NETTM v2 - hybrid AE-GMM / XGBoost / Logistic-Regression network anomaly detector

Rebuilt to follow *Hussein & Répás, "A Hybrid Intrusion Detection Framework Using Deep Autoencoder and
Machine Learning Models", AI 2026, 7, 39*. TensorFlow is no longer needed.

## Quick start (Windows + VS Code)
1. `pip install -r requirements.txt`  (Npcap must be installed for live capture - you already use scapy sniffing)
2. **Test without admin rights** - replay the bundled synthetic attack capture:
   `python live_monitor_hybrid.py --pcap data/synthetic_attacks.pcap --no-notify`
3. **Live monitoring** - open VS Code / terminal *as Administrator*:
   `python live_monitor_hybrid.py`   (optional: `--iface "Wi-Fi"`, `--xgb-threshold 0.9`)
   Alerts print on screen, pop up as notifications, and every alerted flow is appended to `live_alerts_v2.csv`.
4. **Calibrate to YOUR network (strongly recommended)** - use the PC normally while recording, then recalibrate:
   `python collect_baseline.py --minutes 120 --out data/my_baseline_flows.csv`
   `python calibrate_site.py --benign data/my_baseline_flows.csv`
5. **If the model file will not load** (scikit-learn/xgboost version differences) or you want to retrain:
   `python train_hybrid.py --unsw-dir "dataset\OneDrive_2_9-12-2026"`   (~5 min; needs UNSW-NB15_1..3.csv)
   `python calibrate_site.py --benign data/baseline_flows.csv:0.7 --benign data/test_flows.csv`

## How it works
packets -> bidirectional flows (`nettm_flow.py`, IPv4 **and IPv6**, 23 UNSW-style features incl. the `ct_*` counters)
-> log1p + Min-Max -> correlation/low-variance filtering -> autoencoder (256-128-64-32-64-128-256, trained on normal
traffic) -> GMM (3 comps) on the 32-d latent space -> [reconstruction error + latent + GMM energy] -> XGBoost / LogReg.

**Alert rule:** `p_xgb >= 0.99  OR  reconstruction_error >= site threshold` (threshold = 99.5th percentile of
reconstruction error on benign traffic from your network). Lower `--xgb-threshold` to 0.9 for more sensitivity
(UNSW recall 96% instead of 63%, but more false alarms).

| File | Purpose |
|---|---|
| `nettm_flow.py` | flow builder + features (shared by every script) |
| `nettm_model.py` | the hybrid model |
| `train_hybrid.py` | train + evaluate on UNSW-NB15 (+ your baseline) |
| `calibrate_site.py` | set thresholds from your benign traffic |
| `live_monitor_hybrid.py` | live monitor / pcap replay |
| `collect_baseline.py` | record your normal traffic |
| `pcap_to_flows.py`, `make_synthetic_test_traffic.py`, `evaluate_policies.py` | tools / tests |
| `results/` | metrics, ROC/PR curves, confusion matrices, policy comparison |
| `REPORT.md` | full results, deviations from the paper, limitations |

Read `REPORT.md` before relying on this: the calibration data is small and the attack tests are synthetic.
