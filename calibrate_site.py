"""
calibrate_site.py - calibrate alert thresholds on benign traffic from YOUR network.

  python calibrate_site.py --benign data/my_baseline_flows.csv --recon-pct 99.5 --xgb 0.99

Threshold rule (same idea as the paper's percentile rule, applied to local normal traffic):
  recon threshold = chosen percentile of reconstruction error over the benign flows you supply.
NO attack data is used here.  Syntax --benign file.csv:0.7 skips the first 70% of that file
(flows the model already trained on, whose error would be unrealistically low).
"""
import argparse, joblib, numpy as np, pandas as pd
from nettm_flow import NUMERIC_FEATURES, CATEGORICAL_FEATURES

cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/hybrid_ids.pkl")
ap.add_argument("--benign", action="append", required=True)
ap.add_argument("--recon-pct", type=float, default=99.5)
ap.add_argument("--xgb", type=float, default=0.99)
ap.add_argument("--out", default=None, help="defaults to overwriting --model")
a = ap.parse_args()

model = joblib.load(a.model)
parts = []
for spec in a.benign:
    path, _, skip = spec.partition(":")
    d = pd.read_csv(path).sort_values("start_time").reset_index(drop=True)
    d = d.iloc[int(len(d) * float(skip or 0)):]
    parts.append(d)
    print(f"benign set {path}: using {len(d):,} flows")
benign = pd.concat(parts, ignore_index=True)
s = model.scores(benign[cols])
model.thresholds["recon"] = float(np.percentile(s["recon_err"], a.recon_pct))
model.thresholds["xgb"] = a.xgb
f = model.decide(s)
print(f"recon threshold ({a.recon_pct}th pct of benign) = {model.thresholds['recon']:.5f}   xgb threshold = {a.xgb}")
print(f"benign flows flagged -> recon {100*f.recon.mean():.2f}% | xgb {100*f.xgb.mean():.2f}% | final alert {100*f.alert.mean():.2f}%  (n={len(benign):,})")
model.meta["site_calibration"] = {"benign_flows": int(len(benign)), "recon_percentile": a.recon_pct, "xgb": a.xgb}
joblib.dump(model, a.out or a.model, compress=3)
print("saved", a.out or a.model)
