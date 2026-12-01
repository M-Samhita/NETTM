"""evaluate_policies.py <unsw_dir> - compare alert rules on (1) UNSW-NB15 held-out test, (2) your real traffic,
(3) synthetic attack traffic.  Writes results/alert_policy_comparison.csv"""
import gc, sys, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from train_hybrid import load_unsw, chunked_scores
from nettm_flow import NUMERIC_FEATURES, CATEGORICAL_FEATURES

cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
model = joblib.load("models/hybrid_ids.pkl")
T_SITE = model.thresholds["recon"]
POLICIES = {
    "FINAL: XGB>=0.99 OR recon>=site": lambda s: (s.p_xgb >= 0.99) | (s.recon_err >= T_SITE),
    "recon>=site only":     lambda s: s.recon_err >= T_SITE,
    "XGB>=0.50":            lambda s: s.p_xgb >= 0.50,
    "XGB>=0.90":            lambda s: s.p_xgb >= 0.90,
    "XGB>=0.99":            lambda s: s.p_xgb >= 0.99,
    "XGB>=0.50 AND LR>=0.50": lambda s: (s.p_xgb >= 0.50) & (s.p_lr >= 0.50),
    "XGB>=0.90 AND LR>=0.50": lambda s: (s.p_xgb >= 0.90) & (s.p_lr >= 0.50),
    "XGB>=0.99 AND LR>=0.50": lambda s: (s.p_xgb >= 0.99) & (s.p_lr >= 0.50),
}
df = load_unsw(sys.argv[1] if len(sys.argv) > 1 else "dataset/OneDrive_2_9-12-2026")
_, test = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
del df; gc.collect()
su = chunked_scores(model, test[cols]); y = test["label"].values

bl = pd.read_csv("data/baseline_flows.csv").sort_values("start_time").reset_index(drop=True)
hold = bl.iloc[int(len(bl) * 0.7):]
tst = pd.read_csv("data/test_flows.csv")
syn = pd.read_csv("data/synthetic_flows.csv")
s_hold, s_tst, s_syn = model.scores(hold[cols]), model.scores(tst[cols]), model.scores(syn[cols])

rows = []
for name, f in POLICIES.items():
    fl = f(su).values
    r = {"Policy": name, "UNSW precision": precision_score(y, fl), "UNSW recall": recall_score(y, fl), "UNSW F1": f1_score(y, fl),
         "FP% your held-out baseline": 100 * f(s_hold).mean(), "FP% your test capture": 100 * f(s_tst).mean()}
    fs = f(s_syn).values
    for t in ["port_scan", "syn_flood", "udp_flood", "ssh_bruteforce"]:
        r[f"detect% {t}"] = 100 * fs[(syn.attack_type == t).values].mean()
    rows.append(r)
out = pd.DataFrame(rows).set_index("Policy").round(3)
out.to_csv("results/alert_policy_comparison.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.T.to_string())
