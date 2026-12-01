"""
train_hybrid.py - train + evaluate the paper-style hybrid IDS (AE-GMM / AE-GMM-XGBoost / AE-GMM-LR).

  python train_hybrid.py --unsw-dir <folder with UNSW-NB15_1..3.csv> --baseline data/baseline_flows.csv

Outputs (results/ and models/): hybrid_ids.pkl, metrics_table.csv, metrics_report.txt,
roc_curves.png, pr_curves.png, confusion_matrices.png, feature_importance.csv
"""
import argparse, json, os, sys, time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve)

from nettm_flow import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from nettm_model import HybridIDS

UNSW_COLS = ["srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl",
             "dttl", "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin",
             "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "sjit", "djit",
             "stime", "ltime", "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports",
             "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
             "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
             "ct_dst_src_ltm", "attack_cat", "label"]
USE = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["attack_cat", "label"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_unsw(unsw_dir):
    idx = sorted(UNSW_COLS.index(c) for c in USE)
    names = [UNSW_COLS[i] for i in idx]
    parts = []
    for i in (1, 2, 3):
        p = os.path.join(unsw_dir, f"UNSW-NB15_{i}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p, header=None, usecols=idx, low_memory=False)
            d.columns = names
            parts.append(d)
            log(f"  loaded {os.path.basename(p)}: {len(d):,} rows")
    df = pd.concat(parts, ignore_index=True)
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    before = len(df)
    df = df.drop_duplicates(subset=USE[:-2] + ["label"]).reset_index(drop=True)
    log(f"  removed {before - len(df):,} duplicate rows -> {len(df):,} rows, attack share {df.label.mean():.3f}")
    return df


def chunked_scores(model, df, chunk=40_000):
    out = [model.scores(df.iloc[i:i + chunk]) for i in range(0, len(df), chunk)]
    return pd.concat(out, ignore_index=True)


def metrics_at(y, flag, score):
    return {
        "Accuracy": accuracy_score(y, flag), "Precision": precision_score(y, flag, zero_division=0),
        "Recall": recall_score(y, flag, zero_division=0), "F1": f1_score(y, flag, zero_division=0),
        "AUC": roc_auc_score(y, score), "AUPRC": average_precision_score(y, score),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unsw-dir", required=True)
    ap.add_argument("--baseline", default="data/baseline_flows.csv")
    ap.add_argument("--extra-benign", default="data/test_flows.csv")
    ap.add_argument("--ae-samples", type=int, default=250_000)
    ap.add_argument("--clf-normals", type=int, default=250_000)
    ap.add_argument("--baseline-weight", type=int, default=30, help="replication factor for local baseline flows")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)

    log("Loading UNSW-NB15 ...")
    df = load_unsw(args.unsw_dir)
    train, test = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=args.seed)
    del df
    tr_norm = train[train.label == 0].sample(frac=1.0, random_state=args.seed)
    tr_att = train[train.label == 1]
    half = len(tr_norm) // 2
    A = tr_norm.iloc[:half].head(args.ae_samples)              # fits AE + GMM
    B = tr_norm.iloc[half:].head(args.clf_normals)             # classifiers + threshold
    log(f"train normals A(AE-GMM)={len(A):,}  B(classifier/threshold)={len(B):,}  train attacks={len(tr_att):,}  test={len(test):,}")

    bl = pd.read_csv(args.baseline).sort_values("start_time").reset_index(drop=True)
    cut = int(len(bl) * 0.70)
    bl_train, bl_hold = bl.iloc[:cut], bl.iloc[cut:]
    extra = pd.read_csv(args.extra_benign) if os.path.exists(args.extra_benign) else None
    log(f"local baseline flows: adapt={len(bl_train):,} (first 70% by time), held-out={len(bl_hold):,} (last 30%)")
    rep = lambda d: pd.concat([d] * args.baseline_weight, ignore_index=True)
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    model = HybridIDS(args.seed)
    log("Fitting preprocessing (log1p, Min-Max, correlation + low-variance filtering) ...")
    fit_df = pd.concat([A[cols], B[cols].head(100_000), tr_att[cols].head(100_000), bl_train[cols]], ignore_index=True)
    model.pipe.fit(fit_df)
    log("  kept numeric:", model.pipe.numeric_selected)
    log("  dropped (correlated):", model.pipe.dropped_correlated, " dropped (low variance):", model.pipe.dropped_low_variance)
    log(f"  input dimension after one-hot encoding: {len(model.pipe.feature_names)}")

    log("Training autoencoder on NORMAL traffic + GMM on latent space ...")
    t0 = time.time()
    XA = model.pipe.transform(pd.concat([A[cols], rep(bl_train[cols])], ignore_index=True))
    model.fit_unsupervised(XA, max_iter=args.epochs, verbose=True)
    log(f"  AE-GMM trained in {time.time() - t0:.0f}s ({model.ae.n_iter_} epochs)")

    thr = model.set_energy_threshold(model.pipe.transform(B[cols].head(100_000)), 95.0)
    log(f"  AE-GMM energy threshold (95th percentile of held-out normals) = {thr:.4f}")

    log("Training XGBoost and Logistic Regression on [recon error + latent + GMM energy] ...")
    Xc_df = pd.concat([B[cols], tr_att[cols], rep(bl_train[cols])], ignore_index=True)
    yc = np.concatenate([np.zeros(len(B)), np.ones(len(tr_att)), np.zeros(len(bl_train) * args.baseline_weight)]).astype(int)
    model.fit_supervised(model.pipe.transform(Xc_df), yc)
    model.meta = {"baseline_weight": args.baseline_weight, "numeric_selected": model.pipe.numeric_selected,
                  "ae_epochs": int(model.ae.n_iter_), "trained": time.strftime("%Y-%m-%d %H:%M:%S")}
    joblib.dump(model, "models/hybrid_ids.pkl", compress=3)
    log("  model saved to models/hybrid_ids.pkl")
    import gc
    del XA, Xc_df, yc, fit_df, A, B, tr_norm, tr_att, train
    gc.collect()
    import resource
    log(f"  peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")

    log("Scoring UNSW-NB15 held-out test set ...")
    s = chunked_scores(model, test[cols])
    log("  test scored")
    y = test["label"].values
    flags = model.decide(s)
    score_of = {"AE-GMM": s["energy"].values, "AE-GMM-XGBoost": s["p_xgb"].values, "AE-GMM-Logistic Regression": s["p_lr"].values}
    flag_of = {"AE-GMM": flags["aegmm"].values, "AE-GMM-XGBoost": flags["xgb"].values, "AE-GMM-Logistic Regression": flags["lr"].values}

    rows, boot_rows = [], []
    for name in score_of:
        m = metrics_at(y, flag_of[name], score_of[name]); m["Model"] = name; rows.append(m)
        bs = []
        for _ in range(100):
            ix = rng.randint(0, len(y), 100_000)
            bs.append(metrics_at(y[ix], flag_of[name][ix], score_of[name][ix]))
        b = pd.DataFrame(bs)
        boot_rows.append({"Model": name, **{k: f"{b[k].mean():.4f} +/- {b[k].std():.4f}" for k in b.columns}})
    tab = pd.DataFrame(rows).set_index("Model").round(4)
    tab.to_csv("results/metrics_table.csv")
    pd.DataFrame(boot_rows).set_index("Model").to_csv("results/metrics_bootstrap.csv")

    # ---- real-traffic false-alarm check (presumed-benign flows from YOUR network) ----
    real = {"baseline_holdout (last 30% of normal_traffic.pcapng)": bl_hold}
    if extra is not None:
        real["nettm_test.pcapng flows (presumed benign)"] = extra
    real_rows = []
    for nm, d in real.items():
        sr = model.scores(d[cols]); fr = model.decide(sr)
        real_rows.append({"Dataset": nm, "Flows": len(d), "AE-GMM false-alarm %": round(100 * fr.aegmm.mean(), 2),
                          "XGBoost false-alarm %": round(100 * fr.xgb.mean(), 2),
                          "LogReg false-alarm %": round(100 * fr.lr.mean(), 2)})
    real_tab = pd.DataFrame(real_rows)
    real_tab.to_csv("results/real_traffic_false_alarms.csv", index=False)

    # ---- plots ----
    fig, ax = plt.subplots(figsize=(6, 5))
    for n, sc in score_of.items():
        fpr, tpr, _ = roc_curve(y, sc); ax.plot(fpr, tpr, label=f"{n} (AUC={tab.loc[n, 'AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC - UNSW-NB15 held-out test"); ax.legend(loc="lower right", fontsize=8); fig.tight_layout(); fig.savefig("results/roc_curves.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for n, sc in score_of.items():
        p, r, _ = precision_recall_curve(y, sc); ax.plot(r, p, label=f"{n} (AP={tab.loc[n, 'AUPRC']:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall - UNSW-NB15 held-out test")
    ax.legend(loc="lower left", fontsize=8); fig.tight_layout(); fig.savefig("results/pr_curves.png", dpi=130); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, n in zip(axes, flag_of):
        cm = confusion_matrix(y, flag_of[n]); ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm): ax.text(j, i, f"{v:,}", ha="center", va="center", color="black", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(n, fontsize=9)
    fig.tight_layout(); fig.savefig("results/confusion_matrices.png", dpi=130); plt.close(fig)

    names = ["recon_err", "energy"] + [f"z{i}" for i in range(32)]
    pd.DataFrame({"feature": names, "gain": model.xgb.feature_importances_}).sort_values("gain", ascending=False).to_csv("results/feature_importance.csv", index=False)


    with open("results/metrics_report.txt", "w") as f:
        f.write("UNSW-NB15 held-out test set (natural class ratio, n=%d, attacks=%.1f%%)\n" % (len(y), 100 * y.mean()))
        f.write(tab.to_string() + "\n\nBootstrap (100 resamples, mean +/- std)\n")
        f.write(pd.DataFrame(boot_rows).set_index("Model").to_string() + "\n\n")
        for n in flag_of:
            tn, fp, fn, tp = confusion_matrix(y, flag_of[n]).ravel()
            f.write(f"{n}: TN={tn} FP={fp} FN={fn} TP={tp}\n")
        f.write("\nFalse alarms on YOUR real traffic (all flows presumed benign)\n" + real_tab.to_string(index=False) + "\n")
        f.write(f"\nAE-GMM energy threshold: {model.thresholds['energy']:.4f}\nFeatures kept: {model.pipe.numeric_selected}\n")
    log("DONE. Report:\n" + open("results/metrics_report.txt").read())


if __name__ == "__main__":
    main()
