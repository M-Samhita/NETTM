"""
nettm_model.py - Hybrid intrusion detection model (follows Hussein & Repas, AI 2026, 7, 39):

    flows -> clean -> log1p + Min-Max -> correlation/low-variance filtering
          -> Autoencoder (encoder 256-128-64-32, symmetric decoder) trained on NORMAL traffic
          -> GMM (3 components, full covariance) on the 32-d latent space  => "energy" score
          -> [reconstruction error + 32 latent dims + GMM energy] -> XGBoost / Logistic Regression

Three detectors come out of one fitted object:
    AE-GMM                  (unsupervised: energy > 95th-percentile threshold)
    AE-GMM-XGBoost          (supervised on the AE-GMM representation)
    AE-GMM-Logistic-Reg.    (supervised, interpretable baseline)

Deviations from the paper (stated honestly in README/REPORT):
  * scikit-learn MLP autoencoder: ReLU, no BatchNorm/Dropout (sklearn has neither).
  * log1p before Min-Max (flow bytes/loads span 9 orders of magnitude).
  * Feature set limited to what can really be measured from a packet capture.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from nettm_flow import (NUMERIC_FEATURES, PROTO_CATS, STATE_CATS, SERVICE_CATS)

HIDDEN = (256, 128, 64, 32, 64, 128, 256)   # encoder -> 32-d latent -> decoder
N_ENCODER_LAYERS = 4
CAT_SPEC = {"proto": PROTO_CATS, "state": STATE_CATS, "service": SERVICE_CATS}


def collapse_categories(df):
    df = df.copy()
    for col, cats in CAT_SPEC.items():
        s = df[col].fillna("other").astype(str).str.strip()
        df[col] = s.where(s.isin(cats), "other")
    return df


def clean_numeric(df):
    df = df.copy()
    for col in NUMERIC_FEATURES:
        s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df[col] = s.clip(lower=0.0)
    return df


class FeaturePipeline:
    """Cleaning, log1p, Min-Max scaling, feature selection, one-hot encoding."""

    def fit(self, df, corr_threshold=0.95, var_threshold=1e-4):
        df = clean_numeric(collapse_categories(df))
        logged = np.log1p(df[NUMERIC_FEATURES])
        corr = logged.corr().abs().fillna(0.0)
        keep, dropped_corr = [], []
        for col in NUMERIC_FEATURES:                      # greedy, keeps earlier columns
            if any(corr.loc[col, k] > corr_threshold for k in keep):
                dropped_corr.append(col)
            else:
                keep.append(col)
        scaler = MinMaxScaler().fit(logged[keep])
        scaled = scaler.transform(logged[keep])
        low_var = [c for c, v in zip(keep, scaled.var(axis=0)) if v < var_threshold]
        keep = [c for c in keep if c not in low_var]
        self.numeric_selected = keep
        self.dropped_correlated, self.dropped_low_variance = dropped_corr, low_var
        self.scaler = MinMaxScaler().fit(logged[keep])
        self.feature_names = keep + [f"{c}={v}" for c, cats in CAT_SPEC.items() for v in cats]
        return self

    def transform(self, df):
        df = clean_numeric(collapse_categories(df))
        num = self.scaler.transform(np.log1p(df[self.numeric_selected]))
        num = np.clip(num, 0.0, 1.0)                       # live traffic can exceed training range
        cats = [(df[c].astype(str).to_numpy(dtype=object)[:, None] == np.array(v, dtype=object)[None, :]).astype(np.float32)
                for c, v in CAT_SPEC.items()]
        return np.hstack([num.astype(np.float32)] + cats).astype(np.float32)


class HybridIDS:
    def __init__(self, random_state=42):
        self.rs = random_state
        self.pipe = FeaturePipeline()
        self.thresholds = {"energy": None, "xgb": 0.5, "lr": 0.5}

    # ---------------- autoencoder helpers ----------------
    def latent(self, X):
        h = X
        for i in range(N_ENCODER_LAYERS):
            h = np.maximum(h @ self.ae.coefs_[i] + self.ae.intercepts_[i], 0.0)   # ReLU
        return h

    def recon_error(self, X):
        return np.mean((X - self.ae.predict(X)) ** 2, axis=1)

    def representation(self, X):
        z = self.latent(X)
        energy = -self.gmm.score_samples(z)
        err = self.recon_error(X)
        return np.column_stack([err, energy, z]).astype(np.float32), err, energy

    # ---------------- training ----------------
    def fit_unsupervised(self, X_normal, max_iter=40, verbose=True):
        self.ae = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam",
                               learning_rate_init=1e-3, batch_size=256, max_iter=max_iter,
                               early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                               alpha=1e-6, random_state=self.rs, verbose=verbose)
        self.ae.fit(X_normal, X_normal)
        z = self.latent(X_normal)
        self.gmm = GaussianMixture(n_components=3, covariance_type="full", reg_covar=1e-4,
                                   random_state=self.rs, max_iter=200).fit(z)
        return self

    def set_energy_threshold(self, X_normal_val, percentile=95.0):
        _, _, energy = self.representation(X_normal_val)
        self.thresholds["energy"] = float(np.percentile(energy, percentile))
        return self.thresholds["energy"]

    def fit_supervised(self, X, y, sample_weight=None):
        R, _, _ = self.representation(X)
        pos, neg = max(int((y == 1).sum()), 1), max(int((y == 0).sum()), 1)
        self.xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=1,
                                 eval_metric="auc", scale_pos_weight=min(neg / pos, 5.0),
                                 random_state=self.rs)
        self.xgb.fit(R, y, sample_weight=sample_weight)
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500,
                                                                     class_weight="balanced"))
        self.lr.fit(R, y, logisticregression__sample_weight=sample_weight)
        return self

    # ---------------- inference ----------------
    def scores_from_X(self, X):
        R, err, energy = self.representation(X)
        return pd.DataFrame({
            "recon_err": err, "energy": energy,
            "p_xgb": self.xgb.predict_proba(R)[:, 1],
            "p_lr": self.lr.predict_proba(R)[:, 1],
        })

    def scores(self, flows_df):
        return self.scores_from_X(self.pipe.transform(flows_df))

    def decide(self, s):
        """Boolean flags per detector from a scores() frame.
        aegmm : paper's AE-GMM rule (energy > 95th percentile of UNSW normals)
        xgb/lr: supervised detectors on the AE-GMM representation
        recon : reconstruction error above the SITE threshold (calibrated on your own benign traffic)
        alert : final NETTM alert = xgb OR recon"""
        t = self.thresholds
        f = pd.DataFrame({
            "aegmm": s["energy"] > t["energy"],
            "xgb": s["p_xgb"] >= t["xgb"],
            "lr": s["p_lr"] >= t["lr"],
        })
        f["recon"] = (s["recon_err"] >= t["recon"]) if t.get("recon") is not None else False
        f["alert"] = f["xgb"] | f["recon"]
        return f
