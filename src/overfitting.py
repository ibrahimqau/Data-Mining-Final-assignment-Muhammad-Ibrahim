import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (train_test_split, validation_curve,
                                     learning_curve, StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

FS = 178.0
csv_path = r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\uci\uci_seizure.csv"
df = pd.read_csv(csv_path)
X = df[[c for c in df.columns if c.startswith("X")]].values.astype(float)
y = (df["y"] == 1).astype(int).values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

class EEGFeatures(BaseEstimator, TransformerMixin):
    BANDS = {"delta":(0.5,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = np.asarray(X, float); d1 = np.diff(X, axis=1)
        feats = [X.mean(1), X.std(1), X.min(1), X.max(1),
                 skew(X, axis=1), kurtosis(X, axis=1),
                 np.sqrt((X**2).mean(1)), np.abs(d1).sum(1)]
        psd = np.abs(np.fft.rfft(X, axis=1))**2
        freqs = np.fft.rfftfreq(X.shape[1], d=1/FS); total = psd.sum(1)+1e-12
        for lo,hi in self.BANDS.values():
            feats.append(psd[:, (freqs>=lo)&(freqs<hi)].sum(1)/total)
        return np.column_stack(feats)

# ---- 1) two deliberate failure modes ----
# UNDERFIT: only 2 features + very strong regularisation -> too simple (HIGH BIAS)
underfit = Pipeline([("extract", EEGFeatures()), ("scale", StandardScaler()),
                     ("select", SelectKBest(f_classif, k=2)),
                     ("clf", LogisticRegression(C=0.01, max_iter=2000))]).fit(Xtr, ytr)
# OVERFIT: all 178 raw samples (high-dimensional) + no regularisation,
#          trained on a tiny slice -> memorises noise (HIGH VARIANCE)
small = slice(0, 150)
overfit = Pipeline([("scale", StandardScaler()),
                    ("clf", LogisticRegression(C=1e6, max_iter=5000))]).fit(Xtr[small], ytr[small])

print("--- bias / variance check (train vs validation F1) ---")
print("Underfit  train F1=%.3f  val F1=%.3f   <- both low, no gap => high bias"
      % (f1_score(ytr, underfit.predict(Xtr)), f1_score(yte, underfit.predict(Xte))))
print("Overfit   train F1=%.3f  val F1=%.3f   <- big gap         => high variance"
      % (f1_score(ytr[small], overfit.predict(Xtr[small])), f1_score(yte, overfit.predict(Xte))))

# ---- 2) validation curve: sweep regularisation strength C ----
base = Pipeline([("extract", EEGFeatures()), ("scale", StandardScaler()),
                 ("clf", LogisticRegression(max_iter=2000))])
C_range = np.logspace(-4, 4, 9)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
tr, va = validation_curve(base, X, y, param_name="clf__C",
                          param_range=C_range, scoring="f1", cv=cv)
plt.figure(figsize=(6.5, 4))
plt.semilogx(C_range, tr.mean(1), "o-", label="Training")
plt.semilogx(C_range, va.mean(1), "s-", label="Validation")
plt.fill_between(C_range, va.mean(1)-va.std(1), va.mean(1)+va.std(1), alpha=0.15)
plt.xlabel("C  (left = strong reg / underfit,  right = weak reg / overfit)")
plt.ylabel("F1 score"); plt.title("Validation Curve — regularisation strength")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("validation_curve.png", dpi=130)

# ---- 3) learning curve: does more training data help? ----
sizes, tr2, va2 = learning_curve(
    Pipeline([("extract", EEGFeatures()), ("scale", StandardScaler()),
              ("clf", LogisticRegression(C=0.1, max_iter=2000))]),
    X, y, train_sizes=np.linspace(0.1, 1.0, 6), scoring="f1", cv=cv)
plt.figure(figsize=(6.5, 4))
plt.plot(sizes, tr2.mean(1), "o-", label="Training")
plt.plot(sizes, va2.mean(1), "s-", label="Validation")
plt.fill_between(sizes, va2.mean(1)-va2.std(1), va2.mean(1)+va2.std(1), alpha=0.15)
plt.xlabel("Number of training examples"); plt.ylabel("F1 score")
plt.title("Learning Curve"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("learning_curve.png", dpi=130)

print("\nSaved validation_curve.png and learning_curve.png in your working folder.")
plt.show()