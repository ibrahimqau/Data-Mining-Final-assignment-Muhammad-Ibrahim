import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score

FS = 178.0
csv_path = r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\uci\uci_seizure.csv"
df = pd.read_csv(csv_path)
X = df[[c for c in df.columns if c.startswith("X")]].values.astype(float)
y = (df["y"] == 1).astype(int).values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

FEATURE_NAMES = ["mean","std","min","max","skew","kurtosis","rms","line_length",
                 "delta","theta","alpha","beta","gamma"]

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

# extract features once (fit on train only -> no leakage)
pre = Pipeline([("extract", EEGFeatures()), ("scale", StandardScaler())])
Ftr = pre.fit_transform(Xtr)
Fte = pre.transform(Xte)

penalties = {
    "L2 (Ridge)": dict(l1_ratio=0.0),   # 0.0 = pure L2 (ridge)
    "L1 (Lasso)": dict(l1_ratio=1.0),   # 1.0 = pure L1 (lasso)
    "ElasticNet": dict(l1_ratio=0.5),   # mix of both
}

print(f"{'Penalty':12s} {'Acc':>6} {'F1':>6} {'PR-AUC':>7} {'zeroed':>8}")
for name, cfg in penalties.items():
    clf = LogisticRegression(C=0.1, solver="saga", max_iter=5000, **cfg).fit(Ftr, ytr)
    proba = clf.predict_proba(Fte)[:, 1]; pred = (proba >= 0.5).astype(int)
    w = clf.coef_.ravel(); n_zero = int(np.sum(np.abs(w) < 1e-6))
    print(f"{name:12s} {accuracy_score(yte,pred):6.3f} {f1_score(yte,pred):6.3f} "
          f"{average_precision_score(yte,proba):7.3f} {n_zero:4d}/{len(w)}")
    if "L1" in name:
        kept = [FEATURE_NAMES[i] for i in range(len(w)) if abs(w[i]) >= 1e-6]
        print("   L1 kept:", kept)