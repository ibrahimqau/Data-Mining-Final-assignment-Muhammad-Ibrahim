from pathlib import Path
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score

FS = 173.61   # Bonn sampling rate (note: differs from the UCI set's ~178)

# the folder that contains the five sub-folders Z, O, N, F, S
bonn_dir = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\bonn")

# ---- load all 500 files; set E (folder S) is the seizure class ----
all_folders = ["Z", "O", "N", "F", "S"]
seizure = {"S"}                       # S = set E = ictal / seizure
signals, labels = [], []
for folder in all_folders:
    for f in sorted((bonn_dir / folder).glob("**/*.txt")):
        signals.append(np.loadtxt(f))
        labels.append(1 if folder in seizure else 0)

min_len = min(len(s) for s in signals)          # 4096 or 4097 depending on export
X = np.array([s[:min_len] for s in signals])
y = np.array(labels)

print("files read:", len(signals), " shape:", X.shape)
print("seizure(1)=", int(y.sum()), " non-seizure(0)=", int((y == 0).sum()),
      " positive rate=", round(float(y.mean()), 3))

# ---- same feature pipeline as dataset 1, just with Bonn's sampling rate ----
class EEGFeatures(BaseEstimator, TransformerMixin):
    BANDS = {"delta":(0.5,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
    def __init__(self, fs=FS): self.fs = fs
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = np.asarray(X, float); d1 = np.diff(X, axis=1)
        feats = [X.mean(1), X.std(1), X.min(1), X.max(1),
                 skew(X, axis=1), kurtosis(X, axis=1),
                 np.sqrt((X**2).mean(1)), np.abs(d1).sum(1)]
        psd = np.abs(np.fft.rfft(X, axis=1))**2
        freqs = np.fft.rfftfreq(X.shape[1], d=1/self.fs); total = psd.sum(1)+1e-12
        for lo,hi in self.BANDS.values():
            feats.append(psd[:, (freqs>=lo)&(freqs<hi)].sum(1)/total)
        return np.column_stack(feats)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
pipeB = Pipeline([("extract", EEGFeatures(FS)), ("scale", StandardScaler()),
                  ("pca", PCA(n_components=8)),
                  ("clf", LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
proba = pipeB.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
print("Pipeline B  Acc=%.3f  F1=%.3f  PR-AUC=%.3f"
      % (accuracy_score(yte, pred), f1_score(yte, pred), average_precision_score(yte, proba)))