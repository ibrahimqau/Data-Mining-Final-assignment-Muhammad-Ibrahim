import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score

FS = 178.0   # ~178 samples per 1-second EEG segment

# ---------- load ----------
csv_path = r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\uci\uci_seizure.csv"
df = pd.read_csv(csv_path)
X = df[[c for c in df.columns if c.startswith("X")]].values.astype(float)
y = (df["y"] == 1).astype(int).values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# ---------- custom transformers ----------
class Bandpass(BaseEstimator, TransformerMixin):
    """Noise removal: keep only 0.5-40 Hz on each segment."""
    def fit(self, X, y=None):
        self.b, self.a = butter(4, [0.5/(FS/2), 40/(FS/2)], btype="band"); return self
    def transform(self, X):
        return filtfilt(self.b, self.a, np.asarray(X, float), axis=1)

class EEGFeatures(BaseEstimator, TransformerMixin):
    """Feature extraction: each 178-sample segment -> compact EEG features."""
    BANDS = {"delta":(0.5,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = np.asarray(X, float); d1 = np.diff(X, axis=1)
        feats = [X.mean(1), X.std(1), X.min(1), X.max(1),
                 skew(X, axis=1), kurtosis(X, axis=1),
                 np.sqrt((X**2).mean(1)), np.abs(d1).sum(1)]   # RMS, line length
        psd = np.abs(np.fft.rfft(X, axis=1))**2
        freqs = np.fft.rfftfreq(X.shape[1], d=1/FS); total = psd.sum(1) + 1e-12
        for lo, hi in self.BANDS.values():
            feats.append(psd[:, (freqs>=lo)&(freqs<hi)].sum(1)/total)
        return np.column_stack(feats)

def report(model, name):
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
    print(f"{name:34s} Acc={accuracy_score(yte,pred):.3f}  "
          f"F1={f1_score(yte,pred):.3f}  PR-AUC={average_precision_score(yte,proba):.3f}")

# ---------- compare ----------
report(Pipeline([("scale", StandardScaler()),
                 ("clf", LogisticRegression(max_iter=2000))]),
       "Baseline (raw features)")

report(Pipeline([("normalize", MinMaxScaler()),          # A: Normalize ->
                 ("denoise", Bandpass()),                #    Noise removal ->
                 ("select", SelectKBest(f_classif, k=40)),#   Feature selection
                 ("clf", LogisticRegression(max_iter=2000))]),
       "Pipeline A (norm->denoise->select)")

report(Pipeline([("extract", EEGFeatures()),             # B: Feature extraction ->
                 ("scale", StandardScaler()),            #    Scaling ->
                 ("pca", PCA(n_components=10)),           #    PCA
                 ("clf", LogisticRegression(max_iter=2000))]),
       "Pipeline B (extract->scale->PCA)")