from pathlib import Path
import warnings
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score

FS = 256.0   # CHB-MIT sampling rate

chbmit_dir = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\chbmit")
# the 380 MB val file keeps the natural imbalance and is laptop-friendly
# (the 1.7 GB train file is overkill for logistic regression)
npz = np.load(chbmit_dir / "eeg-seizure_val.npz", allow_pickle=True)

sig_key = [k for k in npz.files if k.endswith("_signals")][0]
lab_key = [k for k in npz.files if k.endswith("_labels")][0]
S = npz[sig_key].astype(np.float32)        # (n, 23 channels, 256 samples)
y = npz[lab_key].astype(int)

uniq, cnt = np.unique(y, return_counts=True)
print("signals:", S.shape, " labels:", y.shape)
print("class counts:", dict(zip(uniq.tolist(), cnt.tolist())),
      " positive rate:", round(float(y.mean()), 3))


class MultiChannelEEG(BaseEstimator, TransformerMixin):
    """13 EEG features per channel, stacked -> 23*13 = 299 features per window."""
    BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
             "beta": (13, 30), "gamma": (30, 45)}

    def __init__(self, fs=FS):
        self.fs = fs

    def fit(self, X, y=None):
        return self

    def _feats(self, X):                       # X: (m, time) -> (m, 13)
        d1 = np.diff(X, axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # flat channels -> harmless skew/kurt warnings
            f = [X.mean(1), X.std(1), X.min(1), X.max(1),
                 skew(X, axis=1), kurtosis(X, axis=1),
                 np.sqrt((X ** 2).mean(1)), np.abs(d1).sum(1)]
            psd = np.abs(np.fft.rfft(X, axis=1)) ** 2
            fr = np.fft.rfftfreq(X.shape[1], d=1 / self.fs)
            tot = psd.sum(1) + 1e-12
            for lo, hi in self.BANDS.values():
                f.append(psd[:, (fr >= lo) & (fr < hi)].sum(1) / tot)
        F = np.column_stack(f)
        return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)  # flat channels -> NaN -> 0

    def transform(self, X):                    # (n, channels, time) -> (n, channels*13)
        n, c, t = X.shape
        return self._feats(X.reshape(n * c, t)).reshape(n, c * 13)


Xtr, Xte, ytr, yte = train_test_split(S, y, test_size=0.25, stratify=y, random_state=42)
pipe = Pipeline([("feat", MultiChannelEEG(FS)), ("scale", StandardScaler()),
                 ("clf", LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
proba = pipe.predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)
print("features per window:", 23 * 13)
print("Baseline (feat+LR)  Acc=%.3f  F1=%.3f  PR-AUC=%.3f"
      % (accuracy_score(yte, pred), f1_score(yte, pred), average_precision_score(yte, proba)))