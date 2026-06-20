from pathlib import Path
import warnings
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

warnings.filterwarnings("ignore", category=ConvergenceWarning)
FS = 256.0
RNG = 42
rng = np.random.default_rng(RNG)
chbmit_dir = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\chbmit")

# ---- load + features ----
npz = np.load(chbmit_dir / "eeg-seizure_val.npz", allow_pickle=True)
S = npz[[k for k in npz.files if k.endswith("_signals")][0]].astype(np.float32)
y = npz[[k for k in npz.files if k.endswith("_labels")][0]].astype(int)

class MultiChannelEEG(BaseEstimator, TransformerMixin):
    BANDS = {"delta":(0.5,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
    def __init__(self, fs=FS): self.fs = fs
    def fit(self, X, y=None): return self
    def _feats(self, X):
        d1 = np.diff(X, axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f = [X.mean(1), X.std(1), X.min(1), X.max(1), skew(X,axis=1), kurtosis(X,axis=1),
                 np.sqrt((X**2).mean(1)), np.abs(d1).sum(1)]
            psd = np.abs(np.fft.rfft(X, axis=1))**2
            fr = np.fft.rfftfreq(X.shape[1], d=1/self.fs); tot = psd.sum(1)+1e-12
            for lo,hi in self.BANDS.values():
                f.append(psd[:, (fr>=lo)&(fr<hi)].sum(1)/tot)
        return np.nan_to_num(np.column_stack(f), nan=0.0, posinf=0.0, neginf=0.0)
    def transform(self, X):
        n,c,t = X.shape
        return self._feats(X.reshape(n*c, t)).reshape(n, c*13)

X = MultiChannelEEG(FS).transform(S)

# ---- thin to ~5% severe imbalance (same construction as Section 6) ----
pos = np.where(y==1)[0]; neg = np.where(y==0)[0]
keep = rng.choice(pos, size=int(0.05/0.95*len(neg)), replace=False)
idx = np.concatenate([neg, keep]); rng.shuffle(idx)
X, y = X[idx], y[idx]
print("severe set -> positive rate:", round(float(y.mean()), 3), " n =", len(y))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=RNG)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

# ---- Q4: regularisation x imbalance handling ----
penalties = {"L2": 0.0, "L1": 1.0, "ElasticNet": 0.5}
print(f"\n{'Penalty':11s} {'Imbalance':13s} {'Prec':>6} {'Rec':>6} {'F1':>6} {'PR-AUC':>7}")
print("-" * 54)
for pn, lr in penalties.items():
    for hand, cw in [("none", None), ("class-weight", "balanced")]:
        clf = LogisticRegression(C=0.5, solver="saga", l1_ratio=lr,
                                 class_weight=cw, max_iter=5000).fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
        print(f"{pn:11s} {hand:13s} {precision_score(yte,pred,zero_division=0):6.3f} "
              f"{recall_score(yte,pred,zero_division=0):6.3f} {f1_score(yte,pred,zero_division=0):6.3f} "
              f"{average_precision_score(yte,proba):7.3f}")
    print()