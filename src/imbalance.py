from pathlib import Path
import warnings
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

FS = 256.0
RNG = 42
rng = np.random.default_rng(RNG)
chbmit_dir = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\chbmit")

# ---- load CHB-MIT ----
npz = np.load(chbmit_dir / "eeg-seizure_val.npz", allow_pickle=True)
S = npz[[k for k in npz.files if k.endswith("_signals")][0]].astype(np.float32)
y = npz[[k for k in npz.files if k.endswith("_labels")][0]].astype(int)

# ---- feature extraction (13 per channel -> 299) ----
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
print("features:", X.shape, " original positive rate:", round(float(y.mean()),3))

# ---- thin positives to ~5% to study SEVERE imbalance (CHB-MIT's real rarity) ----
pos = np.where(y==1)[0]; neg = np.where(y==0)[0]
keep = rng.choice(pos, size=int(0.05/0.95*len(neg)), replace=False)
idx = np.concatenate([neg, keep]); rng.shuffle(idx)
X, y = X[idx], y[idx]
print("after thinning -> positive rate:", round(float(y.mean()),3), " n=", len(y))

# ---- split; ALL resampling is applied to TRAIN ONLY (prevents leakage) ----
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=RNG)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

# ---- dependency-free resampling techniques ----
def oversample(X, y):                       # duplicate minority at random
    pos = X[y==1]; neg = X[y==0]
    extra = pos[rng.integers(0, len(pos), len(neg)-len(pos))]
    return np.vstack([neg, pos, extra]), np.r_[np.zeros(len(neg)), np.ones(len(pos)+len(extra))].astype(int)

def undersample(X, y):                      # drop majority at random
    pos = X[y==1]; neg = X[y==0]
    negs = neg[rng.choice(len(neg), len(pos), replace=False)]
    return np.vstack([negs, pos]), np.r_[np.zeros(len(pos)), np.ones(len(pos))].astype(int)

def smote(X, y, k=5):                        # synthesise minority points between neighbours
    pos = X[y==1]; need = (y==0).sum() - (y==1).sum()
    nn = NearestNeighbors(n_neighbors=k+1).fit(pos); _, nbr = nn.kneighbors(pos)
    synth = []
    for _ in range(need):
        i = rng.integers(len(pos)); j = nbr[i, rng.integers(1, k+1)]
        synth.append(pos[i] + rng.random()*(pos[j]-pos[i]))
    return np.vstack([X, synth]), np.r_[y, np.ones(need)].astype(int)

def report(name, Xt, yt, cw=None):
    clf = LogisticRegression(max_iter=2000, class_weight=cw).fit(Xt, yt)
    proba = clf.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
    print("%-16s P=%.3f  R=%.3f  F1=%.3f  PR-AUC=%.3f" % (name,
        precision_score(yte, pred, zero_division=0), recall_score(yte, pred, zero_division=0),
        f1_score(yte, pred, zero_division=0), average_precision_score(yte, proba)))

print("\n--- imbalance handling (precision/recall trade-off) ---")
report("Baseline (none)", Xtr, ytr)
report("Oversample",      *oversample(Xtr, ytr))
report("Undersample",     *undersample(Xtr, ytr))
report("SMOTE",           *smote(Xtr, ytr))
report("Class-weight",    Xtr, ytr, cw="balanced")