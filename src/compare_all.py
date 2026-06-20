from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, average_precision_score

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ----------------------------- paths -----------------------------
UCI_CSV = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\uci\uci_seizure.csv") 
BONN_DIR   = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\bonn")
CHBMIT_DIR = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\chbmit")

# --------------- flexible extractor: (n,time) OR (n,channels,time) ---------------
class EEGFeatures(BaseEstimator, TransformerMixin):
    BANDS = {"delta":(0.5,4),"theta":(4,8),"alpha":(8,13),"beta":(13,30),"gamma":(30,45)}
    def __init__(self, fs): self.fs = fs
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
        X = np.asarray(X, float)
        if X.ndim == 2: return self._feats(X)
        n,c,t = X.shape
        return self._feats(X.reshape(n*c, t)).reshape(n, c*13)

# ----------------------------- loaders -----------------------------
def load_uci():
    df = pd.read_csv(UCI_CSV)
    X = df[[c for c in df.columns if c.startswith("X")]].values.astype(float)
    return X, (df["y"] == 1).astype(int).values, 178.0

def load_bonn():
    sigs, labs = [], []
    for folder in ["Z","O","N","F","S"]:
        for fp in sorted((BONN_DIR/folder).glob("**/*.txt")):
            sigs.append(np.loadtxt(fp)); labs.append(1 if folder == "S" else 0)
    m = min(len(s) for s in sigs)
    return np.array([s[:m] for s in sigs]), np.array(labs), 173.61

def load_chbmit():
    npz = np.load(CHBMIT_DIR/"eeg-seizure_val.npz", allow_pickle=True)
    S = npz[[k for k in npz.files if k.endswith("_signals")][0]].astype(np.float32)
    return S, npz[[k for k in npz.files if k.endswith("_labels")][0]].astype(int), 256.0

datasets  = {"UCI": load_uci(), "Bonn": load_bonn(), "CHB-MIT": load_chbmit()}
penalties = {"L2 (Ridge)": 0.0, "L1 (Lasso)": 1.0, "ElasticNet": 0.5}

# ------------------- cross-dataset regularisation table -------------------
print(f"{'Dataset':9s} {'Penalty':12s} {'Acc':>6} {'F1':>6} {'PR-AUC':>7} {'zeroed':>9}")
print("-" * 54)
for dn, (Xr, y, fs) in datasets.items():
    F = EEGFeatures(fs).transform(Xr)
    Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.25, stratify=y, random_state=42)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    for pn, lr in penalties.items():
        clf = LogisticRegression(C=0.5, solver="saga", l1_ratio=lr, max_iter=5000).fit(Xtr, ytr)
        w = clf.coef_.ravel(); zeroed = int(np.sum(np.abs(w) < 1e-6))
        proba = clf.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
        print(f"{dn:9s} {pn:12s} {accuracy_score(yte,pred):6.3f} {f1_score(yte,pred):6.3f} "
              f"{average_precision_score(yte,proba):7.3f} {zeroed:4d}/{len(w)}")
    print()