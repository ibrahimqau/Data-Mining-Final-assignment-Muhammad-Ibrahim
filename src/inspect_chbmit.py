from pathlib import Path
import numpy as np

data_dir = Path(r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\chbmit")

sample = data_dir / "eeg-predictive_val_balanced.npz"   # smallest file, just to learn the format
npz = np.load(sample, allow_pickle=True)
print("file:", sample.name)
print("arrays inside:", npz.files)
for k in npz.files:
    arr = npz[k]
    print(f"  {k}:  shape={arr.shape}  dtype={arr.dtype}")
    if arr.ndim == 1 and arr.size < 1e7:           # likely the label array
        uniq, cnt = np.unique(arr, return_counts=True)
        if len(uniq) <= 10:
            print("     label values -> counts:", dict(zip(uniq.tolist(), cnt.tolist())))