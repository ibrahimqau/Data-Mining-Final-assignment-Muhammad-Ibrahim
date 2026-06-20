import pandas as pd

csv_path = r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\uci\uci_seizure.csv"      # keep the r before the quote

df = pd.read_csv(csv_path)
print("shape:", df.shape)
print("first columns:", list(df.columns[:3]))
print("last columns:", list(df.columns[-3:]))

# class 1 = seizure -> 1 ;  classes 2-5 = non-seizure -> 0
y = (df["y"] == 1).astype(int)
print("\nclass counts:\n", y.value_counts())
print("positive (seizure) rate:", round(float(y.mean()), 3))