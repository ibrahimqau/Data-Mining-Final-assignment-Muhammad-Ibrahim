import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score

# --- load ---
csv_path = r"D:\Imsciences MSDS 2025\Semester 3\Data Mining Assignment\env1\data\raw\uci\uci_seizure.csv"
df = pd.read_csv(csv_path)

# features = the 178 EEG columns (X1..X178); the 'Unnamed' id column is left out
X = df[[c for c in df.columns if c.startswith("X")]].values
y = (df["y"] == 1).astype(int).values          # class 1 = seizure -> 1, else 0

# --- stratified train/test split (keeps the 4:1 ratio in both halves) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

# --- scale features, then fit logistic regression ---
scaler = StandardScaler().fit(X_train)
model = LogisticRegression(max_iter=2000)
model.fit(scaler.transform(X_train), y_train)

# --- evaluate ---
proba = model.predict_proba(scaler.transform(X_test))[:, 1]
pred  = (proba >= 0.5).astype(int)

print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("F1-score:", round(f1_score(y_test, pred), 3))
print("PR-AUC  :", round(average_precision_score(y_test, proba), 3))