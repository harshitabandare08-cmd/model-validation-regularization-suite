from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.experiments import run_experiments
from src.reporting import save_outputs

def main():
    print("Loading handwritten digits dataset...")
    data = load_digits()
    X, y = data.data.astype("float32"), data.target.astype("int64")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.20, random_state=42, stratify=y_trainval)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_val = scaler.transform(X_val).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")
    print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
    results = run_experiments(X_train, y_train, X_val, y_val, X_test, y_test)
    out = Path(__file__).resolve().parent / "outputs"
    save_outputs(results, y_test, out, len(X_train), len(X_val), len(X_test))
    print(f"Finished. See generated files in: {out}")

if __name__ == "__main__":
    main()
