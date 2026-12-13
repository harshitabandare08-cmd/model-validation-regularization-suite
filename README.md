# Robust Model Validation Suite with Regularization Experiments

## Features
- Uses scikit-learn's built-in handwritten digits dataset (64 features, 10 classes).
- Stratified train/validation/test split: 64% / 16% / 20%.
- Scaler is fitted only on training data to prevent data leakage.
- NumPy neural network with ReLU and softmax.
- Compares baseline, dropout, L2, and dropout + L2.
- Early stopping uses validation loss and restores the best checkpoint.
- Produces learning curves, test accuracy chart, CSV metrics, predictions, and report.

## Run in VS Code (Windows)
1. Extract ZIP and open this folder in VS Code.
2. Terminal → New Terminal.
3. `python -m venv .venv`
4. `.venv\Scripts\Activate.ps1`
   If blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
5. `python -m pip install -r requirements.txt`
6. `python main.py`
7. Open `outputs` to view results.

## Tests
`python -m unittest discover -s tests -v`

## Experiments
| Model | Dropout | L2 |
|---|---:|---:|
| Baseline | 0 | 0 |
| Dropout | 0.25 | 0 |
| L2 | 0 | 0.001 |
| Dropout + L2 | 0.25 | 0.001 |

Actual results are generated on your computer. This is an educational project, not a production deployment.
