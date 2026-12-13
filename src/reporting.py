from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_outputs(results, y_test, output_dir, n_train, n_val, n_test):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame([r["metrics"] for r in results.values()])
    metrics.to_csv(output_dir/"test_results.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, result) in zip(axes.flat, results.items()):
        h = result["history"]
        ax.plot(range(1, len(h["train_loss"])+1), h["train_loss"], label="Training loss")
        ax.plot(range(1, len(h["val_loss"])+1), h["val_loss"], label="Validation loss")
        ax.set_title(name); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3); ax.legend()
    fig.suptitle("Learning Curves: Baseline vs Regularization")
    fig.tight_layout(); fig.savefig(output_dir/"learning_curves.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(metrics["experiment"], metrics["test_accuracy"])
    ax.set_ylim(0, 1); ax.set_ylabel("Test accuracy")
    ax.set_title("Test Accuracy by Experiment"); ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(output_dir/"test_accuracy_comparison.png", dpi=160); plt.close(fig)

    predictions = {"actual_label": y_test}
    for name, result in results.items():
        key = name.lower().replace(" ", "_").replace("+", "plus")
        predictions[key+"_prediction"] = result["predictions"]
    pd.DataFrame(predictions).to_csv(output_dir/"predictions.csv", index=False)

    best = metrics.sort_values("test_f1_macro", ascending=False).iloc[0]
    baseline = metrics[metrics.experiment == "Baseline"].iloc[0]
    report = f"""# Model Validation and Regularization Report

## Dataset and split
Scikit-learn handwritten digits dataset: 64 input features and 10 digit classes.
- Training examples: {n_train}
- Validation examples: {n_val}
- Test examples: {n_test}
- Stratified split: 64% training, 16% validation, 20% test.
- StandardScaler was fitted only on training data to prevent data leakage.

## Experiments
Baseline, dropout, L2 weight decay, and dropout + L2 were compared. Early stopping monitors validation loss and restores the best validation checkpoint.

## Measured test results
{metrics.to_string(index=False)}

Best model by test macro-F1: **{best['experiment']}** (macro-F1 {best['test_f1_macro']:.4f}).
Baseline test accuracy: {baseline['test_accuracy']:.4f}.

## Interpretation
Review `learning_curves.png`. A widening gap where training loss falls while validation loss rises or stops improving can indicate overfitting. Regularization may improve generalization, but results depend on the dataset.

## Output files
- `learning_curves.png`: training and validation loss curves.
- `test_accuracy_comparison.png`: test accuracy comparison.
- `test_results.csv`: test metrics.
- `predictions.csv`: test predictions from all models.
"""
    (output_dir/"report.md").write_text(report, encoding="utf-8")
