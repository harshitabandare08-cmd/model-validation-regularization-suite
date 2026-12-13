import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.neural_network import SimpleNeuralNetwork

CONFIGS = {
    "Baseline": (0.0, 0.0),
    "Dropout": (0.25, 0.0),
    "L2": (0.0, 0.001),
    "Dropout + L2": (0.25, 0.001),
}

def run_one(name, dropout, l2, Xtr, ytr, Xv, yv, Xte, yte, epochs=100, patience=12):
    model = SimpleNeuralNetwork(Xtr.shape[1], 64, len(np.unique(ytr)), dropout, l2)
    history = {"train_loss": [], "val_loss": []}
    best_loss, best_weights, best_epoch, wait = float("inf"), model.get_weights(), 0, 0
    for epoch in range(epochs):
        model.train_epoch(Xtr, ytr, seed=42+epoch)
        tl, vl = model.loss(Xtr, ytr), model.loss(Xv, yv)
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        if vl < best_loss - 1e-5:
            best_loss, best_weights, best_epoch, wait = vl, model.get_weights(), epoch+1, 0
        else:
            wait += 1
        if wait >= patience:
            break
    model.set_weights(best_weights)
    pred = model.predict(Xte)
    metrics = {
        "experiment": name, "epochs_trained": len(history["train_loss"]),
        "best_epoch": best_epoch, "test_accuracy": accuracy_score(yte, pred),
        "test_precision_macro": precision_score(yte, pred, average="macro", zero_division=0),
        "test_recall_macro": recall_score(yte, pred, average="macro", zero_division=0),
        "test_f1_macro": f1_score(yte, pred, average="macro", zero_division=0),
        "final_train_loss": history["train_loss"][-1], "best_validation_loss": best_loss
    }
    return {"history": history, "metrics": metrics, "predictions": pred}

def run_experiments(Xtr, ytr, Xv, yv, Xte, yte):
    results = {}
    for name, (dropout, l2) in CONFIGS.items():
        print(f"Training {name}...")
        results[name] = run_one(name, dropout, l2, Xtr, ytr, Xv, yv, Xte, yte)
        print(f"Test accuracy: {results[name]['metrics']['test_accuracy']:.4f}")
    return results
