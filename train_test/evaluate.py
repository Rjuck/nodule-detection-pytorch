import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay,
)

import torch

@torch.no_grad()
def predict_probs(model, loader, device, desc="Eval"):
    model.eval()
    use_amp = device.type == "cuda"
    all_probs = []
    all_targets = []

    progress_bar = tqdm(loader, desc=desc, leave=False, file=sys.stdout, mininterval=0.5)
    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        images = loader.dataset._gpu_transform(images)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
        
        probs = torch.sigmoid(logits)
        all_probs.append(probs.cpu().numpy().ravel())
        all_targets.append(labels.cpu().numpy().ravel())

    y_true = np.concatenate(all_targets).astype(int)
    y_probs = np.concatenate(all_probs)
    return y_true, y_probs

"""
Finding the threshold that maximize F1-score
"""
def find_optimal_threshold(y_true, y_probs):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)

    p = precisions[:-1]
    r = recalls[:-1]
    f1_scores = np.divide(
        2 * p * r,
        p + r,
        out=np.zeros_like(p),
        where=(p + r) > 0
    )

    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])

"""
Plot and save curves of Loss, AUROC e PR-AUC
"""
def plot_training_history(history, model_name, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title(f"{model_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # AUROC
    axes[1].plot(epochs, history["train_auc"], label="Train AUROC", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_auroc"], label="Val AUROC", marker="o", markersize=3)
    axes[1].set_title(f"{model_name} - AUROC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUROC")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Validation AP (PR-AUC)
    axes[2].plot(epochs, history["val_ap"], label="Val AP (PR-AUC)", color="green", marker="o", markersize=3)
    axes[2].set_title(f"{model_name} - Validation PR-AUC")
    axes[2].set_xlabel("Epoca")
    axes[2].set_ylabel("Average Precision")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"{model_name}_history.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Training graph saved in: {out_path}")

"""
Load the best checkpoint, calibrate the threshold on validation set and evaluate all metrics on test set. 
"""
def evaluate_on_test(model, checkpoint_path, loaders, device, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    model_name = getattr(model, "name", "model")

    # Loading checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        saved_epoch = checkpoint.get("epoch", "?")
        saved_val_auc = checkpoint.get("val_auroc", float("nan"))
        print(f"Checkpoint loaded '{checkpoint_path}' (Epoch {saved_epoch}, Val AUROC: {saved_val_auc:.4f})")
    else:
        model.load_state_dict(checkpoint)
        print(f"Loaded state_dict '{checkpoint_path}'")

    model.to(device)

    # 1. Threshold calibration on Validation Set
    val_true, val_probs = predict_probs(model, loaders["val"], device, desc="Val Threshold")
    best_thresh, val_best_f1 = find_optimal_threshold(val_true, val_probs)
    print(f"Best threshold on Validation (max F1 = {val_best_f1:.4f}): {best_thresh:.4f}")

    # 2. Evaluation on Test Set
    test_true, test_probs = predict_probs(model, loaders["test"], device, desc="Test Eval")
    test_pred = (test_probs >= best_thresh).astype(int)

    auroc = roc_auc_score(test_true, test_probs)
    ap = average_precision_score(test_true, test_probs)
    acc = accuracy_score(test_true, test_pred)
    prec = precision_score(test_true, test_pred, zero_division=0)
    rec = recall_score(test_true, test_pred, zero_division=0)
    f1 = f1_score(test_true, test_pred, zero_division=0)
    cm = confusion_matrix(test_true, test_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print("\n" + "=" * 55)
    print(f"RESULTS TEST SET — {model_name.upper()} (threshold = {best_thresh:.4f})")
    print("=" * 55)
    print(f"AUROC (ROC-AUC):       {auroc:.4f}")
    print(f"PR-AUC (Avg Prec):     {ap:.4f}")       # TODO: studiare spiegazione PR-AUC -> average precisio (AP)
    print(f"Accuracy:              {acc:.4f}")
    print(f"Precision:             {prec:.4f}")
    print(f"Recall (Sensitivity):  {rec:.4f}")
    print(f"Specificity:           {specificity:.4f}")
    print(f"F1-Score:              {f1:.4f}")
    print("-" * 55)
    print(f"Confusion Matrix:  TN={tn} | FP={fp} | FN={fn} | TP={tp}")
    print("=" * 55)

    # 3. Plot Confusion Matrix, ROC Curve and Precision-Recall Curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negativo (0)", "Positivo (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title(f"{model_name} - Confusion Matrix\n(soglia={best_thresh:.3f})")

    fpr, tpr, _ = roc_curve(test_true, test_probs)
    axes[1].plot(fpr, tpr, label=f"AUROC = {auroc:.4f}", linewidth=2)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title(f"{model_name} - ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    prec_curve, rec_curve, _ = precision_recall_curve(test_true, test_probs)
    baseline_pos = test_true.mean()
    axes[2].plot(rec_curve, prec_curve, color="darkorange", label=f"PR-AUC = {ap:.4f}", linewidth=2)
    axes[2].axhline(baseline_pos, color="k", linestyle="--", alpha=0.4, label=f"Baseline ({baseline_pos:.3f})")
    axes[2].set_title(f"{model_name} - Precision-Recall Curve")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"{model_name}_test_eval.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Plot test saved in: {out_path}")

    return {
        "model_name": model_name,
        "threshold": best_thresh,
        "auroc": auroc,
        "pr_auc": ap,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": specificity,
        "f1": f1,
        "confusion_matrix": cm,
        "y_true": test_true,
        "y_probs": test_probs,
        "y_pred": test_pred,
    }