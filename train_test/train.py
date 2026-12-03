import os
import sys
import time
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score


class EarlyStopping:
    def __init__(self, patience=6, min_delta=1e-4, mode="max", save_path="best_model.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.save_path = save_path
        self.counter = 0
        self.best_score = float("-inf") if mode == "max" else float("inf")
        self.early_stop = False
    
    def __call__(self, score, model):
        improved = (
            score > self.best_score + self.min_delta
            if self.mode == "max"
            else score < self.best_score - self.min_delta
        )

        if improved:
            self.best_score = score
            self.counter = 0
            torch.save(model.state_dict(), self.save_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


"""
Execute a forward and backward epoch with Mixed Precision (FP16)
It allows fast computation in 16bit while saving the results in 32bit in order to reduce the memory usage and to improve the velocity of training
without loosing accuracy.

Calcoli sensibili come Batch Normalization e Loss avvengono in 32bit, mentre i calcoli matriciali e le convoluzioni avvengono in 16bit.

Per evitare Vanishing Gradient si moltiplica la loss per un fattore di scala (tipo 1024).
"""
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp=True):
    """Esegue un'intera epoca di training con Mixed Precision (FP16)."""
    model.train()
    running_loss = 0.0
    all_probs, all_targets = [], []
    num_samples = 0

    progress_bar = tqdm(loader, desc="Train", leave=False, file=sys.stdout, mininterval=0.5)
    for images, targets in progress_bar:
        images = images.to(device, non_blocking=True)
        images = loader.dataset._gpu_transform(images)
        targets = targets.to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):   # where the mixed precision is activated: all that is inside the with block will be executed in 16bit
            logits = model(images)
            loss = criterion(logits, targets)                            # criterion = BCEwithLogitLoss, it is automatically computed in 32bit by context manager (autocast)

        # the scaler ensure the block of vanishing gradient moltiplying the loss for a factor (like 1024)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()                                                 # update the scaler, if inf/NaN are present then it will be reduced for the next batch, otherwise it'll be increased

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size        # computing the mean loss per batch_size
        num_samples += batch_size

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        all_probs.append(torch.sigmoid(logits.detach()).cpu())
        all_targets.append(targets.cpu())
    
    # dividing per num_samples give a more accurate mean of loss
    epoch_loss = running_loss / num_samples
    epoch_aucroc = roc_auc_score(torch.cat(all_targets).numpy(), torch.cat(all_probs).numpy())
    return epoch_loss, epoch_aucroc


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, use_amp=True):
    """Valuta il modello sul validation set e calcola Loss + AUROC."""
    model.eval()
    running_loss = 0.0
    num_samples = 0

    all_probs = []
    all_targets = []

    progress_bar = tqdm(loader, desc="Val  ", leave=False, file=sys.stdout, mininterval=0.5)
    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        images = loader.dataset._gpu_transform(images)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        num_samples += batch_size

        all_probs.append(probs.cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    epoch_loss = running_loss / num_samples
    y_true = np.concatenate(all_targets).ravel()
    y_score = np.concatenate(all_probs).ravel()
    epoch_auroc = roc_auc_score(y_true, y_score)
    epoch_ap = average_precision_score(y_true, y_score)             # represent the relation between precision and recall during the variation of the classification threshold

    return epoch_loss, epoch_auroc, epoch_ap


def fit(model, loaders, pos_weight_value, device, epochs=10, lr=1e-4, weight_decay=1e-4, save_path="checkpoints/best_resnet50.pth"):
    """Ciclo completo di addestramento con salvataggio del miglior checkpoint."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    use_amp = device.type == "cuda"

    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
  
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) # TODO: differenza con gli altri ADAM?
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer, T_max=epochs, eta_min=1e-6
    # )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    # it prevent gradient underflow in mixed precision model
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)              # multiply the gradient for a factor before starting the backward

    history = {
        "train_loss": [],
        "train_auc": [],
        "val_loss": [],
        "val_auroc": [],
        "val_ap": [],
        "lr": [],
    }

    best_auroc = 0.0
    model_name = getattr(model, "name", "model")
    early_stopper = EarlyStopping(patience=6, min_delta=1e-4, mode="max", save_path=f"checkpoints/{model_name}_best.pt")

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_aucroc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, use_amp
        )
        val_loss, val_auroc, val_ap = validate_one_epoch(
            model, loaders["val"], criterion, device, use_amp
        )

        scheduler.step(val_loss)                # per usare RedueLROnPlateau --> osserva andamento della loss
        # scheduler.step()                      # per usare CosineAnnealingLR

        elapsed = time.time() - start_time

        history["train_loss"].append(train_loss)
        history["train_auc"].append(train_aucroc)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)
        history["val_ap"].append(val_ap)
        history["lr"].append(current_lr)

        # history --> .pth
        saved_msg = ""
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auroc": val_auroc,
                    "val_loss": val_loss,
                },
                save_path,
            )
            saved_msg = "  <-- [SAVED BEST]"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train AUROC: {train_aucroc} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val AUROC: {val_auroc:.4f} | "
            f"Val AP: {val_ap}{saved_msg}"
        )

        # Early stopper --> .pt
        if early_stopper(val_auroc, model):
            print(f"Early stopping all'epoca {epoch} | Miglior Val AUROC: {early_stopper.best_score:.4f}")
            break

    print(f"\nTraining completato. Miglior Val AUROC: {best_auroc:.4f}")
    return history