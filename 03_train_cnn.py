"""
STEP 3 - Train a CNN on the images (small CNN from scratch: tiny / small / medium).

What happens, in order:
  1. Load the train and validation images (split by person, processing_common.person_split:
     persons 1-6 = train, 7-8 = validation; the test persons 9-10 are NOT used here).
  2. Normalization: pixels from 0..1 to -1..1, with mean 0.5 and std 0.5 (as in the course slides).
  3. Build the network (models_cnn.py).
  4. Repeat for each epoch:
       - TRAIN: show all training images (with augmentation), compute the loss
         (cross-entropy), backpropagation, update the weights with AdamW.
       - VALIDATION: measure loss and accuracy on the validation images (no augmentation,
         no weight updates).
       - If the validation loss is the best so far, SAVE the network ("checkpoint").
       - EARLY STOPPING (Week 4): if the validation loss has not improved for `patience`
         epochs, stop. The saved network is the one from the best epoch.
  5. Save a history CSV (loss/accuracy per epoch) and a plot of the learning curves:
     both go in the report, to show whether the model over- or under-fits.

Regularization used (Week 4): weight decay, dropout, batch norm, data augmentation, early stopping.

How to run it: change the SETTINGS below (DATA_DIR once, then MODEL = "tiny", "small" or "medium"), then run
    python 03_train_cnn.py
It works on a normal laptop CPU (slow but fine for tiny/small); on Google Colab with a GPU it is much faster.
"""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import processing_common as dc
from models_cnn import build_model, count_parameters

# ---- SETTINGS: change these, then run the script ----
DATA_DIR = "/Users/emmaborchini/Downloads/asl_dataset" # ASL-HG folder with the RAW photos, one sub-folder per letter
MODEL = "tiny"           # "tiny" | "small" | "medium" (Emma: "resnet18")
OUT_DIR = "runs_v4"          # folder for checkpoints and logs
EPOCHS = 40               # maximum; early stopping usually stops before
BATCH_SIZE = 64
LR = 1e-3                 # learning rate of AdamW
WEIGHT_DECAY = 0.01       # L2 regularization (as in the exercises)
DROPOUT = 0.3
PATIENCE = 10              # early stopping patience (epochs)
AUGMENT = True            # False = no data augmentation (for the with/without experiment)
SEED = 0


def set_seed(seed):
    """Same seed -> same random numbers -> results can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# The two functions below follow the same scheme as the exercise class (Lesson 4: train() and val()).
def train(dataloader, model, loss_fn, optimizer, device):
    """One epoch of TRAINING. Returns (average loss, accuracy) on the training set."""
    size = len(dataloader.dataset)
    model.train()                          # dropout ON, batch norm uses the batch statistics
    total_loss, correct = 0.0, 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)
        total_loss += loss.item()

        # Backpropagation
        loss.backward()                    # compute the gradients
        optimizer.step()                   # update the weights
        optimizer.zero_grad()              # reset the gradients for the next batch

        # Accuracy: the predicted class is the one with the highest score
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    return total_loss / len(dataloader), correct / size


def val(dataloader, model, loss_fn, device):
    """Evaluation on the VALIDATION set: no weight updates, no augmentation."""
    size = len(dataloader.dataset)
    model.eval()                           # dropout OFF, batch norm uses the saved statistics
    val_loss, correct = 0.0, 0
    with torch.no_grad():                  # no gradients needed: faster and uses less memory
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            val_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    return val_loss / len(dataloader), correct / size


def main():
    set_seed(SEED)
    # GPU on Colab (cuda), Apple chip on a Mac (mps), otherwise CPU
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"    
    run_name = f"{MODEL}_{dc.IMG_SIZE}px_lr{LR}" + ("" if AUGMENT else "_noaug")
    out_dir = Path(OUT_DIR) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}   run: {run_name}")

    # ---- 1-2. Data ----
    classes = dc.CLASSES                                 # the fixed list of letters (processing_common.py)
    print("train set:")
    train_paths, train_labels = dc.person_split(DATA_DIR, "train")      # which photos, which letters
    train_ds = dc.ImageDataset(train_paths, train_labels)
    print("validation set:")
    val_paths, val_labels = dc.person_split(DATA_DIR, "val")
    val_ds = dc.ImageDataset(val_paths, val_labels)
    train_ds.transform = dc.train_transform if AUGMENT else dc.val_transform   # augmentation only here
    val_ds.transform = dc.val_transform
    print(f"classes: {len(classes)}   train: {len(train_ds)}   val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    # ---- 3. Model, loss, optimizer ----
    model = build_model(MODEL, len(classes), DROPOUT).to(device)
    n_params = count_parameters(model)
    print(f"model {MODEL}: {n_params:,} parameters")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)  # label smoothing to reduce overfitting (Week 6, slide 29)
    # AdamW = Adam with "decoupled" weight decay (L2), as in the Week 2 exercise notebook: more stable than Adam
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # halve the learning rate when the validation loss stops improving for 2 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    # ---- 4. Training loop with early stopping ----
    best_loss, early_stopping_counter, history = float("inf"), 0, []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train(train_loader, model, loss_fn, optimizer, device)
        va_loss, va_acc = val(val_loader, model, loss_fn, device)
        scheduler.step(va_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "lr": lr})
        print(f"epoch {epoch:2d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  |  "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}  |  lr {lr:.1e}  ({time.time() - t0:.0f}s)")

        if va_loss < best_loss:
            best_loss = va_loss               # update best loss
            early_stopping_counter = 0        # reset counter
            torch.save({                                   # everything needed to use the model later
                "model_name": MODEL, "state_dict": model.state_dict(), "classes": classes,
                "img_size": dc.IMG_SIZE, "dropout": DROPOUT,
                "epoch": epoch, "val_acc": va_acc, "n_params": n_params, "settings": {"lr": LR, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "augment": AUGMENT, "seed": SEED},
            }, out_dir / "best.pt")
        else:
            early_stopping_counter += 1
            print(f"  no improvement in val loss. Early stopping counter: {early_stopping_counter}/{PATIENCE}")
        if early_stopping_counter >= PATIENCE:
            print("Early stopping triggered. Stopping training.")
            break

    # ---- 5. Save history and learning curves ----
    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    best = min(history, key=lambda h: h["val_loss"])
    summary = {"run": run_name, "model": MODEL, "n_params": n_params,
               "best_epoch": best["epoch"], "val_acc": best["val_acc"], "val_loss": best["val_loss"]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [h["epoch"] for h in history]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
        ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
        ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
        ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
        ax[1].plot(ep, [h["val_acc"] for h in history], label="validation")
        ax[1].set_title("accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
        fig.suptitle(f"{run_name} ({n_params:,} parameters)")
        fig.tight_layout()
        fig.savefig(out_dir / "curves.png", dpi=150)
    except ImportError:
        print("(matplotlib not installed: no plot, but history.csv is saved)")
    print(f"best epoch {best['epoch']}: val acc {best['val_acc']:.3f}.  Saved in {out_dir}")


if __name__ == "__main__":
    main()
