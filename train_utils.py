"""
train_utils.py
--------------
Shared training / evaluation loop used by every stage so results are
directly comparable (same optimizer, same loss, same #epochs unless a
stage explicitly overrides it).
"""

import torch
import torch.nn as nn


def train_model(model, train_loader, val_loader, epochs=25, lr=1e-3,
                 device="cpu", verbose=False):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

        val_acc, val_loss = evaluate_with_loss(model, val_loader, criterion, device=device)
        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1}/{epochs}  val_acc={val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_acc


@torch.no_grad()
def evaluate_with_loss(model, loader, criterion, device="cpu"):
    model.eval()
    correct, total = 0, 0
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        total_loss += criterion(out, yb).item() * yb.size(0)
        pred = out.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    return correct / total, total_loss / total


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        pred = out.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    return correct / total


@torch.no_grad()
def evaluate_full_metrics(model, loader, device="cpu"):
    """Returns accuracy, precision, recall, f1 (macro-averaged)."""
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score

    model.eval()
    all_preds, all_labels = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        pred = out.argmax(dim=1)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(yb.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
