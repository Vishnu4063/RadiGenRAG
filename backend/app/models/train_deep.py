import os
import sys
import json
import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.models.dataset3d import GliomaDataset3D, map_idh, map_mgmt, map_1p19q
from app.models.resnet3d import resnet50_3d

# Set random seeds for reproducibility
def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = alpha  # Class weights tensor (C,)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Filter out invalid labels (-1)
        valid_mask = (targets != -1)
        if not valid_mask.any():
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)
            
        inputs = inputs[valid_mask]
        targets = targets[valid_mask]
        
        # Calculate CE loss
        weight = self.alpha.to(inputs.device) if self.alpha is not None else None
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=weight, reduction='none')
        
        # Focal Loss factor
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        else:
            return focal_loss.sum()

def compute_class_weights(dataset: GliomaDataset3D, target_idx: int) -> torch.Tensor:
    """
    Computes class weights inversely proportional to class frequencies.
    """
    targets = []
    for folder in dataset.folders:
        try:
            meta = dataset.loader.get_patient_metadata(folder)
            if target_idx == 0:
                val = map_idh(meta.get("IDH"))
            elif target_idx == 1:
                val = map_mgmt(meta.get("MGMT_status"))
            else:
                val = map_1p19q(meta.get("1p19q"))
                
            if val != -1:
                targets.append(val)
        except Exception:
            pass
            
    if not targets:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
        
    counts = np.bincount(targets)
    if len(counts) < 2:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
        
    total = len(targets)
    weights = total / (len(counts) * counts.astype(float) + 1e-6)
    return torch.tensor(weights, dtype=torch.float32)

def evaluate(model, dataloader, device):
    model.eval()
    
    all_idh_preds, all_idh_trues = [], []
    all_mgmt_preds, all_mgmt_trues = [], []
    all_onep19q_preds, all_onep19q_trues = [], []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            idh_true, mgmt_true, onep19q_true = targets
            
            idh_out, mgmt_out, onep19q_out = model(inputs)
            
            # IDH predictions
            idh_pred = torch.argmax(idh_out, dim=1).cpu().numpy()
            idh_t = idh_true.numpy()
            valid_idh = idh_t != -1
            all_idh_preds.extend(idh_pred[valid_idh])
            all_idh_trues.extend(idh_t[valid_idh])
            
            # MGMT predictions
            mgmt_pred = torch.argmax(mgmt_out, dim=1).cpu().numpy()
            mgmt_t = mgmt_true.numpy()
            valid_mgmt = mgmt_t != -1
            all_mgmt_preds.extend(mgmt_pred[valid_mgmt])
            all_mgmt_trues.extend(mgmt_t[valid_mgmt])
            
            # 1p19q predictions
            onep19q_pred = torch.argmax(onep19q_out, dim=1).cpu().numpy()
            onep19q_t = onep19q_true.numpy()
            valid_onep19q = onep19q_t != -1
            all_onep19q_preds.extend(onep19q_pred[valid_onep19q])
            all_onep19q_trues.extend(onep19q_t[valid_onep19q])
            
    # Compute metrics
    metrics = {}
    
    # IDH
    if len(all_idh_trues) > 0:
        metrics["idh_acc"] = accuracy_score(all_idh_trues, all_idh_preds)
        metrics["idh_f1"] = f1_score(all_idh_trues, all_idh_preds, average="macro", zero_division=0)
    else:
        metrics["idh_acc"], metrics["idh_f1"] = 0.0, 0.0
        
    # MGMT
    if len(all_mgmt_trues) > 0:
        metrics["mgmt_acc"] = accuracy_score(all_mgmt_trues, all_mgmt_preds)
        metrics["mgmt_f1"] = f1_score(all_mgmt_trues, all_mgmt_preds, average="macro", zero_division=0)
    else:
        metrics["mgmt_acc"], metrics["mgmt_f1"] = 0.0, 0.0
        
    # 1p19q
    if len(all_onep19q_trues) > 0:
        metrics["1p19q_acc"] = accuracy_score(all_onep19q_trues, all_onep19q_preds)
        metrics["1p19q_f1"] = f1_score(all_onep19q_trues, all_onep19q_preds, average="macro", zero_division=0)
    else:
        metrics["1p19q_acc"], metrics["1p19q_f1"] = 0.0, 0.0
        
    metrics["avg_f1"] = (metrics["idh_f1"] + metrics["mgmt_f1"] + metrics["1p19q_f1"]) / 3.0
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Train multi-task 3D ResNet-50 molecular subtype classifier.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--fast-dev-run", action="store_true", help="Run a quick 2-epoch dry run with a subset.")
    args = parser.parse_args()
    
    set_seeds(42)
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    models_dir = os.path.join(project_root, "models", "deep")
    os.makedirs(models_dir, exist_ok=True)
    checkpoint_path = os.path.join(models_dir, "checkpoint_best.pth")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = GliomaDataset3D(split="train")
    val_dataset = GliomaDataset3D(split="val")
    
    if args.fast_dev_run:
        print("Fast development run active: limiting dataset size and epochs.")
        train_dataset.folders = train_dataset.folders[:4]
        val_dataset.folders = val_dataset.folders[:2]
        args.epochs = 2
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Compute class weights for Focal Loss
    print("Computing class weights...")
    idh_weights = compute_class_weights(train_dataset, target_idx=0).to(device)
    mgmt_weights = compute_class_weights(train_dataset, target_idx=1).to(device)
    onep19q_weights = compute_class_weights(train_dataset, target_idx=2).to(device)
    
    print(f"IDH Weights: {idh_weights.cpu().numpy()}")
    print(f"MGMT Weights: {mgmt_weights.cpu().numpy()}")
    print(f"1p19q Weights: {onep19q_weights.cpu().numpy()}")
    
    # Instantiate ResNet3D
    model = resnet50_3d().to(device)
    
    # Set up losses and optimizer
    criterion_idh = WeightedFocalLoss(alpha=idh_weights, gamma=2.0)
    criterion_mgmt = WeightedFocalLoss(alpha=mgmt_weights, gamma=2.0)
    criterion_1p19q = WeightedFocalLoss(alpha=onep19q_weights, gamma=2.0)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val_f1 = -1.0
    
    print("\n=== Start Training ===")
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()
        
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            idh_true, mgmt_true, onep19q_true = [t.to(device) for t in targets]
            
            optimizer.zero_grad()
            
            idh_out, mgmt_out, onep19q_out = model(inputs)
            
            loss_idh = criterion_idh(idh_out, idh_true)
            loss_mgmt = criterion_mgmt(mgmt_out, mgmt_true)
            loss_1p19q = criterion_1p19q(onep19q_out, onep19q_true)
            
            total_loss = loss_idh + loss_mgmt + loss_1p19q
            
            if total_loss.requires_grad:
                total_loss.backward()
                optimizer.step()
                epoch_loss += total_loss.item() * inputs.size(0)
                
        scheduler.step()
        
        epoch_loss /= len(train_dataset)
        val_metrics = evaluate(model, val_loader, device)
        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch}/{args.epochs} [{elapsed:.1f}s] - Train Loss: {epoch_loss:.4f} | "
              f"Val IDH F1: {val_metrics['idh_f1']:.4f} | "
              f"Val MGMT F1: {val_metrics['mgmt_f1']:.4f} | "
              f"Val 1p19q F1: {val_metrics['1p19q_f1']:.4f} | "
              f"Val Avg F1: {val_metrics['avg_f1']:.4f}")
              
        if val_metrics["avg_f1"] > best_val_f1:
            best_val_f1 = val_metrics["avg_f1"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f" => Saved new best model checkpoint (Val Avg F1: {best_val_f1:.4f})")
            
    print(f"\nTraining completed. Best Validation Avg F1: {best_val_f1:.4f}")
    print(f"Model checkpoint saved to: {checkpoint_path}")

if __name__ == "__main__":
    main()
