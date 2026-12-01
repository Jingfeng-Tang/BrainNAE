import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, confusion_matrix, accuracy_score
import copy
from optparse import OptionParser
from torch.utils.tensorboard import SummaryWriter
import os
import sys
import time
import math
import pdb
import random



class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes, smoothing=0.1, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0, reduction='mean'):
        
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: Logits (B, C)
        # targets: Class indices (B)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  

        
        
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Focal Term: (1 - pt)^gamma
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss



def calculate_metrics(gt_list, pred_list, score_list):
    
    cm = confusion_matrix(gt_list, pred_list)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
        if len(gt_list) > 0:
            tp = np.sum((gt_list == 1) & (pred_list == 1))
            tn = np.sum((gt_list == 0) & (pred_list == 0))
            fp = np.sum((gt_list == 0) & (pred_list == 1))
            fn = np.sum((gt_list == 1) & (pred_list == 0))

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(gt_list, pred_list, zero_division=0)
    acc = accuracy_score(gt_list, pred_list) * 100
    bmac = balanced_accuracy_score(gt_list, pred_list)

    try:
        auc = roc_auc_score(gt_list, score_list)
    except ValueError:
        auc = 0.0

    return {
        "BMAC": bmac,
        "Acc": acc,
        "AUC": auc,
        "Sens": sens,
        "Spec": spec,
        "F1": f1
    }



def calculate_sparsity_loss(probs, targets):
    mask_hc = (targets == 0)
    mask_bd = (targets == 1)

    loss_val = 0.0

    if mask_hc.any():
        # loss_val += torch.mean(F.relu(probs[mask_hc] - 0.01))
        mean_hc = torch.mean(probs[mask_hc])
        loss_val += F.relu(0.0 - mean_hc) + F.relu(mean_hc - 0.01)

    if mask_bd.any():
        mean_bd = torch.mean(probs[mask_bd])
        loss_val += F.relu(0.03 - mean_bd) + F.relu(mean_bd - 0.05)

    return loss_val



def exp_lr_scheduler_with_warmup(optimizer, epoch, warmup_epoch, max_epoch):
    if epoch >= 0 and epoch <= warmup_epoch:
        factor = 2.718 ** (10 * (float(epoch) / float(warmup_epoch) - 1.))
        if epoch == warmup_epoch:
            factor = 1.0
    else:
        factor = (1 - float(epoch) / max_epoch) ** 0.9

    for param_group in optimizer.param_groups:
        if 'initial_lr' not in param_group:
            param_group['initial_lr'] = param_group['lr']

        param_group['lr'] = param_group['initial_lr'] * factor

    
    return [param_group['lr'] for param_group in optimizer.param_groups]



def set_seed(seed, deterministic=True):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    deterministic = bool(deterministic)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as err:
            print(f"[Warning] Failed to enforce torch deterministic algorithms: {err}")
        print(f"--- [REPRODUCIBILITY] Seed={seed}, strict deterministic mode ON ---")
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass
        print(f"--- [REPRODUCIBILITY] Seed={seed}, strict deterministic mode OFF ---")


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)



def calculate_epoch_threshold(model, train_loader, device, text_features):
    
    model.eval()  
    sim_values = []

    
    with torch.no_grad():
        for batch_idx, data in enumerate(train_loader):
            
            if len(data) == 2:
                images, labels = data
            elif len(data) == 4:
                
                images, labels, _, _ = data
            else:
                
                images, labels = data[0], data[1]

            images = images.to(device)
            labels = labels.to(device)

            
            hc_indices = (labels == 0)

            
            if hc_indices.sum() == 0:
                continue

            
            
            
            node_features = model.backbone(images)

            
            hc_node_features = node_features[hc_indices]

            
            
            
            
            sim_map = model.get_sim_map(hc_node_features, text_features)

            
            
            batch_mean_sim = sim_map.mean().item()
            sim_values.append(batch_mean_sim)

    model.train()  

    
    if len(sim_values) > 0:
        global_threshold = np.mean(sim_values)
    else:
        
        global_threshold = 0.5
        print("Warning: No HC samples found in calculate_epoch_threshold!")

    return global_threshold
