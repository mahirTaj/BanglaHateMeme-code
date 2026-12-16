
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight


def set_seed(seed=42):
    """Seed python/numpy/torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Focal loss for class imbalance (Lin et al., 2017).
    `alpha` is an optional per-class weight tensor (same as CrossEntropy weight)."""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def get_class_weights(labels, num_classes=2):
    """
    Computes class weights for handling class imbalance.
    Args:
        labels: List or array of labels.
        num_classes: Number of classes (default 2 for binary).
    Returns:
        torch.FloatTensor of weights.
    """
    # Compute weights using sklearn
    # distinct classes likely passed as list of all labels
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=labels)
    
    # If some classes are missing from the batch/dataset passed, handle it (though usually passed full dataset labels)
    # We map weights to indices 0..num_classes-1
    weight_tensor = torch.ones(num_classes)
    for cls, w in zip(classes, weights):
        if cls < num_classes:
            weight_tensor[cls] = w
            
    return weight_tensor.float()

def compute_metrics(y_true, y_pred, task_name="Task"):
    """
    Computes classification metrics.
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        task_name: Name of the task (e.g. 'Hate', 'Meme').
    Returns:
        Dictionary of metrics.
    """
    print(f"\n--- {task_name} Classification Report ---")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    return {
        f"{task_name}_acc": accuracy_score(y_true, y_pred),
        f"{task_name}_f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
        f"{task_name}_precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
        f"{task_name}_recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
    }

def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix', save_path=None):
    """
    Plots and saves a confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_roc_curve(y_true, y_probs, title='ROC Curve', save_path=None):
    """
    Plots and saves an ROC curve.
    """
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path)
    plt.close()
    return roc_auc
