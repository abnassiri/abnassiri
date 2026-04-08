"""
Domain-Adaptive Transfer Learning for IoT Anomaly Detection
===========================================================
Implements DANN (Domain Adversarial Neural Networks) to transfer knowledge
from TON_IoT (source domain) to EDGE-IIoT (target domain).

Architecture:
  - Feature Extractor (shared backbone)
  - Task Classifier (anomaly detection head)
  - Domain Discriminator (adversarial head with gradient reversal)

Training Strategy:
  - Phase 1: Source-only supervised training
  - Phase 2: Adversarial domain adaptation (DANN)
  - Phase 3: Few-shot fine-tuning on target domain

Evaluation:
  - ROC-AUC, F1, Precision-Recall per domain
  - Attack-specific transfer rates
  - Domain confusion matrix
  - t-SNE visualization of feature alignment

Deployment:
  - Dynamic quantization for edge devices
  - Inference latency & memory footprint
  - Batch and streaming inference modes
"""

import os
import time
import copy
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", DEVICE)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Shared feature dimension after projection
FEATURE_DIM = 128
HIDDEN_DIM = 256
N_CLASSES = 2          # Binary: normal (0) vs attack (1)
BATCH_SIZE = 256
LR = 1e-3
EPOCHS_PRETRAIN = 20   # Phase 1: source-only
EPOCHS_ADAPT = 30      # Phase 2: DANN adversarial
EPOCHS_FINETUNE = 10   # Phase 3: few-shot fine-tune
FEW_SHOT_SAMPLES = 50  # Labeled target samples for fine-tuning
LAMBDA_DOMAIN = 0.3    # Adversarial domain loss weight
ALPHA_GRL = 1.0        # Gradient reversal scaling

# ─────────────────────────────────────────────────────────────────────────────
# Section 1 – Data Loading & Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

TON_IOT_ATTACKS = [
    "Normal", "Backdoor", "DDoS", "DoS", "Injection",
    "MITM", "Password", "Ransomware", "Scanning", "XSS",
]

EDGE_IIOT_ATTACKS = [
    "Normal", "DDoS_HTTP", "DDoS_ICMP", "DDoS_TCP", "DDoS_UDP",
    "Fingerprinting", "MITM", "Port_Scanning", "Ransomware",
    "SQL_Injection", "Uploading", "Vulnerability_Scanner", "XSS",
]

# Feature groups common across both datasets (after alignment)
N_FEATURES_SOURCE = 40   # TON_IoT feature count after preprocessing
N_FEATURES_TARGET = 40   # EDGE-IIoT projected to same dim


def _generate_synthetic_ton_iot(n_samples: int = 8000) -> pd.DataFrame:
    """
    Generate synthetic TON_IoT-like data when the real dataset is unavailable.
    Mirrors TON_IoT statistical properties: network + device telemetry features.
    """
    rng = np.random.default_rng(SEED)
    n_attacks = len(TON_IOT_ATTACKS)
    labels = rng.integers(0, n_attacks, size=n_samples)
    attack_names = [TON_IOT_ATTACKS[i] for i in labels]
    binary_labels = (labels > 0).astype(int)

    # Network features
    features = {
        "duration":        rng.exponential(0.5, n_samples),
        "proto":           rng.choice([6, 17, 1], n_samples),
        "src_bytes":       rng.lognormal(7, 2, n_samples),
        "dst_bytes":       rng.lognormal(6, 2, n_samples),
        "src_pkts":        rng.lognormal(3, 1.5, n_samples),
        "dst_pkts":        rng.lognormal(3, 1.5, n_samples),
        "src_ip_bytes":    rng.lognormal(8, 2, n_samples),
        "dst_ip_bytes":    rng.lognormal(7, 2, n_samples),
        "missed_bytes":    rng.exponential(50, n_samples),
        "src_port":        rng.integers(1024, 65535, n_samples).astype(float),
        "dst_port":        rng.choice([80, 443, 22, 21, 8080, 53], n_samples).astype(float),
        "conn_state":      rng.choice([0, 1, 2, 3], n_samples).astype(float),
        "service":         rng.choice([0, 1, 2, 3, 4], n_samples).astype(float),
    }
    # Device/sensor telemetry
    for i in range(1, 8):
        features[f"sensor_{i}"] = rng.normal(
            loc=binary_labels * rng.uniform(1, 3, n_samples),
            scale=0.5 + 0.5 * binary_labels,
        )
    # Statistical flow features
    for feat in ["mean", "stddev", "sum"]:
        for side in ["src", "dst"]:
            features[f"{side}_{feat}"] = rng.lognormal(5, 2, n_samples)

    # Additional features to reach N_FEATURES_SOURCE
    while len(features) < N_FEATURES_SOURCE:
        k = len(features)
        features[f"feat_{k}"] = rng.normal(size=n_samples)

    df = pd.DataFrame(features)
    df["attack_type"] = attack_names
    df["label"] = binary_labels
    return df


def _generate_synthetic_edge_iiot(n_samples: int = 6000) -> pd.DataFrame:
    """
    Generate synthetic EDGE-IIoT-like data.
    Mirrors EDGE-IIoT properties: industrial IoT + Modbus/DNP3 + network.
    Introduces realistic distribution shift relative to TON_IoT.
    """
    rng = np.random.default_rng(SEED + 1)
    n_attacks = len(EDGE_IIOT_ATTACKS)
    labels = rng.integers(0, n_attacks, size=n_samples)
    attack_names = [EDGE_IIOT_ATTACKS[i] for i in labels]
    binary_labels = (labels > 0).astype(int)

    # Domain-shifted network features (different mean/std → domain shift)
    features = {
        "duration":        rng.exponential(0.8, n_samples),          # shift: slower
        "proto":           rng.choice([6, 17, 1, 132], n_samples),   # shift: SCTP added
        "src_bytes":       rng.lognormal(6, 2.5, n_samples),
        "dst_bytes":       rng.lognormal(5, 2.5, n_samples),
        "src_pkts":        rng.lognormal(2.5, 1.8, n_samples),
        "dst_pkts":        rng.lognormal(2.5, 1.8, n_samples),
        "src_ip_bytes":    rng.lognormal(7, 2.5, n_samples),
        "dst_ip_bytes":    rng.lognormal(6, 2.5, n_samples),
        "missed_bytes":    rng.exponential(80, n_samples),
        "src_port":        rng.integers(1024, 65535, n_samples).astype(float),
        "dst_port":        rng.choice([502, 20000, 47808, 102, 4840], n_samples).astype(float),
        "conn_state":      rng.choice([0, 1, 2, 3], n_samples).astype(float),
        "service":         rng.choice([0, 1, 2, 3, 4, 5], n_samples).astype(float),
    }
    # ICS/SCADA device sensors (similar value range to TON_IoT but with distribution shift)
    for i in range(1, 8):
        features[f"sensor_{i}"] = rng.normal(
            loc=0.5 + binary_labels * rng.uniform(1.5, 3.5, n_samples),
            scale=0.7 + 0.5 * binary_labels,
        )
    for feat in ["mean", "stddev", "sum"]:
        for side in ["src", "dst"]:
            features[f"{side}_{feat}"] = rng.lognormal(4, 2.5, n_samples)

    while len(features) < N_FEATURES_TARGET:
        k = len(features)
        features[f"feat_{k}"] = rng.normal(size=n_samples)

    df = pd.DataFrame(features)
    df["attack_type"] = attack_names
    df["label"] = binary_labels
    return df


def load_ton_iot(path: str | None = None) -> pd.DataFrame:
    """Load TON_IoT CSV or fall back to synthetic data."""
    if path and Path(path).exists():
        logger.info("Loading TON_IoT from %s", path)
        df = pd.read_csv(path, low_memory=False)
    else:
        logger.info("TON_IoT dataset not found – generating synthetic data")
        df = _generate_synthetic_ton_iot()
    return df


def load_edge_iiot(path: str | None = None) -> pd.DataFrame:
    """Load EDGE-IIoT CSV or fall back to synthetic data."""
    if path and Path(path).exists():
        logger.info("Loading EDGE-IIoT from %s", path)
        df = pd.read_csv(path, low_memory=False)
    else:
        logger.info("EDGE-IIoT dataset not found – generating synthetic data")
        df = _generate_synthetic_edge_iiot()
    return df


def preprocess(df: pd.DataFrame, scaler: StandardScaler | None = None,
               feature_cols: list | None = None) -> tuple:
    """
    Clean, scale, and extract feature matrix X and binary label y.
    Returns (X, y, scaler, feature_cols, attack_type_series).
    """
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Identify numeric feature columns
    if feature_cols is None:
        exclude = {"label", "attack_type", "type", "Attack_type",
                   "Attack_label", "binary_label"}
        feature_cols = [c for c in df.columns
                        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
        # Trim / pad to N_FEATURES_SOURCE
        feature_cols = feature_cols[:N_FEATURES_SOURCE]
        while len(feature_cols) < N_FEATURES_SOURCE:
            col = f"_pad_{len(feature_cols)}"
            df[col] = 0.0
            feature_cols.append(col)
    else:
        # When feature_cols is provided (e.g., from source domain), add missing columns
        # as zeros so target data aligns to the same feature space as source data.
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0.0

    # Fill missing values with column median
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

    X = df[feature_cols].values.astype(np.float32)

    # Infer binary label
    if "label" in df.columns:
        y = df["label"].values.astype(np.int64)
    elif "Attack_label" in df.columns:
        y = (df["Attack_label"].str.lower() != "normal").astype(np.int64).values
    elif "type" in df.columns:
        y = (df["type"].str.lower() != "normal").astype(np.int64).values
    else:
        y = np.zeros(len(df), dtype=np.int64)

    attack_type = df.get("attack_type", pd.Series(["Unknown"] * len(df)))

    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, scaler, feature_cols, attack_type


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 – Dataset & DataLoader Utilities
# ─────────────────────────────────────────────────────────────────────────────

class IoTDataset(Dataset):
    """PyTorch dataset wrapper for IoT feature matrices."""

    def __init__(self, X: np.ndarray, y: np.ndarray, domain: int = 0):
        """
        Args:
            X: feature matrix (n_samples, n_features)
            y: binary labels (n_samples,)
            domain: 0 = source (TON_IoT), 1 = target (EDGE-IIoT)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.domain = torch.tensor([domain] * len(y), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.domain[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 – Neural Network Architecture
# ─────────────────────────────────────────────────────────────────────────────

class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer (Ganin et al., 2016).
    Forward pass: identity.
    Backward pass: multiply gradient by -lambda.
    """

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        alpha = ctx.alpha
        return -alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)

    def set_alpha(self, alpha: float):
        self.alpha = alpha


class FeatureExtractor(nn.Module):
    """
    Shared backbone: MLP with batch normalisation and dropout.
    Maps raw IoT features → domain-invariant representation.
    """

    def __init__(self, input_dim: int = N_FEATURES_SOURCE,
                 hidden_dim: int = HIDDEN_DIM,
                 output_dim: int = FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TaskClassifier(nn.Module):
    """Anomaly detection head: normal vs. attack."""

    def __init__(self, input_dim: int = FEATURE_DIM, n_classes: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class DomainDiscriminator(nn.Module):
    """
    Adversarial domain classifier.
    Receives GRL-reversed features and tries to distinguish source vs. target.
    """

    def __init__(self, input_dim: int = FEATURE_DIM, alpha: float = ALPHA_GRL):
        super().__init__()
        self.grl = GradientReversalLayer(alpha)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),   # binary: source vs. target
        )

    def forward(self, x):
        return self.net(self.grl(x))


class DomainAdaptiveNet(nn.Module):
    """
    Full DANN model:
      - feature_extractor  → shared backbone
      - task_classifier    → anomaly detection
      - domain_discriminator → adversarial domain confusion
    """

    def __init__(self, input_dim: int = N_FEATURES_SOURCE,
                 hidden_dim: int = HIDDEN_DIM,
                 feature_dim: int = FEATURE_DIM,
                 n_classes: int = N_CLASSES,
                 alpha: float = ALPHA_GRL):
        super().__init__()
        self.feature_extractor = FeatureExtractor(input_dim, hidden_dim, feature_dim)
        self.task_classifier = TaskClassifier(feature_dim, n_classes)
        self.domain_discriminator = DomainDiscriminator(feature_dim, alpha)

    def forward(self, x, return_domain: bool = True):
        features = self.feature_extractor(x)
        task_out = self.task_classifier(features)
        if return_domain:
            domain_out = self.domain_discriminator(features)
            return task_out, domain_out, features
        return task_out, features

    def set_grl_alpha(self, alpha: float):
        self.domain_discriminator.grl.set_alpha(alpha)


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 – Training
# ─────────────────────────────────────────────────────────────────────────────

def _schedule_alpha(epoch: int, max_epochs: int) -> float:
    """
    Linearly increase GRL alpha from 0 → ALPHA_GRL over training.
    Avoids destabilising early training.
    """
    progress = epoch / max(max_epochs - 1, 1)
    return float(ALPHA_GRL * (2.0 / (1.0 + np.exp(-10 * progress)) - 1.0))


def train_source_only(model: DomainAdaptiveNet,
                      src_loader: DataLoader,
                      epochs: int = EPOCHS_PRETRAIN) -> list:
    """Phase 1: Supervised training on source domain only."""
    logger.info("=== Phase 1: Source-Only Pre-training (%d epochs) ===", epochs)
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0

        for X, y, _ in src_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            task_out, _ = model(X, return_domain=False)
            loss = criterion(task_out, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(y)
            correct += (task_out.argmax(1) == y).sum().item()
            total += len(y)

        scheduler.step()
        acc = correct / total
        avg_loss = epoch_loss / total
        history.append({"epoch": epoch, "loss": avg_loss, "acc": acc, "phase": "pretrain"})
        if epoch % 5 == 0 or epoch == 1:
            logger.info("  [Pretrain] Epoch %d/%d  loss=%.4f  acc=%.4f", epoch, epochs, avg_loss, acc)

    return history


def train_dann(model: DomainAdaptiveNet,
               src_loader: DataLoader,
               tgt_loader: DataLoader,
               epochs: int = EPOCHS_ADAPT) -> list:
    """
    Phase 2: Domain Adversarial Neural Network training.
    Minimises task loss + maximises domain confusion simultaneously.
    """
    logger.info("=== Phase 2: DANN Adversarial Adaptation (%d epochs) ===", epochs)
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR * 0.5, weight_decay=1e-4)
    task_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()
    history = []

    # Cycle through target loader independently
    tgt_iter = iter(tgt_loader)

    for epoch in range(1, epochs + 1):
        alpha = _schedule_alpha(epoch, epochs)
        model.set_grl_alpha(alpha)
        model.train()

        epoch_task_loss = epoch_domain_loss = 0.0
        correct_task = correct_domain = total = epoch_domain_samples = 0

        for X_src, y_src, d_src in src_loader:
            # Get a target batch (cycle if exhausted)
            try:
                X_tgt, _, d_tgt = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader)
                X_tgt, _, d_tgt = next(tgt_iter)

            X_src, y_src = X_src.to(DEVICE), y_src.to(DEVICE)
            X_tgt = X_tgt.to(DEVICE)
            d_src = d_src.to(DEVICE)
            d_tgt = d_tgt.to(DEVICE)

            # Forward source
            task_out, domain_out_src, _ = model(X_src)
            # Forward target (no task label)
            _, domain_out_tgt, _ = model(X_tgt)

            # Task loss (source only)
            L_task = task_criterion(task_out, y_src)

            # Domain loss (source + target)
            domain_logits = torch.cat([domain_out_src, domain_out_tgt], dim=0)
            domain_labels = torch.cat([d_src, d_tgt], dim=0)
            L_domain = domain_criterion(domain_logits, domain_labels)

            loss = L_task + LAMBDA_DOMAIN * L_domain
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = len(y_src)
            epoch_task_loss += L_task.item() * batch_size
            epoch_domain_loss += L_domain.item() * batch_size
            correct_task += (task_out.argmax(1) == y_src).sum().item()
            # Domain confusion: want ~50% → measure how confused the discriminator is
            # Use actual combined batch size (src + tgt may differ)
            correct_domain += (domain_logits.argmax(1) == domain_labels).sum().item()
            epoch_domain_samples += len(domain_labels)
            total += batch_size

        acc_task = correct_task / total
        acc_domain = correct_domain / epoch_domain_samples if epoch_domain_samples > 0 else 0.0
        avg_tloss = epoch_task_loss / total
        avg_dloss = epoch_domain_loss / total

        history.append({
            "epoch": epoch, "task_loss": avg_tloss, "domain_loss": avg_dloss,
            "task_acc": acc_task, "domain_acc": acc_domain,
            "alpha": alpha, "phase": "dann",
        })
        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                "  [DANN] Epoch %d/%d  task_loss=%.4f  domain_loss=%.4f  "
                "task_acc=%.4f  domain_acc=%.4f  alpha=%.3f",
                epoch, epochs, avg_tloss, avg_dloss, acc_task, acc_domain, alpha,
            )

    return history


def finetune_few_shot(model: DomainAdaptiveNet,
                      tgt_few_shot_loader: DataLoader,
                      epochs: int = EPOCHS_FINETUNE) -> list:
    """
    Phase 3: Few-shot fine-tuning.
    Freezes feature extractor; only updates task classifier on small labeled
    target set.
    """
    logger.info("=== Phase 3: Few-Shot Fine-Tuning (%d epochs, %d samples) ===",
                epochs, FEW_SHOT_SAMPLES)
    model.to(DEVICE)

    if len(tgt_few_shot_loader.dataset) == 0:
        logger.warning("Few-shot loader is empty – skipping fine-tuning phase.")
        return []

    # Freeze backbone; train classifier only
    for param in model.feature_extractor.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR * 0.1,
    )
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, correct, total = 0.0, 0, 0

        for X, y, _ in tgt_few_shot_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            task_out, _ = model(X, return_domain=False)
            loss = criterion(task_out, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(y)
            correct += (task_out.argmax(1) == y).sum().item()
            total += len(y)

        acc = correct / total
        avg_loss = epoch_loss / total
        history.append({"epoch": epoch, "loss": avg_loss, "acc": acc, "phase": "finetune"})
        logger.info("  [FT] Epoch %d/%d  loss=%.4f  acc=%.4f", epoch, epochs, avg_loss, acc)

    # Unfreeze for future use
    for param in model.feature_extractor.parameters():
        param.requires_grad = True

    return history


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 – Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: DomainAdaptiveNet, loader: DataLoader,
             split_name: str = "Test") -> dict:
    """Compute binary classification metrics on a data loader."""
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    for X, y, _ in loader:
        X = X.to(DEVICE)
        task_out, _ = model(X, return_domain=False)
        probs = F.softmax(task_out, dim=1)[:, 1].cpu().numpy()
        preds = task_out.argmax(1).cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(y.numpy())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    n_unique = len(np.unique(all_labels))
    auc = roc_auc_score(all_labels, all_probs) if n_unique > 1 else 0.5
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    ap = average_precision_score(all_labels, all_probs) if n_unique > 1 else 0.0
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=["Normal", "Attack"],
                                   zero_division=0)

    metrics = {
        "split": split_name,
        "roc_auc": auc,
        "f1": f1,
        "average_precision": ap,
        "confusion_matrix": cm,
        "report": report,
        "probs": all_probs,
        "preds": all_preds,
        "labels": all_labels,
    }
    logger.info(
        "  [%s] ROC-AUC=%.4f  F1=%.4f  AP=%.4f", split_name, auc, f1, ap
    )
    logger.info("\n%s", report)
    return metrics


@torch.no_grad()
def attack_transfer_rates(model: DomainAdaptiveNet,
                          X_tgt: np.ndarray,
                          y_tgt: np.ndarray,
                          attack_types: pd.Series) -> pd.DataFrame:
    """Per-attack-type detection rate on target domain."""
    model.eval()
    X_t = torch.tensor(X_tgt, dtype=torch.float32).to(DEVICE)
    task_out, _ = model(X_t, return_domain=False)
    preds = task_out.argmax(1).cpu().numpy()

    results = []
    for atk in attack_types.unique():
        mask = (attack_types == atk).values
        if mask.sum() == 0:
            continue
        detection_rate = (preds[mask] == y_tgt[mask]).mean()
        results.append({"attack_type": atk, "detection_rate": detection_rate,
                        "n_samples": int(mask.sum())})
    return pd.DataFrame(results).sort_values("detection_rate", ascending=False)


@torch.no_grad()
def domain_confusion_analysis(model: DomainAdaptiveNet,
                               src_loader: DataLoader,
                               tgt_loader: DataLoader) -> dict:
    """
    Measure how well the domain discriminator distinguishes source vs. target.
    High confusion (acc ≈ 0.5) indicates good domain adaptation.
    """
    model.eval()
    all_domain_preds, all_domain_labels = [], []

    for loader in (src_loader, tgt_loader):
        for X, _, d in loader:
            X = X.to(DEVICE)
            _, domain_out, _ = model(X)
            domain_preds = domain_out.argmax(1).cpu().numpy()
            all_domain_preds.extend(domain_preds)
            all_domain_labels.extend(d.numpy())

    all_domain_preds = np.array(all_domain_preds)
    all_domain_labels = np.array(all_domain_labels)
    domain_acc = (all_domain_preds == all_domain_labels).mean()
    domain_cm = confusion_matrix(all_domain_labels, all_domain_preds)

    # Domain confusion score: 1 − |acc − 0.5| / 0.5  (1 = perfectly confused)
    confusion_score = 1.0 - abs(domain_acc - 0.5) / 0.5
    logger.info(
        "  Domain discriminator acc=%.4f  confusion_score=%.4f",
        domain_acc, confusion_score,
    )
    return {
        "domain_acc": domain_acc,
        "confusion_score": confusion_score,
        "confusion_matrix": domain_cm,
    }


@torch.no_grad()
def extract_features(model: DomainAdaptiveNet, loader: DataLoader) -> tuple:
    """Extract penultimate features for t-SNE visualisation."""
    model.eval()
    all_feats, all_labels, all_domains = [], [], []

    for X, y, d in loader:
        X = X.to(DEVICE)
        _, feats = model(X, return_domain=False)
        all_feats.append(feats.cpu().numpy())
        all_labels.append(y.numpy())
        all_domains.append(d.numpy())

    return (
        np.concatenate(all_feats),
        np.concatenate(all_labels),
        np.concatenate(all_domains),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Section 6 – Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(pretrain_history: list,
                          dann_history: list,
                          finetune_history: list):
    """Plot loss / accuracy curves for all three training phases."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Phase 1
    ep = [h["epoch"] for h in pretrain_history]
    axes[0].plot(ep, [h["loss"] for h in pretrain_history], label="Loss")
    axes[0].plot(ep, [h["acc"] for h in pretrain_history], label="Acc")
    axes[0].set_title("Phase 1: Source-Only Pre-training")
    axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True)

    # Phase 2
    ep2 = [h["epoch"] for h in dann_history]
    axes[1].plot(ep2, [h["task_loss"] for h in dann_history], label="Task Loss")
    axes[1].plot(ep2, [h["domain_loss"] for h in dann_history], label="Domain Loss")
    axes[1].plot(ep2, [h["task_acc"] for h in dann_history], label="Task Acc", linestyle="--")
    axes[1].set_title("Phase 2: DANN Adversarial Training")
    axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(True)

    # Phase 3
    ep3 = [h["epoch"] for h in finetune_history]
    axes[2].plot(ep3, [h["loss"] for h in finetune_history], label="Loss")
    axes[2].plot(ep3, [h["acc"] for h in finetune_history], label="Acc")
    axes[2].set_title("Phase 3: Few-Shot Fine-Tuning")
    axes[2].set_xlabel("Epoch"); axes[2].legend(); axes[2].grid(True)

    plt.tight_layout()
    out = OUTPUT_DIR / "training_history.png"
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved training history → %s", out)


def plot_roc_curves(metrics_dict: dict):
    """Overlay ROC curves for multiple evaluation splits."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")

    for name, m in metrics_dict.items():
        if m is None:
            continue
        fpr, tpr, _ = roc_curve(m["labels"], m["probs"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={m['roc_auc']:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves – Cross-Domain Evaluation")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    out = OUTPUT_DIR / "roc_curves.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved ROC curves → %s", out)


def plot_tsne(model: DomainAdaptiveNet,
              src_loader: DataLoader,
              tgt_loader: DataLoader,
              title: str = "Feature Space"):
    """t-SNE of feature space coloured by domain and by label."""
    # Limit samples for speed
    def _limit_loader(loader, n=500):
        Xs, ys, ds = [], [], []
        for X, y, d in loader:
            Xs.append(X); ys.append(y); ds.append(d)
            if sum(len(x) for x in Xs) >= n:
                break
        return (torch.cat(Xs)[:n].to(DEVICE),
                torch.cat(ys)[:n].numpy(),
                torch.cat(ds)[:n].numpy())

    Xs, ys_s, ds_s = _limit_loader(src_loader)
    Xt, yt_t, dt_t = _limit_loader(tgt_loader)

    with torch.no_grad():
        model.eval()
        _, fs = model(Xs, return_domain=False)
        _, ft = model(Xt, return_domain=False)

    feats = torch.cat([fs, ft]).cpu().numpy()
    labels = np.concatenate([ys_s, yt_t])
    domains = np.concatenate([ds_s, dt_t])

    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30)
    Z = tsne.fit_transform(feats)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title)

    # Colour by domain
    for d_val, d_name, marker in [(0, "TON_IoT (src)", "o"), (1, "EDGE-IIoT (tgt)", "^")]:
        mask = domains == d_val
        axes[0].scatter(Z[mask, 0], Z[mask, 1], s=10, alpha=0.5,
                        label=d_name, marker=marker)
    axes[0].set_title("By Domain"); axes[0].legend(); axes[0].axis("off")

    # Colour by class label
    for lbl, lname, color in [(0, "Normal", "steelblue"), (1, "Attack", "tomato")]:
        mask = labels == lbl
        axes[1].scatter(Z[mask, 0], Z[mask, 1], s=10, alpha=0.5,
                        label=lname, color=color)
    axes[1].set_title("By Label (Normal / Attack)"); axes[1].legend(); axes[1].axis("off")

    plt.tight_layout()
    safe_title = title.replace(" ", "_").replace("/", "_")
    out = OUTPUT_DIR / f"tsne_{safe_title}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved t-SNE → %s", out)


def plot_attack_transfer(df: pd.DataFrame, title: str = "Attack Transfer Rates"):
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["tomato" if r < 0.7 else "steelblue" for r in df["detection_rate"]]
    ax.barh(df["attack_type"], df["detection_rate"], color=colors)
    ax.axvline(0.7, color="gray", linestyle="--", alpha=0.7, label="0.7 threshold")
    ax.set_xlabel("Detection Rate"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.legend(); plt.tight_layout()
    safe_title = title.replace(" ", "_")
    out = OUTPUT_DIR / f"attack_transfer_{safe_title}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved attack transfer plot → %s", out)


def plot_confusion_matrices(metrics_src: dict, metrics_tgt: dict):
    """Side-by-side confusion matrices for source and target."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metrics, title in zip(
        axes,
        [metrics_src, metrics_tgt],
        ["Source Domain (TON_IoT)", "Target Domain (EDGE-IIoT)"],
    ):
        if metrics is None:
            ax.axis("off"); continue
        cm = metrics["confusion_matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(title)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        tick_marks = np.arange(2)
        ax.set_xticks(tick_marks); ax.set_yticks(tick_marks)
        ax.set_xticklabels(["Normal", "Attack"])
        ax.set_yticklabels(["Normal", "Attack"])
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    out = OUTPUT_DIR / "confusion_matrices.png"
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("Saved confusion matrices → %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Section 7 – Edge Deployment & Quantization
# ─────────────────────────────────────────────────────────────────────────────

def quantize_model(model: DomainAdaptiveNet) -> nn.Module:
    """Apply dynamic quantization (CPU int8) for edge deployment."""
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.eval()
    quantized = torch.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear},
        dtype=torch.qint8,
    )
    return quantized


def measure_model_size(model: nn.Module) -> float:
    """
    Return model size in MB.
    Works for both regular and quantized models by writing to a temp buffer.
    """
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 ** 2)


def measure_inference_latency(model: nn.Module, input_dim: int = N_FEATURES_SOURCE,
                               n_runs: int = 100, batch_size: int = 1) -> float:
    """Average inference latency in milliseconds."""
    model.eval()
    dummy = torch.randn(batch_size, input_dim)
    # Warm-up
    for _ in range(10):
        with torch.no_grad():
            _ = model.feature_extractor(dummy)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model.feature_extractor(dummy)
    elapsed_ms = (time.perf_counter() - start) / n_runs * 1000
    return elapsed_ms


def streaming_inference(model: nn.Module, stream: list,
                        window_size: int = 128, stride: int = 32) -> list:
    """
    Simulate streaming inference with a sliding window buffer.
    Returns list of (anomaly_prob, prediction) tuples.
    """
    model.eval()
    buffer = []
    results = []
    samples_since_last_inference = 0

    for sample in stream:
        buffer.append(sample)
        samples_since_last_inference += 1
        if len(buffer) > window_size:
            buffer = buffer[-window_size:]    # keep last window_size samples

        if len(buffer) == window_size and samples_since_last_inference >= stride:
            samples_since_last_inference = 0
            X = torch.tensor(np.array(buffer), dtype=torch.float32).unsqueeze(0)
            # Flatten window into single feature vector (mean pooling)
            X_flat = X.mean(dim=1)
            with torch.no_grad():
                task_out, _ = model(X_flat, return_domain=False)
                prob = F.softmax(task_out, dim=1)[0, 1].item()
                pred = int(task_out.argmax(1).item())
            results.append({"prob": prob, "pred": pred})

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Section 8 – Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main(ton_iot_path: str | None = None,
         edge_iiot_path: str | None = None):
    """
    End-to-end domain-adaptive transfer learning pipeline.

    Args:
        ton_iot_path:   Path to TON_IoT CSV (None → synthetic)
        edge_iiot_path: Path to EDGE-IIoT CSV (None → synthetic)
    """
    logger.info("=" * 70)
    logger.info("Domain-Adaptive Transfer Learning: TON_IoT → EDGE-IIoT")
    logger.info("=" * 70)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    df_src = load_ton_iot(ton_iot_path)
    df_tgt = load_edge_iiot(edge_iiot_path)

    X_src, y_src, scaler_src, feat_cols_src, atk_src = preprocess(df_src)
    X_tgt, y_tgt, _,         feat_cols_tgt, atk_tgt = preprocess(df_tgt, scaler=scaler_src,
                                                                   feature_cols=feat_cols_src)

    logger.info("Source (TON_IoT):  %d samples, %d features, %.1f%% attacks",
                len(X_src), X_src.shape[1], 100 * y_src.mean())
    logger.info("Target (EDGE-IIoT): %d samples, %d features, %.1f%% attacks",
                len(X_tgt), X_tgt.shape[1], 100 * y_tgt.mean())

    # ── 2. Build datasets & loaders ───────────────────────────────────────────
    src_dataset = IoTDataset(X_src, y_src, domain=0)
    tgt_dataset = IoTDataset(X_tgt, y_tgt, domain=1)

    # Source split
    n_val_src = max(int(0.15 * len(src_dataset)), 1)
    n_train_src = len(src_dataset) - n_val_src
    src_train_ds, src_val_ds = random_split(
        src_dataset, [n_train_src, n_val_src],
        generator=torch.Generator().manual_seed(SEED),
    )

    # Target split: few-shot (train) + evaluation (test)
    n_few = min(FEW_SHOT_SAMPLES, len(tgt_dataset) - 1)
    n_test_tgt = len(tgt_dataset) - n_few
    tgt_few_ds, tgt_test_ds = random_split(
        tgt_dataset, [n_few, n_test_tgt],
        generator=torch.Generator().manual_seed(SEED),
    )

    src_train_loader = DataLoader(src_train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    src_val_loader   = DataLoader(src_val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    tgt_loader       = DataLoader(tgt_dataset,  batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    tgt_few_loader   = DataLoader(tgt_few_ds,   batch_size=min(32, n_few), shuffle=True)
    tgt_test_loader  = DataLoader(tgt_test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # ── 3. Build model ────────────────────────────────────────────────────────
    model = DomainAdaptiveNet(
        input_dim=N_FEATURES_SOURCE,
        hidden_dim=HIDDEN_DIM,
        feature_dim=FEATURE_DIM,
        n_classes=N_CLASSES,
        alpha=ALPHA_GRL,
    ).to(DEVICE)
    logger.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))

    # ── 4. Phase 1 – t-SNE before adaptation ──────────────────────────────────
    logger.info("\n[Visualisation] t-SNE before domain adaptation …")
    plot_tsne(model, src_train_loader, tgt_loader, title="Before_Adaptation")

    # ── 5. Phase 1 – Source-only pre-training ─────────────────────────────────
    pretrain_history = train_source_only(model, src_train_loader, EPOCHS_PRETRAIN)

    logger.info("\n[Eval] Source validation after pre-training:")
    metrics_src_pretrain = evaluate(model, src_val_loader, "Source-Val (Pretrain)")

    logger.info("\n[Eval] Zero-shot transfer to EDGE-IIoT:")
    metrics_tgt_zeroshot = evaluate(model, tgt_test_loader, "Target-Test (Zero-Shot)")

    # ── 6. Phase 2 – DANN adversarial training ────────────────────────────────
    dann_history = train_dann(model, src_train_loader, tgt_loader, EPOCHS_ADAPT)

    logger.info("\n[Eval] Source after DANN:")
    metrics_src_dann = evaluate(model, src_val_loader, "Source-Val (DANN)")

    logger.info("\n[Eval] Target after DANN:")
    metrics_tgt_dann = evaluate(model, tgt_test_loader, "Target-Test (DANN)")

    logger.info("\n[t-SNE] After domain adaptation …")
    plot_tsne(model, src_train_loader, tgt_loader, title="After_DANN")

    # ── 7. Phase 3 – Few-shot fine-tuning ─────────────────────────────────────
    model_before_ft = copy.deepcopy(model)
    finetune_history = finetune_few_shot(model, tgt_few_loader, EPOCHS_FINETUNE)

    logger.info("\n[Eval] Target after Few-Shot Fine-Tuning:")
    metrics_tgt_ft = evaluate(model, tgt_test_loader, "Target-Test (Fine-Tuned)")

    # ── 8. Attack-specific transfer rates ────────────────────────────────────
    logger.info("\n[Analysis] Per-attack transfer rates on EDGE-IIoT …")
    transfer_df = attack_transfer_rates(model, X_tgt, y_tgt, atk_tgt)
    logger.info("\n%s", transfer_df.to_string(index=False))
    transfer_df.to_csv(OUTPUT_DIR / "attack_transfer_rates.csv", index=False)

    # ── 9. Domain confusion analysis ──────────────────────────────────────────
    logger.info("\n[Analysis] Domain confusion (lower discriminator acc = better) …")
    domain_conf = domain_confusion_analysis(model, src_train_loader, tgt_loader)

    # ── 10. Plots ─────────────────────────────────────────────────────────────
    plot_training_history(pretrain_history, dann_history, finetune_history)
    plot_roc_curves({
        "Src-Pretrain":     metrics_src_pretrain,
        "Tgt-ZeroShot":     metrics_tgt_zeroshot,
        "Src-DANN":         metrics_src_dann,
        "Tgt-DANN":         metrics_tgt_dann,
        "Tgt-FineTuned":    metrics_tgt_ft,
    })
    plot_confusion_matrices(metrics_src_dann, metrics_tgt_ft)
    plot_attack_transfer(transfer_df, title="Attack_Transfer_After_FineTuning")

    # ── 11. Edge deployment ───────────────────────────────────────────────────
    logger.info("\n[Deployment] Quantizing model for edge deployment …")
    quantized_model = quantize_model(model)

    orig_size   = measure_model_size(model.cpu())
    quant_size  = measure_model_size(quantized_model)
    orig_lat    = measure_inference_latency(model)
    quant_lat   = measure_inference_latency(quantized_model)

    logger.info("  Original model  : %.2f MB | %.3f ms/inference", orig_size, orig_lat)
    logger.info("  Quantized model : %.2f MB | %.3f ms/inference", quant_size, quant_lat)
    logger.info("  Size reduction  : %.1f%%", 100 * (1 - quant_size / orig_size))
    if quant_lat > 0:
        logger.info("  Speed-up        : %.2fx", orig_lat / quant_lat)
    else:
        logger.warning("  Speed-up: quantized latency unmeasurable (too fast to time)")

    # Save models
    torch.save(model.state_dict(), OUTPUT_DIR / "dann_model.pt")
    torch.save(quantized_model.state_dict(), OUTPUT_DIR / "dann_model_quantized.pt")
    logger.info("Models saved to %s/", OUTPUT_DIR)

    # ── 12. Streaming inference demo ──────────────────────────────────────────
    logger.info("\n[Demo] Streaming inference on 256 target samples …")
    stream_samples = [X_tgt[i] for i in range(min(256, len(X_tgt)))]
    stream_results = streaming_inference(model, stream_samples, window_size=32, stride=16)
    n_alerts = sum(r["pred"] == 1 for r in stream_results)
    logger.info("  Windows processed: %d  |  Alerts triggered: %d", len(stream_results), n_alerts)

    # ── 13. Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    summary = {
        "Source ROC-AUC (DANN)":        f"{metrics_src_dann['roc_auc']:.4f}",
        "Target ROC-AUC (Zero-Shot)":   f"{metrics_tgt_zeroshot['roc_auc']:.4f}",
        "Target ROC-AUC (DANN)":        f"{metrics_tgt_dann['roc_auc']:.4f}",
        "Target ROC-AUC (Fine-Tuned)":  f"{metrics_tgt_ft['roc_auc']:.4f}",
        "Target F1 (Fine-Tuned)":       f"{metrics_tgt_ft['f1']:.4f}",
        "Domain Confusion Score":       f"{domain_conf['confusion_score']:.4f}",
        "Model Size (MB)":              f"{orig_size:.2f}",
        "Quantized Size (MB)":          f"{quant_size:.2f}",
        "Inference Latency (ms)":       f"{orig_lat:.3f}",
        "Quantized Latency (ms)":       f"{quant_lat:.3f}",
    }
    for k, v in summary.items():
        logger.info("  %-40s %s", k, v)
    logger.info("=" * 70)

    return model, quantized_model, summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Domain-Adaptive Transfer Learning: TON_IoT → EDGE-IIoT"
    )
    parser.add_argument(
        "--ton-iot", type=str, default=None,
        help="Path to TON_IoT CSV (optional; synthetic data used if omitted)",
    )
    parser.add_argument(
        "--edge-iiot", type=str, default=None,
        help="Path to EDGE-IIoT CSV (optional; synthetic data used if omitted)",
    )
    args = parser.parse_args()

    main(ton_iot_path=args.ton_iot, edge_iiot_path=args.edge_iiot)
