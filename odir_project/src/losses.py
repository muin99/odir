"""
Loss functions for imbalanced multi-label classification, plus the novel
Cross-Eye Attention Symmetry (CEAS) regularizer used by BiCA-XNet.

  BCEWithLogits           - vanilla baseline.
  FocalLoss                - Lin et al. 2017 (per-class, multi-label sigmoid form).
  ClassBalancedFocalLoss    - Cui et al. 2019 "effective number of samples"
                              re-weighting applied on top of focal loss;
                              addresses the >10x imbalance between e.g. H
                              (103 pos.) and N (1140 pos.).
  AsymmetricLoss (ASL)     - Ben-Baruch et al. 2020; decouples positive/
                              negative focusing (gamma_pos, gamma_neg) and
                              adds a probability-shift margin for negatives,
                              which is particularly effective for multi-label
                              problems with many easy negatives (an ODIR
                              patient is negative for 5-7 of the 8 classes).

  ceas_regularizer(w_l2r, w_r2l) - novel auxiliary loss: penalizes asymmetry
    between the left->right and right->left cross-attention matrices. Two
    eyes of the same patient are anatomically/physiologically correlated, so
    if the model attends strongly from a left-eye region to a right-eye
    region, the reverse attention should (on average) be reciprocated. This
    is a *label-free* structural regularizer (no extra annotation needed).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - p_t) ** self.gamma * ce
        return loss.mean() if self.reduction == "mean" else loss.sum()


class ClassBalancedFocalLoss(nn.Module):
    """Cui et al. CVPR 2019, 'Class-Balanced Loss Based on Effective Number
    of Samples', applied per-class in the multi-label sigmoid setting."""

    def __init__(self, class_pos_counts, class_neg_counts, beta=0.999, gamma=2.0):
        super().__init__()
        pos_w = (1 - beta) / (1 - beta ** torch.tensor(class_pos_counts, dtype=torch.float32))
        neg_w = (1 - beta) / (1 - beta ** torch.tensor(class_neg_counts, dtype=torch.float32))
        # normalize so weights average to 1 per class (keeps loss scale stable)
        pos_w = pos_w / pos_w.mean()
        neg_w = neg_w / neg_w.mean()
        self.register_buffer_ = None
        self.pos_w = pos_w
        self.neg_w = neg_w
        self.gamma = gamma

    def to(self, device):
        m = super().to(device)
        m.pos_w = self.pos_w.to(device)
        m.neg_w = self.neg_w.to(device)
        return m

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_term = (1 - p_t) ** self.gamma
        w = targets * self.pos_w.to(logits.device) + (1 - targets) * self.neg_w.to(logits.device)
        loss = w * focal_term * ce
        return loss.mean()


class AsymmetricLoss(nn.Module):
    """Ben-Baruch et al., 'Asymmetric Loss For Multi-Label Classification', 2020."""

    def __init__(self, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        p_pos = p
        p_neg = 1 - p
        if self.clip is not None and self.clip > 0:
            p_neg = (p_neg + self.clip).clamp(max=1)

        loss_pos = targets * torch.log(p_pos.clamp(min=self.eps))
        loss_neg = (1 - targets) * torch.log(p_neg.clamp(min=self.eps))

        pt_pos = p_pos * targets
        pt_neg = p_neg * (1 - targets)
        pt = pt_pos + pt_neg
        gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
        focal_weight = torch.pow(1 - pt, gamma)

        loss = focal_weight * (loss_pos + loss_neg)
        return -loss.mean()


def ceas_regularizer(w_l2r: torch.Tensor, w_r2l: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """w_l2r: [B, Hq, Hk] attention from left-queries to right-keys.
    w_r2l: [B, Hq, Hk] attention from right-queries to left-keys.
    A perfectly symmetric bilateral relation has w_l2r == w_r2l^T.

    We measure discrepancy as 1 - cosine_similarity(flatten(w_l2r),
    flatten(w_r2l^T)) rather than raw MSE. Softmax attention weights over
    ~30-50 keys are small numbers (~1/n_keys), so a raw squared-difference
    is tiny by construction (empirically ~1e-4) and would need an awkward,
    hard-to-motivate loss weight to matter during training. Cosine
    dissimilarity is scale-invariant and lives in a standard, interpretable
    [0, 2] range (here effectively [0, 1] since attention weights are
    non-negative), so a single, easily-justified weight lambda~O(1) gives
    it a comparable influence to the task loss."""
    b = w_l2r.shape[0]
    a = w_l2r.reshape(b, -1)
    c = w_r2l.transpose(1, 2).reshape(b, -1)
    cos_sim = F.cosine_similarity(a, c, dim=1, eps=eps)
    return (1.0 - cos_sim).mean()


def build_loss(name: str, class_pos_counts=None, n_total=None):
    name = name.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "focal":
        return FocalLoss()
    if name == "cb_focal":
        assert class_pos_counts is not None and n_total is not None
        neg_counts = [n_total - p for p in class_pos_counts]
        return ClassBalancedFocalLoss(class_pos_counts, neg_counts)
    if name == "asl":
        return AsymmetricLoss()
    raise ValueError(f"unknown loss {name}")
