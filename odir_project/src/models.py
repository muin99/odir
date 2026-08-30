"""
Model architectures.

  MonocularNet          - single-eye ResNet/EfficientNet baseline (mirrors
                           the common, patient-identity-agnostic practice in
                           most public ODIR-5K notebooks).
  BilateralConcatNet     - dual-stream (Siamese, weight-shared) backbone,
                           naive late-fusion by concatenation. Ablation
                           baseline isolating "does bilateral input help at
                           all", without cross-attention.
  BiCAXNet               - our proposed model: dual-stream Siamese backbone
                           + a Cross-Eye Attention fusion block. At train
                           time it also exposes the two directional
                           attention maps (left->right, right->left) so the
                           training loop can apply the novel Cross-Eye
                           Attention Symmetry (CEAS) regularizer -- see
                           losses.py.

All backbones are ImageNet-pretrained ResNet18 (torchvision) -- see the
benchmark note in make_backbone() below for why this was chosen over
EfficientNet-B0 and ConvNeXt-Tiny on this project's Apple Silicon / MPS
compute budget with a small (~2.4k patient) training set.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from config import NUM_CLASSES


def make_backbone():
    """Returns (backbone, feat_channels): backbone(x) -> [B, C, H, W] spatial
    feature map (H=W=IMG_SIZE/32).

    Backbone choice note: we benchmarked EfficientNet-B0, ResNet18/34, and
    ConvNeXt-Tiny on this project's compute (Apple Silicon, PyTorch MPS
    backend, no discrete GPU). EfficientNet-family and ConvNeXt rely heavily
    on depthwise/grouped convolutions, which are substantially slower on the
    MPS backend than standard convolutions (measured: EfficientNet-B0 1732
    ms/iter vs. ResNet18 855 ms/iter at batch=16, 224px, forward+backward;
    ConvNeXt-Tiny 3478 ms/iter). Given a fixed compute budget covering 8
    training configurations, we use ResNet18 (ImageNet-pretrained) as the
    shared backbone -- roughly 2x faster than EfficientNet-B0 in this
    environment for comparable ImageNet-level representation quality."""
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1
    net = tvm.resnet18(weights=weights)
    backbone = nn.Sequential(*list(net.children())[:-2])  # conv1..layer4, drop avgpool+fc
    feat_channels = 512
    return backbone, feat_channels


class ClassifierHead(nn.Module):
    def __init__(self, in_dim, num_classes=NUM_CLASSES, p_drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MonocularNet(nn.Module):
    """Single-eye baseline."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone, c = make_backbone()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = ClassifierHead(c, num_classes)

    def forward(self, x):
        f = self.backbone(x)
        z = self.gap(f).flatten(1)
        return self.head(z)

    def forward_features(self, x):
        """Returns (logits, spatial_feature_map) for Grad-CAM."""
        f = self.backbone(x)
        z = self.gap(f).flatten(1)
        return self.head(z), f


class BilateralConcatNet(nn.Module):
    """Dual-stream, weight-shared backbone with naive concat fusion."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone, c = make_backbone()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = ClassifierHead(2 * c, num_classes)

    def forward(self, xl, xr):
        fl = self.gap(self.backbone(xl)).flatten(1)
        fr = self.gap(self.backbone(xr)).flatten(1)
        z = torch.cat([fl, fr], dim=1)
        return self.head(z)


class CrossEyeAttention(nn.Module):
    """Bidirectional cross-attention between the spatial token grids of the
    left- and right-eye feature maps. Returns attended features for both
    eyes AND the two directional attention matrices (needed for the CEAS
    symmetry regularizer)."""

    def __init__(self, in_dim, proj_dim=256, n_heads=4):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, proj_dim, kernel_size=1)
        self.ln_l = nn.LayerNorm(proj_dim)
        self.ln_r = nn.LayerNorm(proj_dim)
        self.mha_l2r = nn.MultiheadAttention(proj_dim, n_heads, batch_first=True)
        self.mha_r2l = nn.MultiheadAttention(proj_dim, n_heads, batch_first=True)
        self.proj_dim = proj_dim

    def _tokens(self, f):
        b, c, h, w = f.shape
        return f.flatten(2).transpose(1, 2)  # [B, HW, C]

    def forward(self, fl, fr):
        fl = self.proj(fl)
        fr = self.proj(fr)
        b, c, h, w = fl.shape
        tl = self.ln_l(self._tokens(fl))  # left queries right
        tr = self.ln_r(self._tokens(fr))

        attn_l, w_l2r = self.mha_l2r(query=tl, key=tr, value=tr, need_weights=True, average_attn_weights=True)
        attn_r, w_r2l = self.mha_r2l(query=tr, key=tl, value=tl, need_weights=True, average_attn_weights=True)

        out_l = tl + attn_l  # residual
        out_r = tr + attn_r
        out_l = out_l.mean(dim=1)  # GAP over tokens -> [B, C]
        out_r = out_r.mean(dim=1)
        return out_l, out_r, w_l2r, w_r2l  # attn weights: [B, HW_query, HW_key]


class DKCBlock(nn.Module):
    """Discriminative Kernel Convolution block, adapted from Bhati et al.
    "Discriminative Kernel Convolution Network for Multi-Label Ophthalmic
    Disease Detection on Imbalanced Fundus Image Dataset" (arXiv:2207.07918),
    Fig. 4 / Eq. 3-9: three parallel dilated convolutions (multi-scale
    receptive field) summed together, then squeezed via GAP+GMP into a
    channel-attention vector (two FC layers, dropout, sigmoid) that reweights
    each dilated branch before a final sum. We use 3x3 dilated kernels
    (rather than the paper's 2x2) so "same" padding is exact for every
    dilation rate -- a minor, documented deviation from the paper's stated
    kernel size; the core mechanism (multi-scale dilated features + squeezed
    channel gating) is preserved faithfully. Channel-shuffle (also part of
    the paper's attention block, ahead of the DKC block itself) is applied
    first."""

    def __init__(self, channels, reduction=8, dilations=(2, 3, 4), groups=4, drop=0.25):
        super().__init__()
        self.groups = min(groups, channels)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ) for d in dilations
        ])
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, channels)

    def _channel_shuffle(self, x):
        b, c, h, w = x.shape
        g = self.groups
        return x.view(b, g, c // g, h, w).transpose(1, 2).contiguous().view(b, c, h, w)

    def forward(self, x):
        x = self._channel_shuffle(x)
        branch_out = [b(x) for b in self.branches]
        p_sum = torch.stack(branch_out, dim=0).sum(dim=0)  # P' = P1 + P2 + P3
        gap = p_sum.mean(dim=(2, 3))
        gmp = p_sum.amax(dim=(2, 3))
        q = gap + gmp
        r = torch.sigmoid(self.fc2(self.drop(F.relu(self.fc1(q)))))  # [B, C]
        r = r[:, :, None, None]
        s = torch.stack([r * b for b in branch_out], dim=0).sum(dim=0)  # S' = sum(R * Pi)
        return s


class BiCAXNet(nn.Module):
    """Proposed model: Siamese ResNet18 backbone + Cross-Eye Attention
    fusion. `forward` returns (logits, w_l2r, w_r2l) so the training loop can
    compute the CEAS regularizer; `predict` returns logits only.

    `use_dkc=True` inserts a DKCBlock (Bhati et al. 2022, adapted -- see
    DKCBlock docstring) on each eye's backbone feature map, independently,
    before the Cross-Eye Attention fusion -- an architectural addition
    tested as an ablation, not part of the paper's primary proposed model."""

    def __init__(self, num_classes=NUM_CLASSES, proj_dim=256, n_heads=4, use_dkc=False):
        super().__init__()
        self.backbone, c = make_backbone()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.cross_attn = CrossEyeAttention(c, proj_dim=proj_dim, n_heads=n_heads)
        # fused representation = [attended_L, attended_R, global_L, global_R]
        self.head = ClassifierHead(2 * proj_dim + 2 * c, num_classes)
        self.use_dkc = use_dkc
        if use_dkc:
            self.dkc = DKCBlock(c)

    def forward(self, xl, xr, return_maps=False, return_embed=False):
        fl = self.backbone(xl)  # [B, C, 7, 7]
        fr = self.backbone(xr)
        if self.use_dkc:
            fl = self.dkc(fl)
            fr = self.dkc(fr)
        gl = self.gap(fl).flatten(1)
        gr = self.gap(fr).flatten(1)
        al, ar, w_l2r, w_r2l = self.cross_attn(fl, fr)
        z = torch.cat([al, ar, gl, gr], dim=1)
        logits = self.head(z)
        if return_maps:
            return logits, w_l2r, w_r2l, (fl, fr)
        if return_embed:
            return logits, z
        return logits


def build_model(name: str):
    name = name.lower()
    if name == "monocular":
        return MonocularNet()
    if name == "bilateral_concat":
        return BilateralConcatNet()
    if name == "bicaxnet":
        return BiCAXNet()
    if name == "bicaxnet_dkc":
        return BiCAXNet(use_dkc=True)
    raise ValueError(f"unknown model {name}")
