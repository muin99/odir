"""
Explainability: Grad-CAM++ heatmaps plus TWO quantitative faithfulness
measures, because a qualitative "the heatmap looks reasonable" figure (the
norm in prior ODIR-5K work) is not evidence that the explanation is actually
tied to the model's decision.

  1. Deletion / Insertion AUC (Petsiuk et al., RISE, BMVC 2018): progressively
     mask the most-salient pixels (deletion) or reveal them from a blurred
     baseline (insertion) and track the predicted probability. A faithful
     explanation causes a fast drop under deletion (low AUC) and a fast rise
     under insertion (high AUC).
  2. Bilateral Explanation Agreement (BEA) -- novel, proposed here: for the
     bilateral models, cosine similarity between the (up-sampled) Grad-CAM
     maps of the two eyes, computed only for patients where the same disease
     is predicted positive in both eyes. Two physiologically correlated
     bilateral conditions (e.g. diabetic retinopathy, hypertensive
     retinopathy) should draw the model's attention to homologous retinal
     structures in both eyes; BEA quantifies whether that is actually true
     of the learned explanations, and whether BEA is higher for CORRECT than
     for INCORRECT bilateral predictions (a sanity check absent from prior
     ODIR-5K XAI work).
"""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from config import DEVICE, LABEL_COLS


class GradCAMPlusPlus:
    """Grad-CAM++ (Chattopadhay et al. 2018) on an arbitrary conv feature map.

    Correctness note for the BILATERAL models: the backbone is a *shared*
    module invoked twice per forward pass (once for the left eye, once for
    the right eye), so a single module-level forward/backward hook cannot
    unambiguously tell the two calls' gradients apart -- PyTorch's autograd
    engine is not guaranteed to fire sibling backward hooks in forward
    order. We avoid that pitfall entirely by (a) appending every forward
    activation to a list (forward-hook call order for two *sequential*
    Python calls IS deterministic: left is always appended before right),
    and (b) attaching the gradient hook directly to each activation TENSOR
    via `.register_hook`, so each gradient is tied unambiguously to the
    specific tensor it came from, independent of autograd traversal order.
    """

    def __init__(self, model, backbone_module):
        self.model = model
        self.backbone = backbone_module
        self.activations = []
        self.gradients = []
        self._fh = backbone_module.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        # Also fires during the no-grad forward passes used by
        # deletion_insertion_auc's perturbation loop; only tensors that
        # require grad (i.e. produced under an active autograd context, as
        # in `compute`/`compute_pair`) can have a backward hook registered.
        if not out.requires_grad:
            return
        idx = len(self.activations)
        self.activations.append(out)
        self.gradients.append(None)
        out.register_hook(lambda g, i=idx: self._store_grad(i, g))

    def _store_grad(self, idx, g):
        self.gradients[idx] = g

    def reset(self):
        """Call before every forward pass whose activations you want to capture."""
        self.activations = []
        self.gradients = []

    def remove(self):
        self._fh.remove()

    def _cam_from(self, acts, grads):
        grads2 = grads ** 2
        grads3 = grads ** 3
        denom = 2 * grads2 + (acts * grads3).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = grads2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3))  # [1, C]
        cam = (weights[:, :, None, None] * acts).sum(dim=1)  # [1, H, W]
        cam = F.relu(cam)[0]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.detach().cpu().numpy()

    def compute(self, logits, class_idx, activation_index=0):
        """Single-stream case (MonocularNet): call `reset()`, run the
        forward pass, then this. Returns a [H, W] numpy heatmap in [0, 1]."""
        self.model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward(retain_graph=True)
        acts = self.activations[activation_index]
        grads = self.gradients[activation_index]
        return self._cam_from(acts, grads)

    def compute_pair(self, logits, class_idx):
        """Bilateral case: call `reset()`, run model(xl, xr), then this.
        Returns (cam_left, cam_right) from the SAME backward pass, each
        correctly tied to its own eye via the tensor-level hooks above."""
        self.model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward(retain_graph=True)
        cam_left = self._cam_from(self.activations[0], self.gradients[0])
        cam_right = self._cam_from(self.activations[1], self.gradients[1])
        return cam_left, cam_right


def upsample_cam(cam: np.ndarray, size: int) -> np.ndarray:
    t = torch.tensor(cam)[None, None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


@torch.no_grad()
def _predict_prob(model, x, class_idx, is_bilateral, x_other=None):
    if is_bilateral:
        logits = model(x, x_other)
    else:
        logits = model(x)
    return torch.sigmoid(logits)[0, class_idx].item()


def deletion_insertion_auc(model, x, cam, class_idx, is_bilateral=False, x_other=None,
                            n_steps=20, mode="delete"):
    """x: [1, C, H, W] normalized tensor. cam: [H, W] in [0,1] (already
    upsampled to x's spatial size). Returns the AUC of prob vs. fraction of
    pixels perturbed (trapezoidal rule)."""
    model.eval()
    H, W = x.shape[-2:]
    order = np.argsort(-cam.flatten())  # most salient first
    n_pixels = H * W
    step = max(1, n_pixels // n_steps)

    baseline = torch.zeros_like(x) if mode == "delete" else _blur(x)
    canvas = x.clone() if mode == "delete" else baseline.clone()
    target = baseline if mode == "delete" else x

    probs = []
    fracs = []
    flat_idx = np.arange(n_pixels)
    mask_order = order

    for i in range(0, n_pixels + 1, step):
        idx = mask_order[:i]
        if i > 0:
            r = idx // W
            c = idx % W
            canvas[0, :, r, c] = target[0, :, r, c]
        p = _predict_prob(model, canvas, class_idx, is_bilateral, x_other)
        probs.append(p)
        fracs.append(i / n_pixels)

    return float(np.trapz(probs, fracs))


def _blur(x, ksize=15, sigma=6.0):
    channels = x.shape[1]
    coords = torch.arange(ksize, dtype=torch.float32) - ksize // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(x.device)
    kernel = (g[:, None] * g[None, :])[None, None].repeat(channels, 1, 1, 1)
    return F.conv2d(x, kernel, padding=ksize // 2, groups=channels)


def bilateral_explanation_agreement(cam_left: np.ndarray, cam_right: np.ndarray) -> float:
    """Cosine similarity between two flattened, upsampled Grad-CAM maps
    (same spatial size). Returns a value in [-1, 1]; higher = more spatially
    consistent bilateral attention."""
    a = cam_left.flatten()
    b = cam_right.flatten()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
