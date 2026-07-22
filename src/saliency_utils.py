"""
saliency_utils.py

Generic model + saliency toolkit for a binary spatial CNN classifier that
operates on multi-band raster arrays (satellite imagery, medical imaging,
any (H, W, C) gridded input).

This is written as a reusable template: the model architecture, saliency
methods, and helper functions are not tied to any specific dataset. Adjust
`SpatialCNN`'s constructor args (in_channels, base_channels, num_stages) to
match your own data, and adjust `chronological_split` / `load_checkpoint`
naming conventions if your project uses different file layouts.
"""

import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Model building blocks
# ---------------------------------------------------------------------------

class ConvBnRelu(nn.Sequential):
    """Conv2d (no bias) -> BatchNorm2d -> ReLU (inplace)."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=None):
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SpatialCNN(nn.Module):
    """
    A small strided-convolution CNN for binary classification of gridded
    (H, W, C) inputs. Strided convolutions are used in place of max-pooling
    so that saliency gradients stay smooth across the spatial downsampling.

    Args:
        in_channels: number of input bands/channels. Set this to match
            your own dataset (e.g. 4 for RGB+NIR, 6 if you add extra bands).
        base_channels: output channels of the first stage; doubles each
            subsequent stage (base_channels -> *2 -> *4 -> *8).
        num_stages: number of ConvBnRelu stride-2 stages. 4 is a reasonable
            default for inputs in the ~1000-1500 px range; use fewer stages
            for smaller inputs.
        dropout: dropout probability applied in the classification head.
    """

    def __init__(self, in_channels=4, base_channels=32, num_stages=4, dropout=0.5):
        super().__init__()
        stages = []
        ch_in = in_channels
        ch_out = base_channels
        for _ in range(num_stages):
            stages.append(nn.Sequential(
                ConvBnRelu(ch_in, ch_out, kernel_size=7 if ch_in == in_channels else 3, stride=2),
                ConvBnRelu(ch_out, ch_out, kernel_size=3, stride=1),
            ))
            ch_in = ch_out
            ch_out *= 2
        self.stages = nn.ModuleList(stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(ch_in, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1),
        )
        self._last_conv_channels = ch_in

    def forward(self, x, return_features=False):
        feat = x
        for stage in self.stages:
            feat = stage(feat)
        pooled = self.pool(feat)
        logit = self.head(pooled)
        if return_features:
            return logit, feat
        return logit


# ---------------------------------------------------------------------------
# Saliency engine
# ---------------------------------------------------------------------------

class SaliencyEngine:
    """
    Wraps a SpatialCNN and produces saliency maps via three methods:
    vanilla gradients, guided backprop, and Grad-CAM. Registers hooks on the
    last stage's final conv layer to capture activations/gradients for
    Grad-CAM without modifying the model itself.

    Reference: https://captum.ai/docs/attribution_algorithms
    """

    def __init__(self, model: SpatialCNN, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self._features = None
        self._gradients = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        last_stage = self.model.stages[-1]
        # last conv layer inside the last ConvBnRelu block in the last stage
        last_conv = last_stage[-1][0]

        def fwd_hook(module, inp, out):
            self._features = out.detach()

        def bwd_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._hooks.append(last_conv.register_forward_hook(fwd_hook))
        self._hooks.append(last_conv.register_full_backward_hook(bwd_hook))

    def close(self):
        for h in self._hooks:
            h.remove()

    def _forward_backward(self, x):
        x = x.clone().detach().to(self.device).requires_grad_(True)
        logit = self.model(x)
        prob = torch.sigmoid(logit).item()
        self.model.zero_grad()
        logit.backward()
        return x, logit, prob

    def vanilla_grad(self, x):
        """|d logit / d input|, max-reduced across channels -> (H, W)."""
        x, _, prob = self._forward_backward(x)
        grad = x.grad.detach().abs()[0]
        sal = grad.max(dim=0).values.cpu().numpy()
        return sal, prob

    def guided_backprop(self, x):
        """Same as vanilla_grad, but clamps negative gradients at every
        ReLU during the backward pass for sharper, more localized maps."""
        relu_hooks = []

        def relu_bwd_hook(module, grad_in, grad_out):
            return (torch.clamp(grad_in[0], min=0.0),)

        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                relu_hooks.append(module.register_full_backward_hook(relu_bwd_hook))

        try:
            x, _, prob = self._forward_backward(x)
            grad = x.grad.detach().abs()[0]
            sal = grad.max(dim=0).values.cpu().numpy()
        finally:
            for h in relu_hooks:
                h.remove()
        return sal, prob

    def gradcam(self, x):
        """Channel-wise gradient means of the last conv feature map,
        weighted sum across channels, upsampled to input resolution."""
        x, _, prob = self._forward_backward(x)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._features).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        sal = cam[0, 0].cpu().numpy()
        return sal, prob

    def compute(self, x, method="gradcam"):
        """Dispatcher. x should be a (1, C, H, W) tensor. Returns
        (saliency_array, probability)."""
        dispatch = {
            "vanilla": self.vanilla_grad,
            "guided": self.guided_backprop,
            "gradcam": self.gradcam,
        }
        if method not in dispatch:
            raise ValueError(f"Unknown method '{method}', expected one of {list(dispatch)}")
        return dispatch[method](x)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_saliency(image_chw, saliency, display_channel_idx, title="", save_path=None,
                   composite_channel_idxs=None, cmap="hot", alpha=0.5):
    """
    Renders a 2-row panel: top row raw channel(s), bottom row saliency overlay.

    Args:
        image_chw: (C, H, W) numpy array (already NaN-handled/normalized upstream).
        saliency: (H, W) array, will be min-max normalized to [0, 1] here.
        display_channel_idx: channel index used as the grayscale base for
            the saliency overlay panel.
        composite_channel_idxs: optional 3-tuple of channel indices for an
            RGB-style composite panel (e.g. (R_idx, G_idx, B_idx)). If None,
            only the single display channel + saliency overlay are shown.
        title: figure suptitle.
        save_path: if provided, saves the figure instead of just returning it.
    """
    sal = saliency.astype(np.float32)
    sal_min, sal_max = np.nanmin(sal), np.nanmax(sal)
    if sal_max > sal_min:
        sal_norm = (sal - sal_min) / (sal_max - sal_min)
    else:
        sal_norm = np.zeros_like(sal)

    n_cols = 2 if composite_channel_idxs is None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    if composite_channel_idxs is not None:
        comp = np.stack([image_chw[i] for i in composite_channel_idxs], axis=-1)
        comp = np.nan_to_num(comp, nan=0.0)
        comp_min, comp_max = comp.min(), comp.max()
        if comp_max > comp_min:
            comp = (comp - comp_min) / (comp_max - comp_min)
        axes[0].imshow(comp)
        axes[0].set_title("Composite")
        axes[0].axis("off")
    else:
        axes[0].imshow(np.nan_to_num(image_chw[display_channel_idx]), cmap="gray")
        axes[0].set_title("Input channel")
        axes[0].axis("off")

    base = np.nan_to_num(image_chw[display_channel_idx])
    base_min, base_max = base.min(), base.max()
    if base_max > base_min:
        base = (base - base_min) / (base_max - base_min)
    axes[1].imshow(base, cmap="gray")
    axes[1].imshow(sal_norm, cmap=cmap, alpha=alpha)
    axes[1].set_title("Saliency overlay")
    axes[1].axis("off")

    fig.suptitle(title)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Data split + checkpoint loading
# ---------------------------------------------------------------------------

def chronological_split(n_samples, block_size=7, train=5, val=1, test=1):
    """
    Splits indices [0, n_samples) into sequential blocks of `block_size`.
    Within each block, the first `train` indices go to train, the next
    `val` to validation, the last `test` to test. Avoids shuffling so that
    temporally adjacent samples don't leak across splits.

    Returns (train_idx, val_idx, test_idx) as numpy arrays.
    """
    assert train + val + test == block_size, "train+val+test must equal block_size"
    train_idx, val_idx, test_idx = [], [], []
    for start in range(0, n_samples, block_size):
        block = list(range(start, min(start + block_size, n_samples)))
        train_idx.extend(block[:train])
        val_idx.extend(block[train:train + val])
        test_idx.extend(block[train + val:train + val + test])
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def load_checkpoint(model_dir, tag, map_location="cpu"):
    """
    Tries several common checkpoint naming conventions, in order:
        {tag}_best.pt, {tag}.pt, model_{tag}.pt, {tag}_checkpoint.pt
    then falls back to a glob match on `*{tag}*.pt`.

    Handles both raw state_dicts and wrapped checkpoints with a
    'model_state_dict' or 'state_dict' key.

    Returns the state_dict (not loaded into a model), so caller does:
        model.load_state_dict(load_checkpoint(...))
    """
    candidates = [
        f"{tag}_best.pt",
        f"{tag}.pt",
        f"model_{tag}.pt",
        f"{tag}_checkpoint.pt",
    ]
    for name in candidates:
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=map_location)
            break
    else:
        matches = glob.glob(os.path.join(model_dir, f"*{tag}*.pt"))
        if not matches:
            raise FileNotFoundError(
                f"No checkpoint found for tag '{tag}' in {model_dir} "
                f"(tried {candidates} and glob '*{tag}*.pt')"
            )
        ckpt = torch.load(matches[0], map_location=map_location)

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
    return ckpt
