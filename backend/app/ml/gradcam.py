"""Genuine explainability heatmaps: Classic CNN Grad-CAM & ViT Gradient Patch Attribution."""

import io
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def _render_heatmap_and_overlay(
    original_rgb: np.ndarray,
    cam_01: np.ndarray,
    alpha: float = 0.45,
) -> Tuple[bytes, bytes]:
    """
    Renders a normalized [0, 1] heatmap to both a standalone colored PNG
    and a blended overlay PNG on top of original_rgb.
    """
    h, w = original_rgb.shape[:2]
    cam_resized = cv2.resize(cam_01.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    cam_uint8 = (cam_resized * 255.0).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay = (
        original_rgb.astype(np.float32) * (1.0 - alpha)
        + heatmap_rgb.astype(np.float32) * alpha
    )
    overlay_uint8 = np.clip(overlay, 0, 255).astype(np.uint8)

    hm_buf = io.BytesIO()
    Image.fromarray(heatmap_rgb).save(hm_buf, format="PNG", optimize=True)
    ov_buf = io.BytesIO()
    Image.fromarray(overlay_uint8).save(ov_buf, format="PNG", optimize=True)
    return hm_buf.getvalue(), ov_buf.getvalue()


def generate_efficientnet_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    original_image: Image.Image,
    bbox_xyxy: Tuple[int, int, int, int] | None = None,
    alpha: float = 0.45,
) -> Tuple[bytes, bytes, np.ndarray]:
    """
    Computes genuine Grad-CAM on EfficientNet-B4's final convolutional layer (`conv_head`).
    If bbox_xyxy is provided, projects the face crop's Grad-CAM back onto the full image canvas.
    """
    target_layer = getattr(model, "conv_head", None)
    if target_layer is None:
        raise ValueError("Model does not expose a `conv_head` layer for Grad-CAM.")

    activations = []
    gradients = []

    def _fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def _bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = logits[0, target_class]
        score.backward()

        act = activations[0][0]      # (C, H, W)
        grad = gradients[0][0]       # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # global avg pool of gradients
        cam = (weights * act).sum(dim=0)
        cam = torch.relu(cam).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam_01 = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam_01 = np.zeros_like(cam)
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)

    full_rgb = np.asarray(original_image.convert("RGB"))
    if bbox_xyxy is not None:
        fh, fw = full_rgb.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        canvas = np.zeros((fh, fw), dtype=np.float32)
        crop_h, crop_w = max(1, y2 - y1), max(1, x2 - x1)
        canvas[y1:y2, x1:x2] = cv2.resize(
            cam_01.astype(np.float32), (crop_w, crop_h), interpolation=cv2.INTER_CUBIC
        )
        # Draw subtle box on overlay only via return of overlay after blending
        hm_bytes, ov_bytes = _render_heatmap_and_overlay(full_rgb, canvas, alpha=alpha)
        return hm_bytes, ov_bytes, canvas

    hm_bytes, ov_bytes = _render_heatmap_and_overlay(full_rgb, cam_01, alpha=alpha)
    return hm_bytes, ov_bytes, cam_01


def generate_vit_patch_gradcam(
    model: nn.Module,
    pixel_values: torch.Tensor,
    original_image: Image.Image,
    target_is_fake: bool = True,
    alpha: float = 0.45,
) -> Tuple[bytes, bytes, np.ndarray]:
    """
    Computes genuine gradient-weighted patch token attribution on a Hugging Face
    ViTForImageClassification model (analogous to Grad-CAM on the final encoder
    hidden states, reshaped to the 2D patch grid).

    Note: Inputs are preprocessed with shortest_edge=440 -> center_crop=384, so
    we map the center-cropped heatmap back onto the matching region of the original image
    (or resize smoothly when aspect ratio is near square).
    """
    captured = {}

    def _fwd_hook(_module, _inp, out):
        # out can be tuple or BaseModelOutputWithPooling
        hidden = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
        if hidden is not None and hidden.requires_grad:
            hidden.retain_grad()
            captured["hidden"] = hidden

    # Hook the final layernorm or encoder output
    target_mod = getattr(getattr(model, "vit", None), "layernorm", None)
    if target_mod is None:
        raise ValueError("ViT model does not expose `vit.layernorm` for patch attribution.")

    handle = target_mod.register_forward_hook(_fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        inp = pixel_values.clone().detach().requires_grad_(True)
        outputs = model(pixel_values=inp)
        logit = outputs.logits[0, 0]
        score = logit if target_is_fake else -logit
        score.backward()

        hidden = captured.get("hidden")
        if hidden is None or hidden.grad is None:
            raise RuntimeError("Failed to capture ViT patch gradients.")

        # Exclude CLS token at index 0
        patch_act = hidden[0, 1:, :].detach()       # (N_patches, D)
        patch_grad = hidden.grad[0, 1:, :].detach()  # (N_patches, D)

        n_patches = patch_act.shape[0]
        grid_side = int(round(n_patches ** 0.5))
        if grid_side * grid_side != n_patches:
            raise RuntimeError(f"Non-square patch grid ({n_patches} patches).")

        # Channel-weighted ReLU attribution (Grad-CAM style over patch embeddings)
        weights = patch_grad.mean(dim=0, keepdim=True)
        cam = (patch_act * weights).sum(dim=1)
        cam = torch.relu(cam).reshape(grid_side, grid_side).cpu().numpy()

        # Slight Gaussian smoothing to remove harsh patch-grid edges
        cam = cv2.GaussianBlur(cam.astype(np.float32), (3, 3), 0)

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam_01 = (cam - cam_min) / (cam_max - cam_min)
        else:
            # Fallback to gradient magnitude norm if ReLU zeroed out negative direction
            mag = (patch_act * patch_grad).abs().mean(dim=1).reshape(grid_side, grid_side).cpu().numpy()
            mag = cv2.GaussianBlur(mag.astype(np.float32), (3, 3), 0)
            mmin, mmax = float(mag.min()), float(mag.max())
            cam_01 = (mag - mmin) / (mmax - mmin + 1e-8)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    full_rgb = np.asarray(original_image.convert("RGB"))
    # Map center-cropped 384x384 from shortest_edge=440 back accurately onto full_rgb
    fh, fw = full_rgb.shape[:2]
    short = min(fh, fw)
    crop_frac = 384.0 / 440.0
    crop_side = max(1, int(round(short * crop_frac)))
    cy1 = max(0, (fh - crop_side) // 2)
    cx1 = max(0, (fw - crop_side) // 2)
    cy2 = min(fh, cy1 + crop_side)
    cx2 = min(fw, cx1 + crop_side)

    canvas = np.zeros((fh, fw), dtype=np.float32)
    canvas[cy1:cy2, cx1:cx2] = cv2.resize(
        cam_01.astype(np.float32), (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_CUBIC
    )
    hm_bytes, ov_bytes = _render_heatmap_and_overlay(full_rgb, canvas, alpha=alpha)
    return hm_bytes, ov_bytes, canvas


def generate_swin_attribution(
    model: nn.Module,
    pixel_values: torch.Tensor,
    target_class: int,
    original_image: Image.Image,
    alpha: float = 0.45,
) -> Tuple[bytes, bytes, np.ndarray]:
    """
    Computes genuine gradient-weighted spatial token attribution on a Hugging Face
    SwinForImageClassification model (hooking `swin.layernorm`, reshaped to the
    final 7x7 stage grid and upsampled smoothly onto the full original image).
    """
    captured = {}

    def _fwd_hook(_module, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
        if hidden is not None and hidden.requires_grad:
            hidden.retain_grad()
            captured["hidden"] = hidden

    target_mod = getattr(getattr(model, "swin", None), "layernorm", None)
    if target_mod is None:
        raise ValueError("Swin model does not expose `swin.layernorm` for attribution.")

    handle = target_mod.register_forward_hook(_fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        inp = pixel_values.clone().detach().requires_grad_(True)
        outputs = model(pixel_values=inp)
        score = outputs.logits[0, target_class]
        score.backward()

        hidden = captured.get("hidden")
        if hidden is None or hidden.grad is None:
            raise RuntimeError("Failed to capture Swin gradients.")

        act = hidden[0].detach()       # (N_tokens, C)
        grad = hidden.grad[0].detach()  # (N_tokens, C)
        # Handle both (H, W, C) and (H*W, C) layouts across transformers versions
        if act.ndim == 3:
            weights = grad.mean(dim=(0, 1), keepdim=True)
            cam = torch.relu((act * weights).sum(dim=-1)).cpu().numpy()
        else:
            side = int(round(act.shape[0] ** 0.5))
            weights = grad.mean(dim=0, keepdim=True)
            cam = torch.relu((act * weights).sum(dim=1)).reshape(side, side).cpu().numpy()

        cam = cv2.GaussianBlur(cam.astype(np.float32), (3, 3), 0)
        cmin, cmax = float(cam.min()), float(cam.max())
        if cmax - cmin > 1e-8:
            cam_01 = (cam - cmin) / (cmax - cmin)
        else:
            mag = (act * grad).abs().mean(dim=-1).cpu().numpy()
            if mag.ndim == 1:
                s = int(round(mag.shape[0] ** 0.5))
                mag = mag.reshape(s, s)
            mag = cv2.GaussianBlur(mag.astype(np.float32), (3, 3), 0)
            mmin, mmax = float(mag.min()), float(mag.max())
            cam_01 = (mag - mmin) / (mmax - mmin + 1e-8)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    full_rgb = np.asarray(original_image.convert("RGB"))
    hm_bytes, ov_bytes = _render_heatmap_and_overlay(full_rgb, cam_01, alpha=alpha)
    return hm_bytes, ov_bytes, cam_01
