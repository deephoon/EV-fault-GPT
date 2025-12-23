from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F


def _resolve_target_layer(model: torch.nn.Module, layer: str):
    current = model
    for attr in layer.split("."):
        if not hasattr(current, attr):
            raise AttributeError(f"Layer '{layer}' not found in model (stopped at '{attr}')")
        current = getattr(current, attr)
    if not isinstance(current, torch.nn.Module):
        raise ValueError(f"Resolved object for layer '{layer}' is not a torch.nn.Module")
    return current


@dataclass
class GradCAMResult:
    cam: torch.Tensor  # (L,) heatmap normalized to [0,1]
    activations: torch.Tensor  # (C,L) original activations
    gradients: torch.Tensor  # (C,L) gradients wrt activations


class GradCAM1D:
    """
    Minimal Grad-CAM implementation for 1D CNN models.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: str,
        use_cuda: bool = False,
    ):
        self.model = model
        self.model.eval()
        if use_cuda:
            self.model.to("cuda")
        self.device = next(model.parameters()).device
        self.layer = _resolve_target_layer(model, target_layer)
        self._activations = None
        self._gradients = None
        self._forward_output = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self._activations = out.detach()
            if out.requires_grad:
                out.retain_grad()
            self._forward_output = out

        def backward_hook(module, grad_input, grad_output):
            if (
                hasattr(self, "_forward_output")
                and self._forward_output is not None
                and getattr(self._forward_output, "grad", None) is not None
            ):
                self._gradients = self._forward_output.grad.detach()
            else:
                self._gradients = grad_output[0].detach()

        self.layer.register_forward_hook(forward_hook)
        self.layer.register_full_backward_hook(backward_hook)

    def __call__(
        self,
        inputs: torch.Tensor,
        target_class: Optional[int] = None,
        reduction: str = "mean",
    ) -> GradCAMResult:
        """
        Args:
            inputs: tensor with shape (N,C,L)
            target_class: class index for which to compute CAM.
                          If None, takes argmax of model output per sample.
            reduction: reduce CAM to batch level if >1 samples. ['mean', 'sum']
        """
        self.model.zero_grad(set_to_none=True)
        inputs = inputs.to(self.device)
        inputs.requires_grad_(True)
        logits = self.model(inputs)  # (N,num_classes)
        if target_class is None:
            target = logits.argmax(dim=1)
        else:
            target = torch.full(
                (logits.size(0),), target_class, device=logits.device, dtype=torch.long
            )

        selected = logits.gather(1, target.unsqueeze(1)).squeeze()
        selected.sum().backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Hooks did not capture activations/gradients.")

        activations = self._activations  # (N,C,L)
        gradients = self._gradients  # (N,C,L)

        weights = gradients.mean(dim=2, keepdim=True)  # (N,C,1)
        cam = torch.sum(weights * activations, dim=1)  # (N,L)
        cam = F.relu(cam)

        # Normalize each sample to [0,1]
        if cam.ndim == 2:
            cam_min = cam.amin(dim=1, keepdim=True)
            cam_max = cam.amax(dim=1, keepdim=True)
        else:
            cam_min, cam_max = cam.min(), cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        if cam.ndim == 2 and cam.size(0) > 1:
            if reduction == "mean":
                cam = cam.mean(dim=0)
                activations = activations.mean(dim=0)
                gradients = gradients.mean(dim=0)
            elif reduction == "sum":
                cam = cam.sum(dim=0)
                activations = activations.sum(dim=0)
                gradients = gradients.sum(dim=0)
            else:
                raise ValueError(f"Unsupported reduction '{reduction}'")
        else:
            cam = cam.squeeze(0)
            activations = activations.squeeze(0)
            gradients = gradients.squeeze(0)

        return GradCAMResult(cam=cam.cpu(), activations=activations.cpu(), gradients=gradients.cpu())
