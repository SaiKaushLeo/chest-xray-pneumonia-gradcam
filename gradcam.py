# grad-cam: shows which part of the x-ray the model looked at for its answer
#
# how it works (the short version i'd explain in an interview):
#  1. grab the feature maps from the last conv block (layer4 in resnet-18, 512 maps of 7x7)
#  2. backprop the score of the class we care about down to those maps
#  3. average each map's gradient -> one weight per map ("how much does this map matter")
#  4. weighted sum of the maps, relu (only keep stuff that pushes toward the class)
#  5. upscale 7x7 -> 224x224 and lay it over the x-ray as a heatmap
# paper: Selvaraju et al. 2017, "Grad-CAM: Visual Explanations from Deep Networks"
# i wrote this with hooks instead of using the pytorch-grad-cam library so i understand it

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self._save_acts)

    def _save_acts(self, module, inp, out):
        # save the feature maps now, and ask for their gradient when backward runs
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_grads)

    def _save_grads(self, grad):
        self.grads = grad.detach()

    def __call__(self, x, target_class=None):
        """x is one image tensor (1, 3, 224, 224). returns (cam 224x224 in 0..1, probs)"""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        if target_class is None:
            target_class = int(probs.argmax())
        self.model.zero_grad()
        logits[0, target_class].backward()

        w = self.grads.mean(dim=(2, 3), keepdim=True)        # (1, 512, 1, 1)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))  # (1, 1, 7, 7)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, probs


def overlay(gray_img, cam, alpha=0.4):
    """gray_img: (224,224) uint8, cam: (224,224) 0..1 -> rgb uint8 picture with the heatmap on top"""
    rgb = np.stack([gray_img] * 3, axis=-1).astype(np.float32) / 255
    heat = colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * rgb + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
