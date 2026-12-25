"""Feature maps, convolution filters and class activation maps."""
import numpy as np
import torch


def grad_cam(model, image, target_layer, target_class=None):
    activations = []
    handle = target_layer.register_forward_hook(lambda module,args,out: activations.append(out))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image.requires_grad_(True))
        label = int(logits.argmax(1)[0]) if target_class is None else target_class
        gradient = torch.autograd.grad(logits[0,label],activations[0])[0]
        weights = gradient.mean(dim=(2,3),keepdim=True)
        cam = torch.relu((weights*activations[0]).sum(1))[0].detach()
        cam = cam / cam.max().clamp(min=1e-8)
        return cam.numpy(),label
    finally:
        handle.remove()


@torch.no_grad()
def feature_maps(model, image, layer):
    outputs = []
    handle = layer.register_forward_hook(lambda module,args,out: outputs.append(out.detach().cpu()))
    try:
        model(image)
        return outputs[0][0].numpy()
    finally:
        handle.remove()
