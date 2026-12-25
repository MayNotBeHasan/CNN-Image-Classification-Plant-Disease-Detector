"""Render actual trained CNN features, filters, Grad-CAM and leaf predictions."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from cnn_lab.cifar import CifarCNN, as_tensor
from cnn_lab.data import ROOT, CIFAR_LABELS, PLANT_LABELS, load_cifar, load_plants
from cnn_lab.plants import load_trained, EVAL_TRANSFORM
from cnn_lab.visualize import grad_cam, feature_maps

OUT = ROOT/"artifacts"


def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    _,_,(images,labels) = load_cifar()
    model = CifarCNN().eval()
    model.load_state_dict(torch.load(OUT/"cifar-cnn.pt",weights_only=True,map_location="cpu"))
    x = as_tensor(images[:1])
    cam, predicted = grad_cam(model,x,model.blocks[-1].conv2)
    maps = feature_maps(model,x.detach(),model.blocks[-1].conv2)
    filters = model.blocks[0].conv1.weight.detach().numpy()
    fig,axes = plt.subplots(2,8,figsize=(12,3.5))
    for ax,weight in zip(axes.flat,filters[:16]):
        # Undo the 2x2 pixel unshuffle to display each 3x3x12 filter as 6x6 RGB.
        w = weight.reshape(3,2,2,3,3).transpose(3,1,4,2,0).reshape(6,6,3)
        ax.imshow((w-w.min())/(w.max()-w.min()+1e-8),interpolation="nearest")
        ax.axis("off")
    fig.suptitle("First convolution filters | normalized per filter")
    fig.tight_layout(); fig.savefig(OUT/"cifar-filters.png",dpi=150); plt.close(fig)
    fig,axes = plt.subplots(2,8,figsize=(12,3.5))
    for ax,m in zip(axes.flat,maps[:16]):
        ax.imshow(m,cmap="viridis"); ax.axis("off")
    fig.suptitle("Last convolution feature maps")
    fig.tight_layout(); fig.savefig(OUT/"cifar-feature-maps.png",dpi=150); plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(9,3))
    axes[0].imshow(images[0]); axes[0].set_title("Actual: "+CIFAR_LABELS[labels[0]])
    axes[1].imshow(cam,cmap="jet",vmin=0,vmax=1); axes[1].set_title("Grad-CAM")
    axes[2].imshow(images[0]); axes[2].imshow(cam,cmap="jet",alpha=.45,extent=(0,32,32,0))
    axes[2].set_title("Predicted: "+CIFAR_LABELS[predicted])
    for ax in axes: ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT/"cifar-gradcam.png",dpi=150); plt.close(fig)
    _,_,(leaves,targets) = load_plants()
    plant = load_trained()
    indices = [int(np.flatnonzero(targets==i)[0]) for i in range(5)]
    fig,axes = plt.subplots(2,5,figsize=(12,5))
    records = []
    for col,i in enumerate(indices):
        image=Image.fromarray(leaves[i]); tensor=EVAL_TRANSFORM(image).unsqueeze(0)
        cam,pred = grad_cam(plant,tensor,plant.layer4[-1])
        axes[0,col].imshow(image); axes[0,col].set_title("Actual: "+PLANT_LABELS[targets[i]],fontsize=9)
        axes[1,col].imshow(image); axes[1,col].imshow(cam,cmap="jet",alpha=.45,extent=(0,128,128,0))
        axes[1,col].set_title("Pred: "+PLANT_LABELS[pred],fontsize=9)
        records.append({"index":i,"actual":PLANT_LABELS[targets[i]],"predicted":PLANT_LABELS[pred]})
        axes[0,col].axis("off"); axes[1,col].axis("off")
    fig.tight_layout(); fig.savefig(OUT/"plant-gradcam.png",dpi=150); plt.close(fig)
    (OUT/"visualization-examples.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    print("Saved feature maps, filters and Grad-CAM figures.",flush=True)


if __name__ == "__main__":
    main()
