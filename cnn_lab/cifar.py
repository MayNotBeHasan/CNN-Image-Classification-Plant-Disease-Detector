"""A convolutional network trained from random initialization on CIFAR-10."""
import argparse
import json
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .data import ROOT, CACHE, load_cifar

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class Block(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        z = F.silu(self.bn1(self.conv1(x)))
        return self.pool(F.silu(self.bn2(self.conv2(z)) + z))


class CifarCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Rearrange 2x2 pixels into channels without discarding input values.
        self.stem = nn.PixelUnshuffle(2)
        self.blocks = nn.Sequential(Block(12,32), Block(32,64), Block(64,128))
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        return self.classifier(self.blocks(self.stem(x)).mean(dim=(2,3)))


def as_tensor(images):
    x = torch.from_numpy(images).permute(0,3,1,2).float() / 255
    mean = torch.tensor(MEAN).view(1,3,1,1)
    std = torch.tensor(STD).view(1,3,1,1)
    return ((x-mean)/std).contiguous(memory_format=torch.channels_last)


def augment(x, generator):
    n, _, h, w = x.shape
    padded = F.pad(x, (4,4,4,4), mode="reflect").permute(0,2,3,1)
    dy = torch.randint(0,9,(n,1,1),generator=generator)
    dx = torch.randint(0,9,(n,1,1),generator=generator)
    flip = torch.rand((n,1,1),generator=generator) < .5
    col = torch.arange(w).view(1,1,w).expand(n,1,w)
    col = torch.where(flip, w-1-col, col) + dx
    row = torch.arange(h).view(1,h,1) + dy
    out = padded[torch.arange(n).view(n,1,1), row, col].permute(0,3,1,2)
    # Cutout masks an 8 by 8 region in normalized space.
    cy = torch.randint(0,h,(n,1,1),generator=generator)
    cx = torch.randint(0,w,(n,1,1),generator=generator)
    mask = ((torch.arange(h).view(1,h,1)-cy).abs() < 4) & ((torch.arange(w).view(1,1,w)-cx).abs() < 4)
    return out.masked_fill(mask[:,None], 0).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def accuracy(model, x, y, batch_size=512):
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0,len(y),batch_size):
        logits = model(x[i:i+batch_size])
        target = y[i:i+batch_size]
        correct += int((logits.argmax(1) == target).sum())
        loss += float(F.cross_entropy(logits,target,reduction="sum"))
    return {"accuracy":correct/len(y), "loss":loss/len(y)}


def train(epochs=100, batch_size=256, resume=True, stop_after=None):
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(42)
    (x,y),(xv,yv),(xt,yt) = load_cifar()
    x,xv,xt = map(as_tensor,(x,xv,xt))
    y,yv,yt = map(torch.from_numpy,(y,yv,yt))
    model = CifarCNN().to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=.12, momentum=.9, nesterov=True, weight_decay=.0005)
    CACHE.mkdir(exist_ok=True)
    out = ROOT/"artifacts"
    out.mkdir(exist_ok=True)
    checkpoint = CACHE/"cifar-resume.pt"
    history, best, start = [], -1, 0
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        if state["epochs"] != epochs or state["batch_size"] != batch_size:
            raise ValueError("Resume settings differ. Use --fresh to start a new run.")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        history, best, start = state["history"], state["best"], state["next_epoch"]
    for epoch in range(start, epochs):
        t = time.perf_counter()
        gen = torch.Generator().manual_seed(4200+epoch)
        order = torch.randperm(len(y),generator=gen)
        lr = .12 * min(1.0,(epoch+1)/3) * (1+math.cos(math.pi*epoch/epochs))/2
        for group in opt.param_groups: group["lr"] = lr
        model.train()
        total, correct = 0., 0
        for idx in order.split(batch_size):
            xb, yb = augment(x[idx],gen), y[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits,yb,label_smoothing=.05)
            loss.backward()
            opt.step()
            total += float(loss.detach())*len(idx)
            correct += int((logits.detach().argmax(1)==yb).sum())
        val = accuracy(model,xv,yv)
        row = {"epoch":epoch+1,"lr":lr,"train_loss":total/len(y),
               "train_accuracy":correct/len(y),"val_loss":val["loss"],
               "val_accuracy":val["accuracy"],"seconds":round(time.perf_counter()-t,2)}
        history.append(row)
        if val["accuracy"] > best:
            best = val["accuracy"]
            torch.save(model.state_dict(),out/"cifar-cnn.pt")
        (out/"cifar-history.json").write_text(json.dumps(history,indent=2),encoding="utf8")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"history":history,
                    "best":best,"next_epoch":epoch+1,"epochs":epochs,"batch_size":batch_size},checkpoint)
        print(row,flush=True)
        if stop_after and epoch+1 >= stop_after: return
    model.load_state_dict(torch.load(out/"cifar-cnn.pt",weights_only=True))
    result = accuracy(model,xt,yt)
    (out/"cifar-test.json").write_text(json.dumps({"test":result,"best_val_accuracy":best,
        "epochs":epochs,"batch_size":batch_size,"seed":42},indent=2),encoding="utf8")
    print("Held-out test:",result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--fresh",action="store_true")
    parser.add_argument("--stop-after",type=int)
    args = parser.parse_args()
    train(args.epochs,args.batch_size,not args.fresh,args.stop_after)
