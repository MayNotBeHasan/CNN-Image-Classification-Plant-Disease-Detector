"""ResNet50 transfer learning for five tomato-leaf image classes."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from .data import ROOT, PLANT_LABELS, download, load_plants

NORMALIZE = transforms.Normalize([.485,.456,.406],[.229,.224,.225])
EVAL_TRANSFORM = transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor(),NORMALIZE])
AUG_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(128, scale=(.8,1.0)),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
    transforms.RandomAffine(0, scale=(.9,1.1)), transforms.ToTensor(), NORMALIZE])


class Leaves(Dataset):
    def __init__(self, pair, augment=False):
        self.x,self.y = pair
        self.transform = AUG_TRANSFORM if augment else EVAL_TRANSFORM

    def __len__(self): return len(self.y)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.x[i])), int(self.y[i])


def base_model():
    model = models.resnet50(weights=None)
    model.load_state_dict(torch.load(download("resnet50.pth"),map_location="cpu",weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, len(PLANT_LABELS))
    return model


def loader(pair, augment=False, shuffle=False, seed=42):
    return DataLoader(Leaves(pair,augment),batch_size=32,shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    matrix = np.zeros((5,5),dtype=int)
    loss = 0.0
    for x,y in data:
        logits = model(x)
        loss += float(nn.functional.cross_entropy(logits,y,reduction="sum"))
        np.add.at(matrix,(y.numpy(),logits.argmax(1).numpy()),1)
    return {"accuracy":float(matrix.trace()/matrix.sum()),"loss":loss/matrix.sum(),
            "confusion_matrix":matrix.tolist()}


def fit_variant(train, val, test, augment, head_epochs=3, fine_epochs=3):
    torch.manual_seed(42)
    model = base_model()
    for p in model.parameters(): p.requires_grad = False
    for p in model.fc.parameters(): p.requires_grad = True
    train_loader = loader(train,augment,True)
    val_loader = loader(val)
    optimizer = torch.optim.AdamW(model.fc.parameters(),lr=.001)
    history, best, best_state = [], -1, None
    for epoch in range(head_epochs+fine_epochs):
        if epoch == head_epochs:
            for p in model.layer4[-1].parameters(): p.requires_grad = True
            optimizer = torch.optim.AdamW(
                [{"params":model.layer4[-1].parameters(),"lr":.0001},
                 {"params":model.fc.parameters(),"lr":.0003}])
        # Keep frozen batch-normalization statistics fixed.
        model.eval()
        model.fc.train()
        if epoch >= head_epochs: model.layer4[-1].train()
        start = time.perf_counter()
        correct, loss, count = 0,0.,0
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            batch_loss = nn.functional.cross_entropy(logits,y)
            batch_loss.backward()
            optimizer.step()
            loss += float(batch_loss.detach())*len(y)
            correct += int((logits.detach().argmax(1)==y).sum())
            count += len(y)
        validation = evaluate(model,val_loader)
        history.append({"epoch":epoch+1,"train_loss":loss/count,"train_accuracy":correct/count,
                        "val_accuracy":validation["accuracy"],"val_loss":validation["loss"],
                        "seconds":round(time.perf_counter()-start,2)})
        if validation["accuracy"] > best:
            best = validation["accuracy"]
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()
                          if k.startswith(("layer4.2.","fc."))}
        print("augmented" if augment else "baseline",history[-1],flush=True)
    model.load_state_dict(best_state,strict=False)
    test_result = evaluate(model,loader(test))
    return model, {"history":history,"best_val_accuracy":best,"test":test_result}, best_state


def train_all():
    torch.set_num_threads(min(8,torch.get_num_threads()))
    train,val,test = load_plants()
    out = ROOT/"artifacts"; out.mkdir(exist_ok=True)
    results = {}
    for augment in (False,True):
        model, result, state = fit_variant(train,val,test,augment)
        label = "augmented" if augment else "baseline"
        results[label] = result
        (out/"plant-results.json").write_text(json.dumps(results,indent=2),encoding="utf8")
        if augment:
            # Store only the trained block and classifier. The backbone comes from ImageNet.
            packed = {k:(v.half() if v.is_floating_point() else v) for k,v in state.items()}
            torch.save(packed,out/"plant-resnet50-head.pt")
        print(label,"test accuracy",result["test"]["accuracy"],flush=True)


def load_trained():
    model = base_model()
    state = torch.load(ROOT/"artifacts/plant-resnet50-head.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=False)
    return model.eval()


if __name__ == "__main__":
    train_all()
