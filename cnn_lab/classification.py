"""Week 2 assignment experiments and a fully connected MNIST classifier."""
import json
import hashlib
from urllib.request import urlretrieve
import numpy as np
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from .data import ROOT, CACHE


def metrics(y, predicted, average="binary"):
    return {"accuracy":float(accuracy_score(y,predicted)),
            "precision":float(precision_score(y,predicted,average=average,zero_division=0)),
            "recall":float(recall_score(y,predicted,average=average,zero_division=0)),
            "confusion_matrix":confusion_matrix(y,predicted).tolist()}


def moons_experiment():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    x,y = make_moons(n_samples=1500,noise=.18,random_state=42)
    xt,xrest,yt,yrest = train_test_split(x,y,test_size=.3,stratify=y,random_state=42)
    xv,xs,yv,ys = train_test_split(xrest,yrest,test_size=.5,stratify=yrest,random_state=42)
    xt,xv,xs = [torch.tensor(a,dtype=torch.float32) for a in (xt,xv,xs)]
    yt,yv,ys = [torch.tensor(a,dtype=torch.long) for a in (yt,yv,ys)]
    configs = [("linear",0,.01),("mlp16-lr001",16,.01),("mlp16-lr010",16,.1),
               ("mlp64-lr001",64,.01),("mlp64-lr010",64,.1)]
    results, models = {}, {}
    for name,width,lr in configs:
        torch.manual_seed(42)
        model = nn.Linear(2,2) if not width else nn.Sequential(
            nn.Linear(2,width),nn.ReLU(),nn.Linear(width,2))
        opt = torch.optim.Adam(model.parameters(),lr=lr)
        for _ in range(150):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xt),yt)
            loss.backward(); opt.step()
        with torch.no_grad(): pred = model(xv).argmax(1).numpy()
        results[name] = {"hidden_size":width,"learning_rate":lr,"validation":metrics(yv.numpy(),pred)}
        models[name] = model
    best = max(results,key=lambda n: results[n]["validation"]["accuracy"])
    with torch.no_grad(): pred = models[best](xs).argmax(1).numpy()
    results["selected"] = {"name":best,"test":metrics(ys.numpy(),pred)}
    out = ROOT/"artifacts"; out.mkdir(exist_ok=True)
    (out/"moons-results.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    xx,yy = np.meshgrid(np.linspace(x[:,0].min()-.3,x[:,0].max()+.3,200),
                        np.linspace(x[:,1].min()-.3,x[:,1].max()+.3,200))
    grid = torch.tensor(np.c_[xx.ravel(),yy.ravel()],dtype=torch.float32)
    for ax,name in zip(axes,("linear",best)):
        with torch.no_grad(): z = models[name](grid).argmax(1).numpy().reshape(xx.shape)
        ax.contourf(xx,yy,z,alpha=.25,cmap="coolwarm")
        ax.scatter(xv[:,0],xv[:,1],c=yv,cmap="coolwarm",s=9)
        ax.set_title(name+" | validation")
    fig.tight_layout(); fig.savefig(out/"moons-boundaries.png",dpi=150); plt.close(fig)
    return results


def mnist_experiment():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CACHE.mkdir(exist_ok=True)
    path = CACHE/"mnist.npz"
    if not path.exists():
        urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1":
        raise ValueError("MNIST checksum mismatch.")
    with np.load(path) as data:
        x,y,xt,yt = (data[k] for k in ("x_train","y_train","x_test","y_test"))
    x = torch.from_numpy(x.reshape(-1,784)).float()/255
    xt = torch.from_numpy(xt.reshape(-1,784)).float()/255
    y,yt = torch.from_numpy(y).long(),torch.from_numpy(yt).long()
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(42)
    order = torch.randperm(len(y),generator=torch.Generator().manual_seed(42))
    train,val = order[:55000],order[55000:]
    model = nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    history = []
    gen = torch.Generator().manual_seed(42)
    for epoch in range(12):
        model.train()
        for idx in train[torch.randperm(len(train),generator=gen)].split(256):
            opt.zero_grad(); loss = nn.functional.cross_entropy(model(x[idx]),y[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x[val])
            history.append({"epoch":epoch+1,"val_loss":float(nn.functional.cross_entropy(logits,y[val])),
                            "val_accuracy":float((logits.argmax(1)==y[val]).float().mean())})
    with torch.no_grad(): predicted = model(xt).argmax(1).numpy()
    result = metrics(yt.numpy(),predicted,average="macro")
    result["history"] = history
    out = ROOT/"artifacts"; out.mkdir(exist_ok=True)
    torch.save(model.state_dict(),out/"mnist-fc.pt")
    (out/"mnist-results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    matrix = np.asarray(result["confusion_matrix"])
    fig,ax = plt.subplots(figsize=(6,5)); im=ax.imshow(matrix,cmap="Blues")
    ax.set(xlabel="Predicted",ylabel="Actual",title="MNIST test confusion matrix",
           xticks=range(10),yticks=range(10))
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/"mnist-confusion.png",dpi=150); plt.close(fig)
    wrong = np.flatnonzero(predicted != yt.numpy())
    rng = np.random.default_rng(42)
    examples = rng.choice(wrong,min(8,len(wrong)),replace=False)
    fig,axes = plt.subplots(2,4,figsize=(8,4.5))
    errors = []
    for ax,i in zip(axes.flat,examples):
        ax.imshow(xt[i].reshape(28,28),cmap="gray")
        ax.set_title(f"Actual {yt[i]} | Pred {predicted[i]}",fontsize=9); ax.axis("off")
        errors.append({"index":int(i),"actual":int(yt[i]),"predicted":int(predicted[i])})
    fig.tight_layout(); fig.savefig(out/"mnist-errors.png",dpi=150); plt.close(fig)
    (out/"mnist-errors.json").write_text(json.dumps(errors,indent=2),encoding="utf8")
    print("MNIST test accuracy",result["accuracy"],"errors",len(wrong),flush=True)
    return result


if __name__ == "__main__":
    moons_experiment()
    mnist_experiment()
