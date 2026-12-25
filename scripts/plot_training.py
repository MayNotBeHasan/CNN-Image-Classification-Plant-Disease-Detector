"""Plot recorded CIFAR and plant training histories."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cnn_lab.data import ROOT

out=ROOT/"artifacts"


def main():
    history=json.loads((out/"cifar-history.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,("loss","accuracy")):
        for split in ("train","val"):
            ax.plot([r["epoch"] for r in history],[r[split+"_"+metric] for r in history],label=split)
        ax.set(xlabel="Epoch",ylabel=metric,title="CIFAR-10 "+metric)
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/"cifar-learning-curves.png",dpi=150); plt.close(fig)
    results=json.loads((out/"plant-results.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,result in results.items():
        h=result["history"]
        for ax,metric in zip(axes,("loss","accuracy")):
            for split,style in (("train","-"),("val","--")):
                ax.plot([r["epoch"] for r in h],[r[split+"_"+metric] for r in h],
                        style,label=name+" "+split)
    for ax,metric in zip(axes,("loss","accuracy")):
        ax.set(xlabel="Epoch",ylabel=metric,title="Plant transfer learning "+metric)
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/"plant-learning-curves.png",dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
