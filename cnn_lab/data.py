"""Prepare reproducible local caches from public parquet datasets."""
from pathlib import Path
from urllib.request import urlretrieve
from hashlib import sha256, file_digest
from io import BytesIO
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
SOURCES = {
    "cifar-train.parquet": ("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet", "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"),
    "cifar-test.parquet": ("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet", "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"),
    "tomato.parquet": ("https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease/resolve/main/data/train-00000-of-00001.parquet", "d6c088e6f45fbc4ee1fe730951e2b2e2824b2324ae5396861dfb945e29aea387"),
    "resnet50.pth": ("https://download.pytorch.org/models/resnet50-11ad3fa6.pth", "11ad3fa6"),
}
CIFAR_LABELS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
PLANT_LABELS = ["Bacterial Spot", "Early Blight", "Healthy", "Late Blight", "Leaf Mold"]


def download(name):
    CACHE.mkdir(exist_ok=True)
    path = CACHE/name
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        urlretrieve(SOURCES[name][0], partial)
        partial.replace(path)
    expected = SOURCES[name][1]
    if expected:
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if not digest.startswith(expected):
            raise ValueError(f"Checksum mismatch for {name}. Remove the cached file and retry.")
    return path


def read_parquet(path, image_column, size, selected=None, per_class=None):
    import pyarrow.parquet as pq
    images, labels = [], []
    seen = set()
    counts = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=[image_column, "label"]):
        for row in batch.to_pylist():
            label = int(row["label"])
            if selected is not None and label not in selected:
                continue
            if per_class and counts.get(label, 0) >= per_class:
                continue
            raw = row[image_column]["bytes"]
            digest = sha256(raw).digest()
            if selected is not None and digest in seen:
                continue
            seen.add(digest)
            with Image.open(BytesIO(raw)) as im:
                image = np.asarray(im.convert("RGB").resize((size,size), Image.Resampling.BILINEAR))
            images.append(image)
            labels.append(selected.index(label) if selected is not None else label)
            counts[label] = counts.get(label, 0) + 1
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def split_by_class(labels, train_fraction, val_fraction, seed=42):
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == label))
        a, b = int(len(idx)*train_fraction), int(len(idx)*(train_fraction+val_fraction))
        train.extend(idx[:a]); val.extend(idx[a:b]); test.extend(idx[b:])
    return tuple(rng.permutation(i) for i in (train,val,test))


def load_cifar():
    CACHE.mkdir(exist_ok=True)
    cache = CACHE/"cifar-arrays.npz"
    if not cache.exists():
        x,y = read_parquet(download("cifar-train.parquet"), "img", 32)
        xt,yt = read_parquet(download("cifar-test.parquet"), "img", 32)
        np.savez_compressed(cache, x=x,y=y,xt=xt,yt=yt)
    with np.load(cache) as a:
        x,y,xt,yt = (a[k] for k in ("x","y","xt","yt"))
    train,val,_ = split_by_class(y, .9, .1)
    # Rounding can put a few examples in the unused third partition.
    return (x[train],y[train]), (x[val],y[val]), (xt,yt)


def load_plants():
    CACHE.mkdir(exist_ok=True)
    cache = CACHE/"tomato-arrays.npz"
    if not cache.exists():
        x,y = read_parquet(download("tomato.parquet"), "image", 128,
                            selected=[0,1,2,3,4], per_class=500)
        np.savez_compressed(cache, x=x,y=y)
    with np.load(cache) as a:
        x,y = a["x"],a["y"]
    train,val,test = split_by_class(y, .7, .15)
    return (x[train],y[train]), (x[val],y[val]), (x[test],y[test])
