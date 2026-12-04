#!/usr/bin/env python3
"""Download the datasets into the data root (default: data/ at the repository root).

    python3 src/get_data.py mlp                     # MNIST and Fashion-MNIST idx files for src/mlp (checked by SHA-256)
    python3 src/get_data.py scale [NAME ...]        # {cifar100,cifar10,mnist,tiny}.npz for src/scale/sr_train.py

The data root is $REPLAY_DATA_ROOT if set. Layout:
    data/mnist/*-idx?-ubyte.gz           MLP benchmarks (Rot-5, Perm-5, Het-10)
    data/fashion-mnist/*-idx?-ubyte.gz   split Fashion-MNIST
    data/<name>.npz                      runs at scale (keys xtr, ytr, xte, yte; uint8 images, int64 labels)

The .npz files are built as in src/scale/modal_app.py::prepare, which prepared the data for the runs at scale.
"""
import hashlib
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get('REPLAY_DATA_ROOT', Path(__file__).resolve().parents[1] / 'data'))
IDX = {  # SHA-256 of the files used in our runs (recorded in every MLP run summary)
    'mnist': ('https://ossci-datasets.s3.amazonaws.com/mnist/', {
        'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
        'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
        't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
        't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'}),
    'fashion-mnist': ('https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/', {
        'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84',
        'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845',
        't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073',
        't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}),
}


def mlp():
    for name, (url, files) in IDX.items():
        d = ROOT / name
        d.mkdir(parents=True, exist_ok=True)
        for f, digest in files.items():
            p = d / f
            if not p.exists():
                p.write_bytes(urllib.request.urlopen(url + f).read())
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            assert got == digest, f'{p}: sha256 {got}, expected {digest}'
        print(f'{d}: ok')


def scale(names):
    import numpy as np
    import torchvision
    raw = ROOT / 'raw'
    for name, cls in (('cifar100', torchvision.datasets.CIFAR100), ('cifar10', torchvision.datasets.CIFAR10),
                      ('mnist', torchvision.datasets.MNIST)):
        if name not in names or (ROOT / f'{name}.npz').exists():
            continue
        tr, te = cls(raw, train=True, download=True), cls(raw, train=False, download=True)
        x = lambda d: np.asarray(d.data if not hasattr(d.data, 'numpy') else d.data.numpy(), np.uint8)
        y = lambda d: np.asarray(d.targets, np.int64)
        np.savez(ROOT / f'{name}.npz', xtr=x(tr), ytr=y(tr), xte=x(te), yte=y(te))
        print(f'{ROOT / name}.npz: ok')
    if 'tiny' in names and not (ROOT / 'tiny.npz').exists():
        from PIL import Image
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('http://cs231n.stanford.edu/tiny-imagenet-200.zip').read()))
        wnids = z.read('tiny-imagenet-200/wnids.txt').decode().split()
        cid = {w: i for i, w in enumerate(sorted(wnids))}
        img = lambda p: np.asarray(Image.open(io.BytesIO(z.read(p))).convert('RGB'), np.uint8)
        xtr, ytr = [], []
        for w in sorted(wnids):
            for k in range(500):
                xtr.append(img(f'tiny-imagenet-200/train/{w}/images/{w}_{k}.JPEG')); ytr.append(cid[w])
        xte, yte = [], []
        for line in z.read('tiny-imagenet-200/val/val_annotations.txt').decode().splitlines():
            f, w = line.split('\t')[:2]
            xte.append(img(f'tiny-imagenet-200/val/images/{f}')); yte.append(cid[w])
        np.savez(ROOT / 'tiny.npz', xtr=np.stack(xtr), ytr=np.array(ytr), xte=np.stack(xte), yte=np.array(yte))
        print(f'{ROOT}/tiny.npz: ok')


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] == ['mlp']:
        mlp()
    elif sys.argv[1:2] == ['scale']:
        scale(set(sys.argv[2:]) or {'cifar100', 'cifar10', 'mnist', 'tiny'})
    else:
        sys.exit(__doc__)
