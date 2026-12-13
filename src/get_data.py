#!/usr/bin/env python3
"""Unified dataset downloader for all experiments (scale .npz via Hugging Face and MLP idx files).

Usage:
  python3 src/get_data.py DATA_ROOT cifar100 tiny imagenetr mnist
  python3 src/get_data.py DATA_ROOT mlp
"""
import hashlib
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MLP_IDX = {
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


def download_mlp(root: Path):
    for ds_name, (base_url, files) in MLP_IDX.items():
        d = root / ds_name
        d.mkdir(parents=True, exist_ok=True)
        for fn, digest in files.items():
            out = d / fn
            if not out.exists():
                urllib.request.urlretrieve(base_url + fn, out)
            got = hashlib.sha256(out.read_bytes()).hexdigest()
            assert got == digest, f'SHA-256 mismatch for {out}: {got} != {digest}'
            print(f'{out}: ok', flush=True)


def _to_arr_list(ds, img_col, lbl_col, rgb=True, resize=None):
    from PIL import Image

    def conv(row):
        im = row[img_col]
        if not isinstance(im, Image.Image):
            im = Image.fromarray(np.asarray(im, np.uint8))
        im = im.convert('RGB') if rgb else im.convert('L')
        if resize is not None and im.size != (resize, resize):
            im = im.resize((resize, resize), Image.BILINEAR)
        return np.asarray(im, np.uint8), int(row[lbl_col])

    xs, ys = [], []
    if resize is not None:
        with ThreadPoolExecutor(max_workers=12) as ex:
            for x, y in ex.map(conv, ds):
                xs.append(x)
                ys.append(y)
    else:
        for row in ds:
            x, y = conv(row)
            xs.append(x)
            ys.append(y)
    return np.stack(xs), np.asarray(ys, np.int64)


def build_one(root: Path, name: str):
    if name == 'mlp':
        download_mlp(root)
        return
    out = root / f'{name}.npz'
    if out.exists():
        print(f'{out}: exists', flush=True)
        return
    from datasets import load_dataset
    t0 = time.time()
    if name == 'cifar100':
        ds = load_dataset('uoft-cs/cifar100')
        xtr, ytr = _to_arr_list(ds['train'], 'img', 'fine_label', rgb=True)
        xte, yte = _to_arr_list(ds['test'], 'img', 'fine_label', rgb=True)
    elif name == 'cifar10':
        ds = load_dataset('uoft-cs/cifar10')
        xtr, ytr = _to_arr_list(ds['train'], 'img', 'label', rgb=True)
        xte, yte = _to_arr_list(ds['test'], 'img', 'label', rgb=True)
    elif name == 'mnist':
        ds = load_dataset('ylecun/mnist')
        xtr, ytr = _to_arr_list(ds['train'], 'image', 'label', rgb=False)
        xte, yte = _to_arr_list(ds['test'], 'image', 'label', rgb=False)
    elif name == 'tiny':
        ds = load_dataset('zh-plus/tiny-imagenet')
        xtr, ytr = _to_arr_list(ds['train'], 'image', 'label', rgb=True)
        xte, yte = _to_arr_list(ds['valid'], 'image', 'label', rgb=True)
    elif name == 'imagenetr':
        ds = load_dataset('axiong/imagenet-r')['test']
        wnids = sorted(set(ds['wnid']))
        w2i = {w: i for i, w in enumerate(wnids)}
        sz = int(os.environ.get('IMAGENETR_STORE_SIZE', '224'))
        from PIL import Image

        def conv_r(row):
            im = row['image']
            if not isinstance(im, Image.Image):
                im = Image.fromarray(np.asarray(im, np.uint8))
            im = im.convert('RGB')
            if im.size != (sz, sz):
                im = im.resize((sz, sz), Image.BILINEAR)
            return np.asarray(im, np.uint8), w2i[row['wnid']]

        xs, ys = [], []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for x, y in ex.map(conv_r, ds):
                xs.append(x)
                ys.append(y)
        xs = np.stack(xs)
        ys = np.asarray(ys, np.int64)
        rng = np.random.default_rng(42)
        tr_idx, te_idx = [], []
        for c in range(len(wnids)):
            idx = np.flatnonzero(ys == c)
            idx = rng.permutation(idx)
            cut = int(round(0.8 * len(idx)))
            tr_idx.append(idx[:cut])
            te_idx.append(idx[cut:])
        tr_idx = np.concatenate(tr_idx)
        te_idx = np.concatenate(te_idx)
        xtr, ytr, xte, yte = xs[tr_idx], ys[tr_idx], xs[te_idx], ys[te_idx]
    else:
        raise ValueError(f'Unknown dataset: {name}')
    np.savez(out, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    print(f'{out}: xtr={xtr.shape} ytr={len(np.unique(ytr))}cls xte={xte.shape} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        root = Path(os.environ.get('REPLAY_DATA_ROOT', Path(__file__).resolve().parents[1] / 'data'))
        names = ['cifar100', 'tiny', 'imagenetr', 'mnist']
    else:
        root = Path(sys.argv[1])
        names = sys.argv[2:] or ['cifar100', 'tiny', 'imagenetr', 'mnist']
    root.mkdir(parents=True, exist_ok=True)
    for n in names:
        build_one(root, n)
