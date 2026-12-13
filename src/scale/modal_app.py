"""Modal fan-out for the ramp-suffices batch.

  modal run src/scale/modal_app.py::prepare              # datasets -> volume, once
  modal run --detach src/scale/modal_app.py::launch --wave W   # experiments/ramp-suffices/configs/W.json (from build.py)

Each config list entry is a *pack*: configs that share one GPU, run as concurrent processes.
A run writes /vol/out/<run_id>.json; an existing output is skipped, so a retried container only
redoes unfinished runs. A training error is caught and written as a FAIL record (no retry);
Modal's single automatic retry therefore fires only on infrastructure failures.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App('ramp-suffices')
vol = modal.Volume.from_name('ramp-suffices', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.5.1', 'torchvision==0.20.1', 'numpy==2.1.3', 'pyarrow==18.1.0', 'pillow==11.0.0')
         .add_local_file(Path(__file__).parent / 'sr_train.py', '/root/sr_train.py'))
GPU = os.environ.get('RS_GPU', 'L4')


@app.function(image=image, volumes={'/vol': vol}, timeout=3600, cpu=8, memory=16384)
def prepare(only: str = ''):
    import io
    import urllib.request
    import zipfile
    import numpy as np
    import torchvision
    root = Path('/vol/data'); root.mkdir(parents=True, exist_ok=True); raw = Path('/tmp/raw')
    for name, cls in (('cifar100', torchvision.datasets.CIFAR100), ('cifar10', torchvision.datasets.CIFAR10), ('mnist', torchvision.datasets.MNIST)):
        if (root / f'{name}.npz').exists() or (only and only != name):
            continue
        tr, te = cls(raw, train=True, download=True), cls(raw, train=False, download=True)
        x = lambda d: np.asarray(d.data if not hasattr(d.data, 'numpy') else d.data.numpy(), np.uint8)
        y = lambda d: np.asarray(d.targets, np.int64)
        np.savez(root / f'{name}.npz', xtr=x(tr), ytr=y(tr), xte=x(te), yte=y(te))
    if not (root / 'tiny.npz').exists() and only in ('', 'tiny'):
        from PIL import Image
        data = urllib.request.urlopen('http://cs231n.stanford.edu/tiny-imagenet-200.zip').read()
        z = zipfile.ZipFile(io.BytesIO(data))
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
        np.savez(root / 'tiny.npz', xtr=np.stack(xtr), ytr=np.array(ytr), xte=np.stack(xte), yte=np.array(yte))
    vol.commit()
    return {p.name: p.stat().st_size for p in root.glob('*.npz')}


def _resolve(cfg):
    """Fill run-time inputs. frozen_from: another run's realized replay counts (item K).
    smart_selected: the item-L selection rule applied to its 20 selection runs. Both wait for
    their inputs (same workspace volume) for up to 60 minutes."""
    s = cfg['schedule']
    if s['kind'] not in ('frozen_from', 'smart_selected'):
        return cfg
    for _ in range(360):
        vol.reload()
        if s['kind'] == 'frozen_from':
            src = Path('/vol/out') / f"{s['source']}.json"
            if src.exists():
                r = json.loads(src.read_text())
                counts = {str(t['task']): t['replay'] for t in r['trace'] if t['pool']}
                return dict(cfg, schedule=dict(kind='frozen', counts=counts, source=s['source']))
        else:
            rs = [json.loads(Path('/vol/out', f'{i}.json').read_text()) for i in s['selection_runs'] if Path('/vol/out', f'{i}.json').exists()]
            if len(rs) == len(s['selection_runs']):
                best = max(rs, key=lambda r: (r['stage_average_accuracy'], -r['config']['schedule']['gamma'], -r['config']['schedule']['drho']))
                g, d = best['config']['schedule']['gamma'], best['config']['schedule']['drho']
                return dict(cfg, schedule=dict(s['base'], gamma=g, drho=d, selected_from=best['config']['run_id']))
        time.sleep(10)
    raise RuntimeError(f"inputs for {cfg['run_id']} never appeared")


def _one(cfg):
    out = Path('/vol/out') / f"{cfg['run_id']}.json"
    if out.exists():
        return {'run_id': cfg['run_id'], 'status': 'EXISTS'}
    if Path('/vol/STOP').exists() and cfg.get('tier', 1) > 1:
        return {'run_id': cfg['run_id'], 'status': 'SKIPPED_STOP'}
    cp = Path('/tmp') / f"{cfg['run_id']}.cfg.json"; cp.write_text(json.dumps(cfg))
    log = Path('/vol/logs') / f"{cfg['run_id']}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as fh:
        p = subprocess.Popen([sys.executable, '/root/sr_train.py', str(cp), '/vol/data', str(out)], stdout=fh, stderr=subprocess.STDOUT)
    return p


@app.function(image=image, volumes={'/vol': vol}, timeout=3600, cpu=8, memory=16384)
def prepare_hf(name: str):
    """CIFAR from the Hugging Face mirror (uoft-cs), same images and labels as the Toronto tarball."""
    import io
    import urllib.request
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    root = Path('/vol/data'); root.mkdir(parents=True, exist_ok=True)
    if (root / f'{name}.npz').exists():
        return 'exists'
    label = 'fine_label' if name == 'cifar100' else 'label'
    out = {}
    for split, key in (('train', 'tr'), ('test', 'te')):
        sub = 'plain_text' if name == 'cifar10' else name
        url = f'https://huggingface.co/datasets/uoft-cs/{name}/resolve/main/{sub}/{split}-00000-of-00001.parquet'
        t = pq.read_table(io.BytesIO(urllib.request.urlopen(url).read())).to_pydict()
        out['x' + key] = np.stack([np.asarray(Image.open(io.BytesIO(d['bytes'])).convert('RGB'), np.uint8) for d in t['img']])
        out['y' + key] = np.asarray(t[label], np.int64)
    np.savez(root / f'{name}.npz', **out); vol.commit()
    return {k: v.shape for k, v in out.items()}


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=4 * 3600, cpu=4, memory=32768,
              retries=modal.Retries(max_retries=1, initial_delay=5.0), single_use_containers=True)
def run_pack(pack):
    vol.reload()   # each input gets a fresh container (single_use_containers); nothing is open yet
    start = time.time()
    # Resolve run-time inputs for the whole pack first: vol.reload() fails once a run has a log open.
    pack = [_resolve(cfg) for cfg in pack]
    procs = [(cfg, _one(cfg)) for cfg in pack]
    results = []
    for cfg, p in procs:
        if isinstance(p, dict):
            results.append(p); continue
        cfg = json.loads((Path('/tmp') / f"{cfg['run_id']}.cfg.json").read_text())
        code = p.wait()
        out = Path('/vol/out') / f"{cfg['run_id']}.json"
        if code != 0 or not out.exists():
            fail = Path('/vol/fail') / f"{cfg['run_id']}.json"; fail.parent.mkdir(parents=True, exist_ok=True)
            fail.write_text(json.dumps({'status': 'FAIL', 'config': cfg, 'returncode': code}))
            results.append({'run_id': cfg['run_id'], 'status': 'FAIL', 'returncode': code})
        else:
            r = json.loads(out.read_text())
            results.append({'run_id': cfg['run_id'], 'status': 'PASS', 'stage': r['stage_average_accuracy'], 'final': r['final_average_accuracy']})
        vol.commit()
    return {'pack_seconds': time.time() - start, 'gpu': GPU, 'results': results}


@app.function(image=image, gpu=GPU, timeout=600)
def hold(seconds: int):
    t = time.time(); time.sleep(seconds); return t


@app.local_entrypoint()
def launch(wave: str):
    packs = json.loads(Path(f'experiments/ramp-suffices/configs/{wave}.json').read_text())
    t = time.time()
    for r in run_pack.map(packs, return_exceptions=True):
        print(json.dumps(r if not isinstance(r, Exception) else {'error': repr(r)}), flush=True)
    print(json.dumps({'wave': wave, 'wall_seconds': time.time() - t}), flush=True)


@app.local_entrypoint()
def concurrency(n: int = 60, seconds: int = 90):
    starts = list(hold.map([seconds] * n))
    starts.sort(); t0 = starts[0]
    print(json.dumps({'n': n, 'start_offsets': [round(s - t0, 1) for s in starts]}))
