"""Modal fan-out for the Section 4 GPU runs (H checkpoints and Hessians, C, W anchors, F, N).

  modal run src/scale/modal_s4.py::prepare                         # CIFAR-100 -> volume 'section4', once
  modal run --detach src/scale/modal_s4.py::launch --path P.json   # P: list of packs (lists of run configs)
  modal run --detach src/scale/modal_s4.py::hess --path P.json     # P: list of [ckpt_rel, out_rel, extra_args]
  modal run src/scale/modal_s4.py::pull --prefix out/C --dest experiments/section4/C/runs   # copy result files locally

A run writes /vol/out/<run_id>/result.json and is skipped if that file exists. A training error is
written to /vol/fail/<run_id>.json (no retry); Modal's single retry covers infrastructure failures.
Run configs may carry schedule kind 'frozen_from' (another run's realized replay counts).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App('section4')
vol = modal.Volume.from_name('section4', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.5.1', 'torchvision==0.20.1', 'numpy==2.1.3', 'pyarrow==18.1.0', 'pillow==11.0.0', 'scipy==1.14.1')
         .add_local_file(HERE / 'sr_train.py', '/root/s4/sr_train.py')
         .add_local_file(HERE / 'hessian.py', '/root/s4/hessian.py')
         .add_local_file(HERE / 'noise.py', '/root/s4/noise.py'))
GPU = os.environ.get('S4_GPU', 'A100-40GB')


@app.function(image=image, volumes={'/vol': vol}, timeout=3600, cpu=8, memory=16384)
def prepare_hf(name: str = 'cifar100'):
    """CIFAR from the Hugging Face mirror (uoft-cs); same as src/scale/modal_app.py::prepare_hf."""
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


def _out(cfg):
    return Path('/vol/out') / cfg['run_id'] / 'result.json'


def _resolve(cfg):
    s = cfg['schedule']
    if s['kind'] != 'frozen_from':
        return cfg
    for _ in range(720):
        vol.reload()
        src = Path('/vol/out') / s['source'] / 'result.json'
        if src.exists():
            r = json.loads(src.read_text())
            counts = {str(t['task']): t['replay'] for t in r['trace'] if t['pool']}
            return dict(cfg, schedule=dict(kind='frozen', counts=counts, source=s['source']))
        time.sleep(10)
    raise RuntimeError(f"source for {cfg['run_id']} never appeared")


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=6 * 3600, cpu=8, memory=65536,
              retries=modal.Retries(max_retries=1, initial_delay=5.0), single_use_containers=True)
def run_pack(pack):
    vol.reload()
    start = time.time()
    todo = [c for c in pack if not _out(c).exists()]
    done = [{'run_id': c['run_id'], 'status': 'EXISTS'} for c in pack if _out(c).exists()]
    todo = [_resolve(c) for c in todo]
    procs = []
    for cfg in todo:
        if 'save' in cfg:
            cfg = dict(cfg, save=dict(cfg['save'], dir=f"/vol/ckpt/{cfg['run_id']}"))
        cp = Path('/tmp') / f"{cfg['run_id']}.cfg.json"; cp.write_text(json.dumps(cfg))
        log = Path('/vol/logs') / f"{cfg['run_id']}.log"; log.parent.mkdir(parents=True, exist_ok=True)
        fh = log.open('a')
        procs.append((cfg, subprocess.Popen([sys.executable, '/root/s4/sr_train.py', str(cp), '/vol/data', str(_out(cfg))],
                                            stdout=fh, stderr=subprocess.STDOUT), fh))
    results = list(done)
    for cfg, p, fh in procs:
        code = p.wait(); fh.close()
        if code != 0 or not _out(cfg).exists():
            fail = Path('/vol/fail') / f"{cfg['run_id']}.json"; fail.parent.mkdir(parents=True, exist_ok=True)
            fail.write_text(json.dumps({'status': 'FAIL', 'config': cfg, 'returncode': code}))
            results.append({'run_id': cfg['run_id'], 'status': 'FAIL', 'returncode': code})
        else:
            r = json.loads(_out(cfg).read_text())
            results.append({'run_id': cfg['run_id'], 'status': 'PASS', 'stage': r['stage_average_accuracy'], 'final': r['final_average_accuracy']})
        vol.commit()
    return {'pack_seconds': time.time() - start, 'gpu': GPU, 'results': results}


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=4 * 3600, cpu=8, memory=65536,
              retries=modal.Retries(max_retries=1, initial_delay=5.0), single_use_containers=True)
def hessian_job(job):
    ckpt, out, extra = job
    vol.reload()
    if Path('/vol', out).exists():
        return {'out': out, 'status': 'EXISTS'}
    t = time.time()
    p = subprocess.run([sys.executable, '/root/s4/hessian.py', f'/vol/{ckpt}', '/vol/data', f'/vol/{out}', *extra],
                       capture_output=True, text=True)
    vol.commit()
    return {'out': out, 'returncode': p.returncode, 'seconds': time.time() - t, 'tail': (p.stdout + p.stderr)[-2000:]}


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=4 * 3600, cpu=8, memory=65536,
              retries=modal.Retries(max_retries=1, initial_delay=5.0), single_use_containers=True)
def noise_job(job):
    args, out = job
    vol.reload()
    if Path('/vol', out).exists():
        return {'out': out, 'status': 'EXISTS'}
    t = time.time()
    p = subprocess.run([sys.executable, '/root/s4/noise.py', *args, f'/vol/{out}'], capture_output=True, text=True)
    vol.commit()
    return {'out': out, 'returncode': p.returncode, 'seconds': time.time() - t, 'tail': (p.stdout + p.stderr)[-2000:]}


@app.function(image=image, volumes={'/vol': vol}, timeout=600)
def read_files(prefix: str, suffixes: str = '.json'):
    vol.reload()
    suf = tuple(suffixes.split(','))
    return {str(p.relative_to('/vol')): p.read_bytes() for p in Path('/vol', prefix).rglob('*') if p.is_file() and p.suffix in suf}


def _stream(fn, items):
    t = time.time()
    for r in fn.map(items, return_exceptions=True):
        print(json.dumps(r if not isinstance(r, Exception) else {'error': repr(r)}), flush=True)
    print(json.dumps({'n': len(items), 'wall_seconds': time.time() - t}), flush=True)


@app.local_entrypoint()
def prepare():
    print(prepare_hf.remote('cifar100'))


@app.local_entrypoint()
def launch(path: str):
    _stream(run_pack, json.loads(Path(path).read_text()))


@app.local_entrypoint()
def hess(path: str):
    _stream(hessian_job, json.loads(Path(path).read_text()))


@app.local_entrypoint()
def noise(path: str):
    _stream(noise_job, json.loads(Path(path).read_text()))


@app.local_entrypoint()
def pull(prefix: str, dest: str, suffixes: str = '.json'):
    files = read_files.remote(prefix, suffixes)
    for rel, data in files.items():
        p = Path(dest) / Path(rel).relative_to(prefix); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
    print(f'{len(files)} files -> {dest}')
