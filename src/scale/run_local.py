#!/usr/bin/env python3
"""Run sr_train configs locally (CPU), in parallel, resumable.

  python3 src/scale/run_local.py CONFIGS.json OUT_DIR [--jobs 10]

CONFIGS.json: a list of configs, or a list of packs (lists). Each run writes OUT_DIR/<run_id>/result.json
and is skipped if it exists. Checkpoints (config 'save') go to $S4_CKPT (default ~/predictive-replay-data/ckpt)/<run_id>.
A failed run writes OUT_DIR/<run_id>/FAIL.json with the log tail (no retry).
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
CKPT = Path(os.environ.get('S4_CKPT', Path.home() / 'predictive-replay-data' / 'ckpt'))
DATA = os.environ.get('S4_DATA', str(Path.home() / 'predictive-replay-data'))


def one(cfg, out):
    res = out / cfg['run_id'] / 'result.json'
    if res.exists():
        return cfg['run_id'], 'EXISTS'
    res.parent.mkdir(parents=True, exist_ok=True)
    if 'save' in cfg:
        cfg = dict(cfg, save=dict(cfg['save'], dir=str(CKPT / cfg['run_id'])))
    cp = res.parent / 'config.json'; cp.write_text(json.dumps(cfg))
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    p = subprocess.run([sys.executable, '-c', 'import torch; torch.set_num_threads(1); import runpy, sys; '
                        f'sys.argv = ["sr_train.py", {str(cp)!r}, {DATA!r}, {str(res)!r}]; '
                        f'sys.path.insert(0, {str(HERE)!r}); runpy.run_path({str(HERE / "sr_train.py")!r}, run_name="__main__")'],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0 or not res.exists():
        (res.parent / 'FAIL.json').write_text(json.dumps({'returncode': p.returncode, 'tail': (p.stdout + p.stderr)[-3000:]}))
        return cfg['run_id'], 'FAIL'
    return cfg['run_id'], 'PASS'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('configs'); ap.add_argument('out'); ap.add_argument('--jobs', type=int, default=10)
    a = ap.parse_args()
    cfgs = json.loads(Path(a.configs).read_text())
    cfgs = [c for x in cfgs for c in (x if isinstance(x, list) else [x])]
    out = Path(a.out)
    with ThreadPoolExecutor(a.jobs) as ex:
        n = dict(PASS=0, FAIL=0, EXISTS=0)
        for i, (rid, st) in enumerate(ex.map(lambda c: one(c, out), cfgs)):
            n[st] += 1
            if st == 'FAIL' or (i + 1) % 50 == 0:
                print(i + 1, rid, st, flush=True)
    print(json.dumps(n))


if __name__ == '__main__':
    main()
