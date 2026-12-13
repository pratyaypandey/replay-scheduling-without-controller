#!/usr/bin/env python3
"""Multi-GPU runner for Hessian, EOS-trajectory, boundary-Delta, and layerwise probes."""
import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / 'src' / 'scale' / 'probe_hessian.py'


def resolve_ckpt(ckpt_root: Path, job: dict):
    d = ckpt_root / job['ckpt_run']
    if 'ckpt_file' in job:
        matches = sorted(d.glob(job['ckpt_file'] + '.pt'))
        if not matches:
            matches = sorted(d.glob(job['ckpt_file']))
        return matches[0] if matches else None
    t = job['task']; f = job['frac']
    # Find t{t}_r*.pt closest to frac * R
    cands = sorted(d.glob(f't{t}_r*.pt'))
    if not cands:
        return None
    # Parse r from filename t{t}_r{r}.pt
    def get_r(p):
        return int(p.stem.split('_r')[-1])
    max_r = max(get_r(p) for p in cands)
    target = int(round(f * max(1, max_r - (0 if f >= 1.0 else 1))))
    return min(cands, key=lambda p: abs(get_r(p) - target))


def worker(gpu_id, q, data_root, ckpt_root, out_dir, stats, lock):
    while True:
        try:
            job = q.get_nowait()
        except queue.Empty:
            return
        out_p = out_dir / f"{job['id']}.json"
        if out_p.exists():
            with lock:
                stats['EXISTS'] += 1
            q.task_done()
            continue
        ck = resolve_ckpt(ckpt_root, job)
        if ck is None:
            with lock:
                stats['SKIP'] += 1
                print(f"[SKIP] {job['id']}: ckpt missing in {ckpt_root / job['ckpt_run']}", flush=True)
            q.task_done()
            continue
        cmd = [sys.executable, str(PROBE), str(ck), str(data_root), str(out_p),
               '--k', str(job.get('k', 10)), '--n', str(job.get('n', 3000))]
        if job.get('delta_run'):
            dck = sorted((ckpt_root / job['delta_run']).glob(job['delta_file']))
            if dck:
                cmd += ['--delta-ckpt', str(dck[0])]
        if job.get('layerwise'):
            cmd += ['--layerwise']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id), OMP_NUM_THREADS='2')
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        ok = (p.returncode == 0 and out_p.exists())
        if not ok:
            (out_dir / f"{job['id']}.FAIL.txt").write_text((p.stdout + '\n' + p.stderr)[-4000:])
        with lock:
            stats['PASS' if ok else 'FAIL'] += 1
            done = stats['PASS'] + stats['FAIL'] + stats['EXISTS'] + stats['SKIP']
            print(f"[{done}/{stats['total']} | GPU{gpu_id} | {time.time()-t0:.1f}s] {job['id']} -> {'PASS' if ok else 'FAIL'}", flush=True)
        q.task_done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs_json')
    ap.add_argument('data_root')
    ap.add_argument('out_dir')
    ap.add_argument('--slots-per-gpu', type=int, default=1)
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs_json).read_text())
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(a.data_root) / 'ckpt'
    import torch
    gpus = list(range(max(1, torch.cuda.device_count())))
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    stats = dict(PASS=0, FAIL=0, EXISTS=0, SKIP=0, total=len(jobs))
    lock = threading.Lock()
    threads = []
    for g in gpus:
        for _ in range(a.slots_per_gpu):
            th = threading.Thread(target=worker, args=(g, q, a.data_root, ckpt_root, out_dir, stats, lock), daemon=True)
            th.start(); threads.append(th)
    for th in threads:
        th.join()
    print('PROBES DONE:', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
