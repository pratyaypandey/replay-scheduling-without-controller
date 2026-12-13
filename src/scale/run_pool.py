#!/usr/bin/env python3
"""Multi-GPU resumable worker pool for sr_train.py.

Usage:
  python3 src/scale/run_pool.py CONFIGS.json DATA_ROOT OUT_DIR [--slots-per-gpu 4] [--gpus 0,1,2,3]

Writes OUT_DIR/<run_id>/result.json (skips if present and status=='PASS') and appends a
compact summary to OUT_DIR/summary.tsv when finished.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def worker(gpu_id, slot_id, q, data_root, out_dir, ckpt_dir, stats, lock):
    while True:
        try:
            cfg = q.get_nowait()
        except queue.Empty:
            return
        rid = cfg['run_id']
        run_dir = out_dir / rid
        res_path = run_dir / 'result.json'
        if res_path.exists():
            try:
                if json.loads(res_path.read_text()).get('status') == 'PASS':
                    with lock:
                        stats['EXISTS'] += 1
                    q.task_done()
                    continue
            except Exception:
                pass
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_run = dict(cfg)
        if 'save' in cfg_run and 'dir' not in cfg_run['save']:
            cfg_run['save'] = dict(cfg_run['save'], dir=str(ckpt_dir / rid))
        cfg_path = run_dir / 'config.json'
        cfg_path.write_text(json.dumps(cfg_run))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        t0 = time.time()
        p = subprocess.run(
            [sys.executable, str(HERE / 'sr_train.py'), str(cfg_path), str(data_root), str(res_path)],
            capture_output=True, text=True, env=env
        )
        dt = time.time() - t0
        ok = (p.returncode == 0 and res_path.exists())
        if not ok:
            (run_dir / 'FAIL.json').write_text(json.dumps({
                'returncode': p.returncode, 'gpu': gpu_id, 'tail': (p.stdout + '\n' + p.stderr)[-4000:]
            }, indent=1))
        with lock:
            stats['PASS' if ok else 'FAIL'] += 1
            done = stats['PASS'] + stats['FAIL'] + stats['EXISTS']
            elapsed = time.time() - stats['t0']
            new_done = stats['PASS'] + stats['FAIL']
            rate = new_done / max(elapsed, 1e-3)
            rem = stats['total'] - done
            eta_m = (rem / rate / 60.0) if rate > 0 else 0.0
            msg = f"[{done}/{stats['total']} | GPU{gpu_id}.{slot_id} | {dt:.1f}s | ETA {eta_m:.1f}m] {rid} -> {'PASS' if ok else 'FAIL'}"
            if ok:
                try:
                    j = json.loads(p.stdout.strip().splitlines()[-1])
                    msg += f" (stage={j['stage_average_accuracy']:.2f}, final={j['final_average_accuracy']:.2f})"
                except Exception:
                    pass
            print(msg, flush=True)
        q.task_done()


def write_summary(out_dir, cfgs):
    cols = ['run_id', 'cell', 'arm', 'benchmark', 'seed', 'stage_average_accuracy',
            'final_average_accuracy', 'wall_seconds', 'replay_mean', 'probe_forward', 'forward']
    lines = ['\t'.join(cols)]
    for cfg in cfgs:
        rp = out_dir / cfg['run_id'] / 'result.json'
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        rep_tot = sum(tr['replay_total'] for tr in r['trace'] if tr['pool'] > 0)
        upd_tot = sum(tr['steps_run'] for tr in r['trace'] if tr['pool'] > 0)
        B = cfg.get('batch', 200)
        rep_mean = rep_tot / max(1, upd_tot * B)
        lines.append('\t'.join([
            str(cfg['run_id']), str(cfg.get('cell', '')), str(cfg.get('arm', '')),
            str(cfg.get('benchmark', '')), str(cfg.get('seed', '')),
            f"{r['stage_average_accuracy']:.4f}", f"{r['final_average_accuracy']:.4f}",
            f"{r['wall_seconds']:.2f}", f"{rep_mean:.5f}",
            str(r['counts'].get('probe_forward', 0)), str(r['counts'].get('forward', 0)),
        ]))
    (out_dir / 'summary.tsv').write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('configs')
    ap.add_argument('data_root')
    ap.add_argument('out_dir')
    ap.add_argument('--slots-per-gpu', type=int, default=2)
    ap.add_argument('--gpus', default=None, help='Comma-separated GPU IDs, default all visible')
    a = ap.parse_args()

    raw = json.loads(Path(a.configs).read_text())
    cfgs = [c for x in raw for c in (x if isinstance(x, list) else [x])]
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(a.data_root) / 'ckpt'

    if a.gpus is not None:
        gpus = [int(x) for x in a.gpus.split(',') if x.strip()]
    else:
        import torch
        n = torch.cuda.device_count()
        gpus = list(range(max(1, n)))

    q = queue.Queue()
    for c in cfgs:
        q.put(c)
    stats = dict(PASS=0, FAIL=0, EXISTS=0, total=len(cfgs), t0=time.time())
    lock = threading.Lock()
    threads = []
    for g in gpus:
        for s in range(a.slots_per_gpu):
            th = threading.Thread(target=worker, args=(g, s, q, a.data_root, out_dir, ckpt_dir, stats, lock), daemon=True)
            th.start()
            threads.append(th)
    for th in threads:
        th.join()
    write_summary(out_dir, cfgs)
    print('DONE:', json.dumps({k: v for k, v in stats.items() if k != 't0'}), flush=True)


if __name__ == '__main__':
    main()
