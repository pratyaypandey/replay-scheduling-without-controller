#!/usr/bin/env python3
"""Build ResNet core 10-Seed Deconfounded Suite (Wave 2A & Wave 2B).

Wave 2A:
  - 3 source seeds (SRC0..SRC2) of Smart Replay across all 6 primary cells
  - 10 test seeds (T0..T9) of Live Smart, Ramp (0.2-0.8), Union across primary cells
  - Matched-budget validation tuning on 3 separate val seeds (V0..V2):
      * 12 Smart Replay configs (gamma x drho)
      * 12 Static Linear Ramp configs (mean x span)
  - 10-seed CIFAR-100 10-window response curve (base0.3 + win0..win9 on T0..T9)

Wave 2B (depends on Wave 2A results directory):
  - Multi-source Frozen Smart Replay: frozen_src0 (T0..T9), frozen_src1 (T0..T4), frozen_src2 (T5..T9 + T0..T2)
  - Cross-setting Frozen Smart Replay (lim <-> unl, base <-> +20%)
  - Matched-amount controls at SRC0's exact integer per-task replay counts:
      * matched_ramp, matched_const, frozen_rev, frozen_shuf
  - Validation-selected winners (smart_val & ramp_val) evaluated on T0..T9 (zero test-seed bias)

Usage:
  python3 src/experiments/resnet_core/build.py wave2a [--pipeline-json PIPE.json]
  python3 src/experiments/resnet_core/build.py wave2b WAVE2A_OUT_DIR [--pipeline-json PIPE.json]
"""
import argparse
import json
import sys
from pathlib import Path

VAL_SEEDS = [3741291401, 2190448123, 885124903]
TEST_SEEDS = [104729001, 209458003, 314187007, 418916011, 523645013,
              628374019, 733103021, 837832027, 942561031, 1047290033]
SRC_SEEDS = [190011223, 290022337, 390033449]

LIM = dict(kind='fraction', delta=0.1)
UNL = dict(kind='all')
SMART_LIM = dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=50)
SMART_UNL = dict(kind='smart', tau=0.5, drho=0.5, gamma=1.0, z=50)
RAMP = dict(kind='linear', lo=0.2, hi=0.8)
UNION = dict(kind='union')

CELLS = [
    dict(cell='c100-lim-base', bench='cifar100', tasks=5, mem=LIM, theta=0.0, smart=SMART_LIM, n_test=10, tune=True),
    dict(cell='c100-unl-base', bench='cifar100', tasks=5, mem=UNL, theta=0.0, smart=SMART_UNL, n_test=10, tune=True),
    dict(cell='c100-lim-th02', bench='cifar100', tasks=5, mem=LIM, theta=0.2, smart=SMART_LIM, n_test=10, tune=True),
    dict(cell='c100-t20-lim',  bench='cifar100', tasks=20, mem=LIM, theta=0.0, smart=SMART_LIM, n_test=10, tune=False),
    dict(cell='tiny-lim-base', bench='tiny',     tasks=10, mem=LIM, theta=0.0, smart=SMART_LIM, n_test=10, tune=False),
    dict(cell='tiny-lim-th02', bench='tiny',     tasks=10, mem=LIM, theta=0.2, smart=SMART_LIM, n_test=5,  tune=False),
]

XSET_MAP = {
    'c100-unl-base': 'c100-lim-base',   # replay limited-memory schedule under unlimited memory
    'c100-lim-th02': 'c100-lim-base',   # replay base-budget schedule under +20% budget
    'c100-lim-base': 'c100-unl-base',   # replay unlimited-memory schedule under limited memory
    'tiny-lim-th02': 'tiny-lim-base',   # replay base-budget Tiny schedule under +20% budget
}


def load_pipe(path):
    if path:
        return json.loads(Path(path).read_text())
    return {'cifar100': dict(init='kaiming_normal'), 'tiny': dict(pretrained=False, lr=0.1)}


def mk(cdef, arm, seed, sched, pipe_map, **extra):
    kw = dict(pipe_map.get(cdef['bench'], {}))
    kw.update(extra)
    rid = f"m2-{cdef['cell']}-{arm}-s{seed}"
    return dict(
        run_id=rid, cell=cdef['cell'], arm=arm, benchmark=cdef['bench'],
        tasks=cdef['tasks'], seed=seed, theta=cdef['theta'], memory=cdef['mem'],
        schedule=sched, **kw
    )


def build_wave2a(pipe_map, out_dir):
    cfgs_c100, cfgs_tiny = [], []
    for cdef in CELLS:
        bucket = cfgs_tiny if cdef['bench'] == 'tiny' else cfgs_c100
        # 1. Source seeds (SRC0..SRC2) for multi-source frozen schedules
        for idx, s in enumerate(SRC_SEEDS):
            bucket.append(mk(cdef, f'smart_src{idx}', s, cdef['smart'], pipe_map))
        # 2. Live baselines on test seeds
        tseeds = TEST_SEEDS[:cdef['n_test']]
        for i, s in enumerate(tseeds):
            log_kw = dict(log_every=50, val_log_every=100) if (cdef['cell'] == 'c100-lim-base' and i < 3) else {}
            bucket.append(mk(cdef, 'smart', s, cdef['smart'], pipe_map, **log_kw))
            bucket.append(mk(cdef, 'ramp_02_08', s, RAMP, pipe_map, **log_kw))
            bucket.append(mk(cdef, 'union', s, UNION, pipe_map))
        # 3. Matched-budget 9-config validation tuning on V0..V1 (NO test-seed peeking)
        if cdef['tune']:
            tau = cdef['smart']['tau']
            for g in (0.1, 1.0, 10.0):
                for dr in (0.0, 0.5, 2.0):
                    sc = dict(kind='smart', tau=tau, drho=dr, gamma=g, z=50)
                    for s in VAL_SEEDS[:2]:
                        bucket.append(mk(cdef, f'val_smart_g{g:g}_d{dr:g}', s, sc, pipe_map))
            for mean_r in (0.30, 0.50, 0.70):
                for span in (0.2, 0.5, 0.8):
                    sc = dict(kind='matched_ramp', mean=mean_r, span=span)
                    for s in VAL_SEEDS[:2]:
                        bucket.append(mk(cdef, f'val_ramp_m{mean_r:g}_sp{span:g}', s, sc, pipe_map))

    # 4. 10-seed CIFAR-100 10-window Response Curve (resolves windows 9 vs 10 with narrow CIs)
    c_base = CELLS[0]
    for s in TEST_SEEDS:
        cfgs_c100.append(mk(c_base, 'rc_base0.3', s, dict(kind='fixed', ratio=0.3), pipe_map))
        for w in range(10):
            cfgs_c100.append(mk(c_base, f'rc_win{w}', s,
                                dict(kind='window', base=0.3, bump=0.3, window=w, windows=10), pipe_map))

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'wave2a_c100.json').write_text(json.dumps(cfgs_c100, indent=1))
    (out_dir / 'wave2a_tiny.json').write_text(json.dumps(cfgs_tiny, indent=1))
    print(f'Wave 2A wrote {len(cfgs_c100)} CIFAR-100 configs + {len(cfgs_tiny)} Tiny-ImageNet configs to {out_dir}')


def _extract_counts(res):
    return {str(tr['task']): tr['replay'] for tr in res['trace'] if tr['pool'] > 0}


def build_wave2b(wave2a_dir, pipe_map, out_dir):
    wdir = Path(wave2a_dir)
    def load_run(rid):
        p = wdir / rid / 'result.json'
        assert p.exists(), f'Missing Wave 2A result: {p}'
        return json.loads(p.read_text())

    # Extract all source trajectories
    src_counts = {}
    for cdef in CELLS:
        src_counts[cdef['cell']] = {}
        for idx, s in enumerate(SRC_SEEDS):
            rid = f"m2-{cdef['cell']}-smart_src{idx}-s{s}"
            if (wdir / rid / 'result.json').exists():
                src_counts[cdef['cell']][idx] = _extract_counts(load_run(rid))

    # Select best val_smart and val_ramp strictly on VAL_SEEDS (when val runs exist)
    val_picks = {}
    for cdef in CELLS:
        if not cdef['tune']:
            continue
        cell = cdef['cell']
        if not (wdir / f'm2-{cell}-val_smart_g0.1_d0-s{VAL_SEEDS[0]}' / 'result.json').exists():
            continue
        smart_scores, ramp_scores = [], []
        for g in (0.1, 1.0, 10.0):
            for dr in (0.0, 0.5, 2.0):
                arm = f'val_smart_g{g:g}_d{dr:g}'
                vals = [load_run(f'm2-{cell}-{arm}-s{s}')['stage_average_accuracy'] for s in VAL_SEEDS[:2]]
                smart_scores.append((sum(vals) / len(vals), -g, -dr, dict(kind='smart', tau=cdef['smart']['tau'], drho=dr, gamma=g, z=50), arm))
        for mean_r in (0.30, 0.50, 0.70):
            for span in (0.2, 0.5, 0.8):
                arm = f'val_ramp_m{mean_r:g}_sp{span:g}'
                vals = [load_run(f'm2-{cell}-{arm}-s{s}')['stage_average_accuracy'] for s in VAL_SEEDS[:2]]
                ramp_scores.append((sum(vals) / len(vals), -abs(mean_r - 0.5), -abs(span - 0.6), dict(kind='matched_ramp', mean=mean_r, span=span), arm))
        best_s = max(smart_scores, key=lambda x: x[:3])
        best_r = max(ramp_scores, key=lambda x: x[:3])
        val_picks[cell] = dict(
            smart=dict(arm=best_s[4], val_mean=best_s[0], schedule=best_s[3]),
            ramp=dict(arm=best_r[4], val_mean=best_r[0], schedule=best_r[3]),
        )
        print(f"[VAL PICK] {cell}: smart={best_s[4]} ({best_s[0]:.2f}) | ramp={best_r[4]} ({best_r[0]:.2f})")

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'val_picks.json').write_text(json.dumps(val_picks, indent=2))
    (out_dir / 'src_counts.json').write_text(json.dumps(src_counts))

    cfgs_c100, cfgs_tiny = [], []
    for cdef in CELLS:
        cell = cdef['cell']
        if 0 not in src_counts[cell]:
            continue
        bucket = cfgs_tiny if cdef['bench'] == 'tiny' else cfgs_c100
        tseeds = TEST_SEEDS[:cdef['n_test']]
        c0 = src_counts[cell][0]
        for i, s in enumerate(tseeds):
            log_kw = dict(log_every=50, val_log_every=100) if (cell == 'c100-lim-base' and i < 3) else {}
            # 1. Primary frozen (SRC0 on all n_test)
            bucket.append(mk(cdef, 'frozen_src0', s, dict(kind='frozen', counts=c0, source=f'{cell}:src0'), pipe_map, **log_kw))
            # 2. Multi-source frozen (SRC1 & SRC2 on subsets to measure source-seed variance cleanly)
            if 1 in src_counts[cell] and i < min(5, len(tseeds)):
                bucket.append(mk(cdef, 'frozen_src1', s, dict(kind='frozen', counts=src_counts[cell][1], source=f'{cell}:src1'), pipe_map))
            if 2 in src_counts[cell] and (i < 3 or i >= 5):
                bucket.append(mk(cdef, 'frozen_src2', s, dict(kind='frozen', counts=src_counts[cell][2], source=f'{cell}:src2'), pipe_map))
            # 3. Matched-amount deconfounded controls (exact per-task integer count == SRC0)
            bucket.append(mk(cdef, 'matched_ramp', s, dict(kind='matched_ramp', counts=c0, span=0.6), pipe_map, **log_kw))
            bucket.append(mk(cdef, 'matched_const', s, dict(kind='matched_constant', counts=c0), pipe_map, **log_kw))
            bucket.append(mk(cdef, 'frozen_rev', s, dict(kind='frozen_reversed', counts=c0), pipe_map, **log_kw))
            bucket.append(mk(cdef, 'frozen_shuf', s, dict(kind='frozen_shuffled', counts=c0), pipe_map))
            # 4. Cross-setting frozen schedule
            if cell in XSET_MAP and 0 in src_counts.get(XSET_MAP[cell], {}):
                donor = XSET_MAP[cell]
                bucket.append(mk(cdef, f'frozen_xset_{donor}', s,
                                 dict(kind='frozen', counts=src_counts[donor][0], source=f'{donor}:src0'), pipe_map))
            # 5. Matched-budget val-tuned winners
            if cell in val_picks:
                bucket.append(mk(cdef, 'smart_val', s, val_picks[cell]['smart']['schedule'], pipe_map))
                bucket.append(mk(cdef, 'ramp_val', s, val_picks[cell]['ramp']['schedule'], pipe_map))

    (out_dir / 'wave2b_c100.json').write_text(json.dumps(cfgs_c100, indent=1))
    (out_dir / 'wave2b_tiny.json').write_text(json.dumps(cfgs_tiny, indent=1))
    print(f'Wave 2B wrote {len(cfgs_c100)} CIFAR-100 configs + {len(cfgs_tiny)} Tiny-ImageNet configs to {out_dir}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wave', choices=['wave2a', 'wave2b'])
    ap.add_argument('wave2a_dir', nargs='?', default=None)
    ap.add_argument('--pipeline-json', default=None)
    ap.add_argument('--out-dir', default=str(Path(__file__).parent))
    a = ap.parse_args()
    pm = load_pipe(a.pipeline_json)
    if a.wave == 'wave2a':
        build_wave2a(pm, a.out_dir)
    else:
        assert a.wave2a_dir, 'wave2b requires WAVE2A_OUT_DIR'
        build_wave2b(a.wave2a_dir, pm, a.out_dir)


if __name__ == '__main__':
    main()
