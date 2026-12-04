#!/usr/bin/env python3
"""Analysis for the ramp-suffices registration (registrations/ramp-suffices.md).

  python3 experiments/ramp-suffices/analyze.py [SUMMARIES_DIR]     # default: experiments/ramp-suffices/summaries

Reads <run_id>.json summaries (as written by src/scale/sr_train.run), writes analysis.json next to this
script (or into SUMMARIES_DIR/../ when a dir is given, so scratch tests never touch the repo) and prints markdown.
Standard library only. Missing or non-PASS runs are reported, never fatal. Every number in analysis.json
carries the run_ids it came from.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402  (run naming, seeds, expected run list)

SEEDS = build.SEEDS
SEED_NAME = {s: f'S{i}' for i, s in enumerate(SEEDS)}
SEED_NAME[build.SELECT] = 'SEL'
S3, S5 = SEEDS[:3], SEEDS
MARGIN = 0.5
GATE_TOL = 1.0
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

PUBLISHED = {  # (benchmark cell, method) -> published stage-averaged accuracy
    'cifar100': {'smart': 64.58, 'ramp': 63.84, 'union': 62.30},
    'rmnist': {'smart': 89.87, 'ramp': 89.66, 'union': 88.32},
}
PUBLISHED_TINY = {  # theta -> method -> value (union published at base only)
    0.0: {'smart': 42.37, 'ramp': 43.09, 'union': 41.40},
    0.2: {'smart': 47.70, 'ramp': 44.54},
    0.1: {'smart': 46.51, 'ramp': 43.89},
}
SMART_VARIANTS = ('smart', 'smart_d3', 'smart_tuned')
LIM0 = {'cifar100': 'cifar100-t5-lim-th0', 'tiny': 'tiny-t10-lim-th0', 'rmnist': 'rmnist-t5-lim-th0'}


def t_quant(df):
    return T975[df] if df in T975 else 1.96 + 2.4 / df   # df > 10 is outside this registration; rough


def mean(xs):
    return sum(xs) / len(xs)


def fmt(x, nd=2):
    return 'n/a' if x is None else f'{x:.{nd}f}'


def rid(cell, arm, seed):
    return f'{cell}-{arm}-s{seed}-p1'   # pipeline p1 (fp32), registration amendment 1


class Store:
    def __init__(self, d):
        self.dir = Path(d)
        self.runs, self.bad = {}, {}
        for p in sorted(self.dir.glob('*.json')) if self.dir.is_dir() else []:
            if p.name == 'costs.json':
                continue
            try:
                r = json.loads(p.read_text())
                if r.get('status') == 'PASS' and 'stage_average_accuracy' in r:
                    self.runs[r['config']['run_id']] = r
                else:
                    self.bad[p.stem] = f"status={r.get('status')}"
            except Exception as e:  # unreadable file counts as missing
                self.bad[p.stem] = f'unreadable: {e.__class__.__name__}'

    def get(self, cell, arm, seed):
        return self.runs.get(rid(cell, arm, seed))

    def metric(self, cell, arm, seed, key='stage_average_accuracy'):
        r = self.get(cell, arm, seed)
        return None if r is None else r[key]


def paired(store, cell_a, arm_a, cell_b, arm_b, seeds, key='stage_average_accuracy'):
    """a minus b paired over the seeds where both runs exist. Returns dict with n, means, diff stats, run_ids."""
    use = [s for s in seeds if store.get(cell_a, arm_a, s) and store.get(cell_b, arm_b, s)]
    out = dict(a=f'{cell_a}/{arm_a}', b=f'{cell_b}/{arm_b}', n=len(use), seeds=[SEED_NAME.get(s, s) for s in use],
               missing=[rid(cell_a, arm_a, s) for s in seeds if not store.get(cell_a, arm_a, s)] +
                       [rid(cell_b, arm_b, s) for s in seeds if not store.get(cell_b, arm_b, s)],
               run_ids=[rid(cell_a, arm_a, s) for s in use] + [rid(cell_b, arm_b, s) for s in use],
               mean_a=None, mean_b=None, diff=None, lo=None, hi=None, final_diff=None)
    if not use:
        return out
    va = [store.metric(cell_a, arm_a, s, key) for s in use]
    vb = [store.metric(cell_b, arm_b, s, key) for s in use]
    d = [x - y for x, y in zip(va, vb)]
    out.update(mean_a=mean(va), mean_b=mean(vb), diff=mean(d))
    if len(d) >= 2:
        sd = math.sqrt(sum((x - out['diff']) ** 2 for x in d) / (len(d) - 1))
        h = t_quant(len(d) - 1) * sd / math.sqrt(len(d))
        out.update(lo=out['diff'] - h, hi=out['diff'] + h)
    fa = [store.metric(cell_a, arm_a, s, 'final_average_accuracy') for s in use]
    fb = [store.metric(cell_b, arm_b, s, 'final_average_accuracy') for s in use]
    out.update(final_a=mean(fa), final_b=mean(fb), final_diff=mean(fa) - mean(fb))
    return out


def ci_str(p):
    if p['diff'] is None:
        return 'n/a'
    if p['lo'] is None:
        return f"{p['diff']:+.2f} [n=1, no interval]"
    return f"{p['diff']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"


# ---------------------------------------------------------------- expected runs
def expected_ids():
    ids = {r['run_id'] for w in build.items().values() for r in w}
    ids |= {rid('cifar100-t5-lim-th0', 'frozen_s0', s) for s in SEEDS[1:]}
    ids |= {rid('cifar100-t5-lim-th0', 'smart_tuned', s) for s in SEEDS}
    return ids


# ---------------------------------------------------------------- sections
def wave1_gate(store, A):
    print('## Wave 1 gate (stage-averaged accuracy, mean over S0-S2, limited memory, base budget)\n')
    print('| Benchmark | Method | Ours | n | Published | Gap | Gate (<=1.0) | Seeds with runs |')
    print('|---|---|---:|---:|---:|---:|---|---|')
    rows, allpass = [], True
    for b in ('cifar100', 'rmnist'):
        for m in ('smart', 'ramp', 'union'):
            cell = LIM0[b]
            use = [s for s in S3 if store.get(cell, m, s)]
            vals = [store.metric(cell, m, s) for s in use]
            pub = PUBLISHED[b][m]
            ours = mean(vals) if vals else None
            gap = None if ours is None else ours - pub
            if len(use) < 3:
                verdict = 'INCOMPLETE'
                allpass = False
            else:
                verdict = 'PASS' if abs(gap) <= GATE_TOL + 1e-9 else 'FAIL'
                allpass &= verdict == 'PASS'
            rows.append(dict(benchmark=b, method=m, ours=ours, n=len(use), published=pub, gap=gap, verdict=verdict,
                             run_ids=[rid(cell, m, s) for s in use],
                             missing=[rid(cell, m, s) for s in S3 if s not in use]))
            print(f"| {b} | {m} | {fmt(ours)} | {len(use)} | {pub:.2f} | {fmt(gap) if gap is None else f'{gap:+.2f}'} | {verdict} | "
                  f"{','.join(SEED_NAME[s] for s in use) or '-'} |")
    A['wave1_gate'] = dict(rows=rows, all_pass=allpass)
    print(f"\nGate overall: **{'PASS' if allpass else 'NOT PASSED (fail or incomplete)'}**\n")

    print('### Tiny-ImageNet, ours beside published (no gate; all seeds with runs)\n')
    print('| Budget | Method | Ours | n | Published | Gap |')
    print('|---|---|---:|---:|---:|---:|')
    tiny = []
    for th, label in ((0.0, 'base'), (0.1, '+10%'), (0.2, '+20%')):
        cell = f'tiny-t10-lim-th{th:g}'
        for m in ('smart', 'ramp', 'union'):
            use = [s for s in S5 if store.get(cell, m, s)]
            vals = [store.metric(cell, m, s) for s in use]
            pub = PUBLISHED_TINY[th].get(m)
            ours = mean(vals) if vals else None
            gap = None if ours is None or pub is None else ours - pub
            tiny.append(dict(cell=cell, method=m, ours=ours, n=len(use), published=pub, gap=gap,
                             run_ids=[rid(cell, m, s) for s in use]))
            print(f"| {label} | {m} | {fmt(ours)} | {len(use)} | {fmt(pub)} | {'n/a' if gap is None else f'{gap:+.2f}'} |")
    A['tiny_vs_published'] = tiny
    print()


def decisions(store, A):
    print('## Decision per cell: ramp minus better Smart variant (paired 95% t interval, margin 0.5)\n')
    print('| Cell | n | Seeds | Variant | Ramp | Smart | Diff [95% CI] | Final diff | Call |')
    print('|---|---:|---|---|---:|---:|---|---:|---|')
    cells = sorted({r['config']['cell'] for r in store.runs.values() if r['config']['arm'] == 'ramp'})
    out = []
    for cell in cells:
        cands = []
        for v in SMART_VARIANTS:
            p = paired(store, cell, 'ramp', cell, v, [s for s in SEEDS])
            if p['n']:
                cands.append((p['mean_b'], v, p))   # mean_b = the Smart variant's mean on the paired seeds
        if not cands:
            continue
        # better variant = higher mean on seeds where both exist; ties go to the earlier-listed variant
        best = max(cands, key=lambda c: (c[0], -SMART_VARIANTS.index(c[1])))
        _, v, p = best
        if p['lo'] is None:
            call = 'UNDECIDED (n<2)'
        elif p['lo'] > -MARGIN:
            call = 'RAMP SUFFICES'
        elif p['hi'] < -MARGIN:
            call = 'SMART REPLAY WINS'
        else:
            call = 'UNDECIDED'
        out.append(dict(cell=cell, variant=v, call=call, candidates={c[1]: dict(n=c[2]['n'], smart_mean=c[0]) for c in cands}, **p))
        print(f"| {cell} | {p['n']} | {','.join(p['seeds'])} | {v} | {fmt(p['mean_a'])} | {fmt(p['mean_b'])} | "
              f"{ci_str(p)} | {p['final_diff']:+.2f} | **{call}** |")
    A['decisions'] = out
    if not out:
        print('| (no cell has ramp plus a Smart variant yet) | | | | | | | | |')
    exp_cells = ['cifar100-t5-lim-th0', 'cifar100-t5-lim-th0.2', 'cifar100-t5-unl-th0', 'cifar100-t20-lim-th0', 'rmnist-t5-lim-th0',
                 'tiny-t10-lim-th0', 'tiny-t10-lim-th0.1', 'tiny-t10-lim-th0.2'] + \
                [f'{b}-t5-k{k}-th0' for b in ('cifar10', 'cifar100') for k in (200, 500, 5120)]
    undec = [c for c in exp_cells if c not in {o['cell'] for o in out}]
    A['cells_without_decision'] = undec
    print(f"\nRegistered cells with no decision yet (ramp or Smart runs missing): {', '.join(undec) or 'none'}\n")
    print('Smart variants considered per cell (n paired seeds, Smart mean on those seeds):')
    for o in out:
        print(f"- {o['cell']}: " + '; '.join(f"{k} n={c['n']} mean={c['smart_mean']:.2f}" for k, c in o['candidates'].items()))
    print()


def contrast_table(title, rows, A, key):
    print(f'### {title}\n')
    print('| Cell | Contrast | n | Seeds | A mean | B mean | A-B [95% CI] | Final A-B | Missing |')
    print('|---|---|---:|---|---:|---:|---|---:|---:|')
    out = []
    for cell, arm_a, arm_b, seeds in rows:
        p = paired(store_global, cell, arm_a, cell, arm_b, seeds)
        out.append(dict(cell=cell, arm_a=arm_a, arm_b=arm_b, **p))
        fd = 'n/a' if p['final_diff'] is None else f"{p['final_diff']:+.2f}"
        print(f"| {cell} | {arm_a} - {arm_b} | {p['n']} | {','.join(p['seeds']) or '-'} | {fmt(p['mean_a'])} | {fmt(p['mean_b'])} | "
              f"{ci_str(p)} | {fd} | {len(p['missing'])} |")
    A[key] = out
    print()


def descriptive(store, A):
    global store_global
    store_global = store
    print('## Descriptive paired contrasts (no decision rule)\n')
    # B, C, F: fixed arms minus ramp
    rows = []
    for item, cell, seeds in (('B', 'cifar100-t5-lim-th0', S5), ('C', 'cifar100-t5-lim-th0.2', S3), ('F', 'tiny-t10-lim-th0', S3)):
        for v in (.5, .6, .7, .8):
            rows.append((cell, f'fixed{v:g}', 'ramp', seeds))
    contrast_table('Items B, C, F: fixed ratio minus ramp', rows, A, 'fixed_minus_ramp')
    # D
    c = 'cifar100-t5-lim-th0'
    rows = [(c, f'ramp{lo:g}-{hi:g}', 'ramp', S3) for lo, hi in ((.1, .7), (.3, .9), (.3, .7), (.1, .9))]
    contrast_table('Item D: ramp variant minus 0.2-0.8 ramp', rows, A, 'ramp_variants')
    # H
    rows = [(c, f'win{w}', 'base0.3', S5) for w in range(10)]
    contrast_table('Item H: window w minus constant 0.3', rows, A, 'windows')
    # K
    contrast_table('Item K: frozen_s0 minus live Smart (S1-S4)', [(c, 'frozen_s0', 'smart', SEEDS[1:])], A, 'frozen')
    # L
    print('### Item L: selection table (SEL seed, CIFAR-100 limited base, tau 0.2)\n')
    sel = []
    for g in (.1, 1, 10, 100, 1000):
        for d in (0, .5, 2, 4):
            r = store.get(c, f'sel_g{g:g}_d{d:g}', build.SELECT)
            if r:
                sel.append(dict(gamma=g, drho=d, stage=r['stage_average_accuracy'], final=r['final_average_accuracy'],
                                run_id=r['config']['run_id']))
    miss = [rid(c, f'sel_g{g:g}_d{d:g}', build.SELECT) for g in (.1, 1, 10, 100, 1000) for d in (0, .5, 2, 4)
            if not store.get(c, f'sel_g{g:g}_d{d:g}', build.SELECT)]
    sel.sort(key=lambda x: (-x['stage'], x['gamma'], x['drho']))
    print('| Rank | gamma | drho | Stage-avg | Final | run_id |')
    print('|---:|---:|---:|---:|---:|---|')
    for i, x in enumerate(sel, 1):
        print(f"| {i} | {x['gamma']:g} | {x['drho']:g} | {x['stage']:.2f} | {x['final']:.2f} | {x['run_id']} |")
    if not sel:
        print('| - | - | - | - | - | (no sel_* runs yet) |')
    pick = sel[0] if sel else None
    complete = not miss
    A['selection'] = dict(table=sel, missing=miss, complete=complete,
                          pick=None if pick is None else dict(gamma=pick['gamma'], drho=pick['drho'], run_id=pick['run_id']))
    if pick:
        print(f"\nRule pick (highest stage-avg; ties: smaller gamma, then smaller drho): gamma={pick['gamma']:g}, drho={pick['drho']:g}"
              f"{'' if complete else f'  (PROVISIONAL: {len(miss)} of 20 sel runs missing)'}")
        print(f"build.py flag: --tuned {pick['gamma']:g} {pick['drho']:g}")
    else:
        print('\nRule pick: none (no sel runs).')
    print()


def costs(store, A):
    print('## Cost per (benchmark, arm family)\n')
    cj = store.dir.parent / 'costs.json'
    cost = {}
    if cj.exists():
        try:
            cost = json.loads(cj.read_text())
        except Exception as e:
            print(f'(costs.json unreadable: {e})\n')

    def family(arm):
        if arm.startswith(('smart', 'sel_')):
            return 'smart'
        for pre in ('ramp', 'fixed', 'union', 'frozen'):
            if arm.startswith(pre):
                return pre
        return 'window/base0.3'   # item H
    groups = {}
    for r in store.runs.values():
        c = r['config']
        groups.setdefault((c['benchmark'], family(c['arm'])), []).append(r)
    print('| Benchmark | Family | Runs | Mean wall s | Mean s/update | Probe fwd / run | Probe % of train fwd | Mean $ / run | Total $ |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    out = []
    for (b, fam), rs in sorted(groups.items()):
        wall = mean([r['wall_seconds'] for r in rs])
        # s/update: per run, total train seconds over total steps, then averaged over runs
        spu_run = [sum(t['train_seconds'] for t in r['trace']) / max(sum(t['steps_run'] for t in r['trace']), 1) for r in rs]
        probe = mean([r['counts']['probe_forward'] for r in rs])
        pct = mean([100. * r['counts']['probe_forward'] / max(r['counts']['forward'], 1) for r in rs])
        dl = [cost[r['config']['run_id']]['dollars'] for r in rs if r['config']['run_id'] in cost and
              cost[r['config']['run_id']].get('dollars') is not None]
        out.append(dict(benchmark=b, family=fam, n=len(rs), mean_wall_seconds=wall, mean_seconds_per_update=mean(spu_run),
                        probe_forward_per_run=probe, probe_pct_of_train_forward=pct,
                        mean_dollars=mean(dl) if dl else None, total_dollars=sum(dl) if dl else None, n_with_cost=len(dl),
                        run_ids=sorted(r['config']['run_id'] for r in rs)))
        print(f"| {b} | {fam} | {len(rs)} | {wall:.0f} | {mean(spu_run):.4f} | {probe:.0f} | {pct:.2f}% | "
              f"{fmt(mean(dl), 3) if dl else 'n/a'} | {fmt(sum(dl), 2) if dl else 'n/a'} |")
    A['costs'] = out
    tot = [v['dollars'] for v in cost.values() if isinstance(v, dict) and v.get('dollars') is not None] if cost else []
    A['total_dollars'] = sum(tot) if tot else None
    print(f"\nTotal dollars in costs.json: {'n/a (no costs.json)' if not tot else f'{sum(tot):.2f} over {len(tot)} entries (cap $100)'}\n")


def missing_report(store, A):
    exp = expected_ids()
    have = set(store.runs)
    miss = sorted(exp - have)
    extra = sorted(have - exp)
    A['missing'] = dict(expected=len(exp), present=len(have & exp), missing=miss, failed_or_unreadable=store.bad, unexpected_present=extra)
    print('## Run inventory\n')
    print(f"Expected {len(exp)} runs (wave 1, wave 2, K, tuned); {len(have & exp)} present and PASS; {len(miss)} missing; "
          f"{len(store.bad)} failed/unreadable; {len(extra)} unexpected.")
    if store.bad:
        print('Failed or unreadable:', ', '.join(f'{k} ({v})' for k, v in store.bad.items()))
    if miss:
        print('\nMissing run_ids (first 40):', ', '.join(miss[:40]) + (' ...' if len(miss) > 40 else ''))
    print()


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'summaries'
    store = Store(d)
    out_dir = HERE if len(sys.argv) <= 1 else d.parent
    A = dict(summaries_dir=str(d), n_runs=len(store.runs))
    print(f'# ramp-suffices analysis ({len(store.runs)} PASS summaries in {d})\n')
    wave1_gate(store, A)
    decisions(store, A)
    descriptive(store, A)
    costs(store, A)
    missing_report(store, A)
    (out_dir / 'analysis.json').write_text(json.dumps(A, indent=1))
    print(f'wrote {out_dir / "analysis.json"}')


if __name__ == '__main__':
    main()
