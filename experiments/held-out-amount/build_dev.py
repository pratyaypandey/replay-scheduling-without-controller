#!/usr/bin/env python3
"""Stage 2 development configs on design seeds. Every configuration tried is a queue entry."""
import json
import sys
from pathlib import Path

from build_sweep import CELLS, DESIGN_SEEDS, update_queue, write_config

SMART_GRID = [[g, r] for g in (0.1, 1, 10, 100, 1000) for r in (0, 0.5, 2, 4)]
TRANSCRIBED_SMART = {('rot5', 0.02): [1000.0, 4.0], ('rot5', 0.1): [1000.0, 0.0],
                     ('perm5', 0.02): [100, 4], ('hetero10', 0.02): [10.0, 4.0]}
REG = 'experiments/held-out-amount/sweep.md'


def tag(x):
    return str(x).replace('/', '-').replace('.', 'p')


def held_out(label, benchmark, buffer, seed, phase, method, params, stage='dev'):
    name = f'{stage}_{label}_{benchmark}_b{buffer}_s{seed}_{phase[:3]}'
    return write_config(name, {'benchmark': benchmark, 'seed': seed, 'phase': phase, 'buffer': buffer,
                               'method': method, 'method_parameters': params, 'arm_label': label, 'stage': stage,
                               'registration': REG, 'prediction': 'development, design seeds'})


def adapter(label, benchmark, buffer, seed, phase, arm, extra, stage='dev'):
    name = f'{stage}_{label}_{benchmark}_b{buffer}_s{seed}_{phase[:3]}'
    return write_config(name, {'benchmark': benchmark, 'seed': seed, 'phase': phase, 'buffer': buffer,
                               'confirmation_arm': arm, **extra, 'arm_label': label, 'stage': stage,
                               'registration': REG, 'prediction': 'development, design seeds'})


def checks():
    s = DESIGN_SEEDS[0]
    return {'check_runner': [held_out('runnerramp', b, buf, s, 'evaluation', 'ramp', {'c0': '1/2'}, 'check')
                             for b, buf in (('rot5', .02), ('hetero10', .02))],
            'check_smart': [adapter('smart', b, buf, s, 'evaluation', 'smart', {'parameter': TRANSCRIBED_SMART[(b, buf)]}, 'check')
                            for b, buf in (('rot5', .02), ('hetero10', .02))]}


def references():
    out = {'dev_ramp': [], 'dev_withheld': [], 'dev_datashare': [], 'dev_smart_tune': []}
    for seed in DESIGN_SEEDS:
        for b, buf in CELLS:
            out['dev_ramp'].append(adapter('ramp', b, buf, seed, 'calibration', 'linear', {'parameter': None}))
            out['dev_withheld'].append(held_out('withheld', b, buf, seed, 'calibration', 'withheld_ramp', {'c0': '1/2'}))
            out['dev_datashare'].append(held_out('datashare', b, buf, seed, 'calibration', 'data_share', {}))
            if b == 'fashion5':
                for g, r in SMART_GRID:
                    out['dev_smart_tune'].append(adapter(f'smart_g{tag(g)}_r{tag(r)}', b, buf, seed, 'calibration', 'smart', {'parameter': [g, r]}))
            else:
                out['dev_smart_tune'].append(adapter('smart_transcribed', b, buf, seed, 'calibration', 'smart', {'parameter': TRANSCRIBED_SMART[(b, buf)]}))
    return out


def grid(key, method, configs, smart=None):
    """configs: list of (label, params). smart: {(benchmark, buffer): [gamma, drho0]} for smart_plus."""
    runs = []
    for label, params in configs:
        for seed in DESIGN_SEEDS:
            for b, buf in CELLS:
                extra = dict(params)
                if smart:
                    extra.update(gamma=smart[(b, buf)][0], drho0=smart[(b, buf)][1])
                runs.append(held_out(label, b, buf, seed, 'calibration', method, extra))
    update_queue({key: runs})
    return runs


if __name__ == '__main__':
    update_queue(checks())
    update_queue(references())
    print('ok')
