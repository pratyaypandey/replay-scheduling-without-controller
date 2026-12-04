#!/usr/bin/env python3
"""Stage 3 fresh-seed test configs: seven arms, six cells, five fresh seeds (210 runs)."""
import json
from pathlib import Path

from build_sweep import CELLS, update_queue, write_config

HERE = Path(__file__).resolve().parent
FRESH = [4172793494, 532865981, 440041717, 4193416818, 1231222233]  # fresh-derivation indices 10..14
REG = 'registrations/held-out-amount.md'
ARMS = ['ramp', 'two_timescale', 'smart', 'smart_plus', 'data_share', 'withheld_ramp', 'oracle']


def main():
    dev = json.loads((HERE / 'dev-analysis.json').read_text())
    sweep = json.loads((HERE / 'sweep-analysis.json').read_text())
    oracle = {(c['benchmark'], c['buffer']): c['best_center'] for c in sweep['cells']}
    smart = {tuple(k.split()): v for k, v in dev['smart_base'].items()}
    tts, splus = dev['frozen']['two_timescale'], dev['frozen']['smart_plus']
    runs = []
    for seed in FRESH:
        for b, buf in CELLS:
            base = smart[(b, str(buf))]
            common = {'benchmark': b, 'seed': seed, 'phase': 'evaluation', 'buffer': buf, 'stage': 'test',
                      'registration': REG, 'prediction': 'RAMP WIN / SMART WIN rules fixed in registration'}
            arms = {
                'ramp': {'confirmation_arm': 'linear'},
                'two_timescale': {'method': 'two_timescale', 'method_parameters': tts},
                'smart': {'confirmation_arm': 'smart', 'parameter': base},
                'smart_plus': {'method': 'smart_plus', 'method_parameters': {**splus, 'gamma': base[0], 'drho0': base[1]}},
                'data_share': {'method': 'data_share', 'method_parameters': {}},
                'withheld_ramp': {'method': 'withheld_ramp', 'method_parameters': {'c0': '1/2'}},
                'oracle': {'confirmation_arm': 'ramp_center', 'center': oracle[(b, buf)]},
            }
            for label in ARMS:
                extra = arms[label]
                if 'confirmation_arm' in extra and 'parameter' not in extra:
                    extra = {**extra, 'parameter': None}
                runs.append(write_config(f'test_{label}_{b}_b{buf}_s{seed}', {**common, **extra, 'arm_label': label}))
    update_queue({'test_first': runs[0], 'test': runs})
    print(len(runs), 'oracle centers', oracle)


if __name__ == '__main__':
    main()
