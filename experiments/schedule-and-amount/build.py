#!/usr/bin/env python3
"""Write the immutable run configurations and the queue for schedule-and-amount."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / 'research/hillclimb/raw/schedule-and-amount'
SEEDS = [3782244435, 936550369, 1118981020, 1690402163, 725674767]
CELLS = [('rot5', 0.02), ('rot5', 0.1), ('fashion5', 0.1)]
SENSITIVITY_CELLS = [('rot5', 0.02), ('fashion5', 0.1)]
LRS = ['cosine', 'step', 'warmup_cosine', 'constant', 'reversed_cosine']
REGISTRATION = 'registrations/schedule-and-amount.md'
REPRODUCE = ('rot5', 0.02, 2896159176)


def config(name, benchmark, buffer, seed, lr, arm, label, extra, prediction):
    run = RAW / name
    cfg = {'benchmark': benchmark, 'seed': seed, 'phase': 'evaluation', 'buffer': buffer,
           'confirmation_arm': arm, 'parameter': None, 'data_root': str(ROOT),
           'checkpoint_path': str(run / 'checkpoint.pt'), 'output': str(run / 'output.json'),
           'R': 1200, 'B': 200, 'lr_schedule': lr, **extra, 'arm_label': label,
           'registration': REGISTRATION, 'prediction': prediction}
    path = HERE / 'configs' / f'{name}.json'
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(cfg, indent=2) + '\n'
    if path.exists():
        assert path.read_text() == text, f'config changed after creation: {path}'
    else:
        path.write_text(text)
    return str(path.relative_to(ROOT))


def main():
    shares = json.loads((HERE / 'arms.json').read_text())['schedules']
    arms = lambda lr: {
        'h04': ('h04', {}),
        'h04_matched': ('h04_matched', {'influence_share': shares[lr]['influence_share'], 'cap': shares[lr]['cap']}),
        'linear': ('linear', {}),
        'constant_ramp': ('constant_ramp', {}),
    }
    sensitivity = {'h04_share0.1': {'influence_share': '1/10'}, 'h04_share0.3': {'influence_share': '3/10'},
                   'h04_cap0.5': {'cap': '1/2'}, 'h04_cap0.7': {'cap': '7/10'}}
    queue = {}
    b, buf, s = REPRODUCE
    queue['reproduce'] = config(f'reproduce_{b}_b{buf}_s{s}_cosine_h04', b, buf, s, 'cosine', 'h04', 'h04',
                                {}, 'infrastructure check: must equal confirm-h04 within 1e-9')
    main_runs = {lr: [] for lr in LRS}
    for lr in LRS:
        for seed in SEEDS:
            for benchmark, buffer in CELLS:
                for label, (arm, extra) in arms(lr).items():
                    main_runs[lr].append(config(f'{benchmark}_b{buffer}_s{seed}_{lr}_{label}', benchmark, buffer, seed,
                                                lr, arm, label, extra, 'Q1,Q2; decision rule fixed in registration'))
    sens = []
    for seed in SEEDS:
        for benchmark, buffer in SENSITIVITY_CELLS:
            for label, extra in sensitivity.items():
                sens.append(config(f'{benchmark}_b{buffer}_s{seed}_cosine_{label}', benchmark, buffer, seed,
                                   'cosine', 'h04', label, extra, 'sensitivity, descriptive, no claim'))
    queue['first'] = main_runs['cosine'][0]
    queue['main'] = main_runs
    queue['sensitivity'] = sens
    (HERE / 'queue.json').write_text(json.dumps(queue, indent=2) + '\n')
    print('main', sum(map(len, main_runs.values())), 'sensitivity', len(sens))


if __name__ == '__main__':
    main()
