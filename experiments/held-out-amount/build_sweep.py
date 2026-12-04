#!/usr/bin/env python3
"""Stage 1 headroom sweep configs: ramp center c in {0.3..0.7}, six cells, design seeds."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / 'research/hillclimb/raw/held-out-amount'
DESIGN_SEEDS = [2896159176, 1144656215, 4233995951, 123551664, 3826667111]
CELLS = [('rot5', 0.02), ('rot5', 0.1), ('fashion5', 0.02), ('fashion5', 0.1), ('hetero10', 0.02), ('perm5', 0.02)]
CENTERS = ['3/10', '2/5', '1/2', '3/5', '7/10']


def write_config(name, cfg):
    run = RAW / name
    cfg = {'phase': 'evaluation', 'parameter': None, 'data_root': str(ROOT), 'checkpoint_path': str(run / 'checkpoint.pt'),
           'output': str(run / 'output.json'), 'R': 1200, 'B': 200, **cfg}
    path = HERE / 'configs' / f'{name}.json'
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(cfg, indent=2) + '\n'
    if path.exists():
        assert path.read_text() == text, f'config changed after creation: {path}'
    else:
        path.write_text(text)
    return str(path.relative_to(ROOT))


def update_queue(entries):
    path = HERE / 'queue.json'
    queue = json.loads(path.read_text()) if path.exists() else {}
    for key, value in entries.items():
        assert queue.get(key, value) == value, f'queue entry {key} changed'
        queue[key] = value
    path.write_text(json.dumps(queue, indent=2) + '\n')


def main():
    sweep = []
    for seed in DESIGN_SEEDS:
        for benchmark, buffer in CELLS:
            for c in CENTERS:
                sweep.append(write_config(f'sweep_{benchmark}_b{buffer}_s{seed}_c{c.replace("/", "-")}', {
                    'benchmark': benchmark, 'seed': seed, 'buffer': buffer, 'confirmation_arm': 'ramp_center',
                    'center': c, 'arm_label': f'ramp_c{c}', 'stage': 'sweep',
                    'registration': 'experiments/held-out-amount/sweep.md', 'prediction': 'exploratory headroom gate'}))
    first = [p for p in sweep if 'rot5_b0.02_s2896159176_c1-2' in p]
    update_queue({'sweep_first': first[0], 'sweep': sweep})
    print(len(sweep))


if __name__ == '__main__':
    main()
