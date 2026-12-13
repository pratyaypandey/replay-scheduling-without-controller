#!/usr/bin/env python3
"""Deterministic class-incremental Fashion-MNIST split for MLP benchmarks."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import f4_base as f

PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
SOURCE = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
FILES = ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
         't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.asarray(array, dtype='<i8').tobytes()).hexdigest()


def dataset(seed, raw, input_dir=None):
    """Return Fashion-MNIST split dataset and provenance; write split below raw.

    The RNG shuffles each pair, then selects its buffer order and panel,
    before advancing to the next pair. Test indices retain official order.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    input_dir = Path(input_dir) if input_dir is not None else Path(os.environ.get('REPLAY_DATA_ROOT', Path(__file__).resolve().parents[2] / 'data')) / 'fashion-mnist'
    train_x, train_y = f.raw(input_dir, 'train', 60000)
    test_x, test_y = f.raw(input_dir, 't10k', 10000)
    rng = np.random.default_rng(seed)
    parts, tests, tr, memory, panel, sentinel, val = ([] for _ in range(7))
    for d, pair in enumerate(PAIRS):
        ids = np.flatnonzero(np.isin(train_y, pair))
        test_ids = np.flatnonzero(np.isin(test_y, pair))
        if len(ids) != 12000 or len(test_ids) != 2000:
            raise ValueError(f'unexpected class counts for {pair}')
        parts.append(rng.permutation(ids))
        tests.append(test_ids)
        base = d * 12000
        sentinel.append(np.arange(base, base + 256))
        val.append(np.arange(base + 256, base + 512))
        tr.append(np.arange(base + 512, base + 12000))
        memory.append(rng.permutation(tr[-1]))
        panel.append(rng.choice(tr[-1], 256, replace=False))
    arrays = {'original_partitions': np.stack(parts), 'training': np.stack(tr),
              'buffer_order': np.stack(memory), 'new_panels': np.stack(panel),
              'sentinel': np.stack(sentinel), 'validation': np.stack(val),
              'official_test_indices': np.stack(tests)}
    split_dir = Path(raw) / 'splits' / 'fashion5'
    split_dir.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(prefix=f'seed_{seed}_', suffix='.npz', dir=split_dir, delete=False) as out:
        np.savez_compressed(out, **arrays)
        split_path = Path(out.name)
    ds = {'x': torch.cat([f.rotate_tensor(train_x[ids], 0) for ids in parts]),
          'y': torch.cat([torch.from_numpy(train_y[ids]) for ids in parts]),
          'tr': tr, 'memory': memory, 'panel': panel, 'sentinel': sentinel, 'val': val,
          'test_x': torch.cat([f.rotate_tensor(test_x[ids], 0) for ids in tests]),
          'test_y': torch.cat([torch.from_numpy(test_y[ids]) for ids in tests]),
          'test_ids': [np.arange(d * 2000, (d + 1) * 2000) for d in range(5)]}
    manifest = {'seed': seed, 'class_pairs': [list(pair) for pair in PAIRS],
                'source_url': SOURCE, 'input_files': {name: sha(input_dir / name) for name in FILES},
                'split_file': str(split_path), 'split_sha256': sha(split_path),
                'arrays': {key: array_sha(value) for key, value in arrays.items()},
                'official_test_indices': arrays['official_test_indices'].tolist()}
    return ds, manifest
