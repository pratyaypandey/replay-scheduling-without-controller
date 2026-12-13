"""Continual-learning replay-scheduling trainer (Smart Replay, fixed, ramp, frozen and matched schedules).

Usage: python3 src/scale/sr_train.py CONFIG.json DATA_ROOT [OUT.json]

Config options:
  - He/Kaiming initialization (`init: 'kaiming_normal' | 'default'`), GroupNorm (`norm: 'bn' | 'gn'`),
    and optional `freeze_bn_last_window` for BatchNorm-recency mechanism tests.
  - Modern backbones (`arch`: None, 'resnet18_tv', 'resnet34_tv', 'vit_s4_cifar', 'timm:<name>')
    with optional `pretrained` and `img_size`, plus `imagenet100` benchmark.
  - Optimizers (`opt`: 'sgd' | 'adamw', `persist_opt`), LR schedules ('cosine', 'constant', 'step',
    'warmup', 'linear', 'wsd'), and augmentations ('basic', 'pycil', 'randaug').
  - Deconfounded schedules: 'frozen', 'frozen_reversed', 'frozen_shuffled', 'matched_ramp',
    'matched_constant', and a second adaptive controller 'loss_ratio'.
  - Continual learning methods (`cl_method`: 'er' | 'icarl' | 'derpp'); 'icarl' is ER+KD.
  - Per-step train/val loss logging (`log_every`, `val_log_every`).
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

B, EPOCHS, LR_MIN, PROBE, FLOOR = 200, 20, 1e-4, 40, 1e-12
PIPELINE = dict(precision='fp32', loss_mask='all', wd_bn_bias=True, aug='basic')
BENCH = {
    'cifar100': dict(data='cifar100', classes=100, lr=.1, wd=5e-4, kind='class'),
    'cifar10': dict(data='cifar10', classes=10, lr=.1, wd=5e-4, kind='class'),
    'tiny': dict(data='tiny', classes=200, lr=.1, wd=1e-4, kind='class'),
    'imagenet100': dict(data='imagenet100', classes=100, lr=.1, wd=1e-4, kind='class'),
    'imagenetr': dict(data='imagenetr', classes=200, lr=.1, wd=1e-4, kind='class'),
    'rmnist': dict(data='mnist', classes=10, lr=.01, wd=5e-4, kind='domain'),
    'pmnist': dict(data='mnist', classes=10, lr=.01, wd=5e-4, kind='domain'),
}
PERMS = Path(__file__).resolve().parent.parent / 'mlp' / 'data' / 'public_pixel_permutations.npy'
MEAN = {
    'cifar100': (.5071, .4865, .4409),
    'cifar10': (.4914, .4822, .4465),
    'tiny': (.485, .456, .406),
    'imagenet100': (.485, .456, .406),
    'imagenetr': (.485, .456, .406),
}
PYCIL_MEAN, PYCIL_STD = (.5071, .4867, .4408), (.2675, .2565, .2761)
STD = {
    'cifar100': (.2673, .2564, .2762),
    'cifar10': (.2470, .2435, .2616),
    'tiny': (.229, .224, .225),
    'imagenet100': (.229, .224, .225),
    'imagenetr': (.229, .224, .225),
}


# ---------------------------------------------------------------- backbones
def _make_norm(o, norm='bn'):
    if norm == 'gn':
        g = 32
        while g > 1 and o % g != 0:
            g //= 2
        return nn.GroupNorm(g, o)
    return nn.BatchNorm2d(o)


class Block(nn.Module):
    def __init__(self, i, o, s, norm='bn'):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, s, 1, bias=False), _make_norm(o, norm)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), _make_norm(o, norm)
        self.sc = (nn.Sequential() if s == 1 and i == o
                   else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), _make_norm(o, norm)))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class CifarResNet18(nn.Module):
    """3x3 conv stem with 64 channels, [2,2,2,2] BasicBlocks, [64,128,256,512]: 11.2M parameters."""
    def __init__(self, init='default', norm='bn', zero_init_residual=False):
        super().__init__()
        layers, i = [nn.Conv2d(3, 64, 3, 1, 1, bias=False), _make_norm(64, norm), nn.ReLU()], 64
        for o, s in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [Block(i, o, s, norm=norm), Block(o, o, 1, norm=norm)]
            i = o
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if init == 'kaiming_normal':
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
            if zero_init_residual:
                for m in self.modules():
                    if isinstance(m, Block):
                        nn.init.constant_(m.b2.weight, 0)

    def forward(self, x):
        return self.f(x)


class CifarViTSmall(nn.Module):
    """From-scratch ViT-Small for 32x32 CIFAR (patch=4 -> 64 tokens, dim=384, depth=6, heads=6, ~10.9M params)."""
    def __init__(self, img_size=32, patch_size=4, dim=384, depth=6, heads=6, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        assert img_size % patch_size == 0
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        self.pos_drop = nn.Dropout(drop)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=drop, activation='gelu', batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = self.pos_drop(torch.cat([cls, x], dim=1) + self.pos_embed)
        x = self.norm(self.encoder(x))
        return x[:, 0]


def body_and_head(name, classes, cfg=None):
    cfg = cfg or {}
    arch = cfg.get('arch')
    pretrained = bool(cfg.get('pretrained', False))
    init = cfg.get('init', 'default')
    norm = cfg.get('norm', 'bn')
    zero_res = bool(cfg.get('zero_init_residual', False))

    if arch is not None:
        if arch == 'cifar_resnet18':
            return CifarResNet18(init=init, norm=norm, zero_init_residual=zero_res), nn.Linear(512, classes), True
        if arch == 'resnet18_tv':
            import torchvision
            w = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
            m = torchvision.models.resnet18(weights=w, zero_init_residual=(zero_res and not pretrained))
            in_f = m.fc.in_features
            m.fc = nn.Identity()
            return m, nn.Linear(in_f, classes), True
        if arch == 'resnet34_tv':
            import torchvision
            w = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
            m = torchvision.models.resnet34(weights=w, zero_init_residual=(zero_res and not pretrained))
            in_f = m.fc.in_features
            m.fc = nn.Identity()
            return m, nn.Linear(in_f, classes), True
        if arch == 'vit_s4_cifar':
            dim = cfg.get('vit_dim', 384)
            depth = cfg.get('vit_depth', 6)
            heads = cfg.get('vit_heads', 6)
            return CifarViTSmall(dim=dim, depth=depth, heads=heads, drop=cfg.get('vit_drop', 0.1)), nn.Linear(dim, classes), False
        if arch.startswith('timm:'):
            import timm
            model_name = arch.split(':', 1)[1]
            kwargs = dict(pretrained=pretrained, num_classes=0)
            if 'img_size' in cfg and ('vit' in model_name or 'swin' in model_name or 'deit' in model_name):
                kwargs['img_size'] = cfg['img_size']
            if 'drop_path_rate' in cfg:
                kwargs['drop_path_rate'] = cfg['drop_path_rate']
            try:
                m = timm.create_model(model_name, **kwargs)
            except TypeError:
                kwargs.pop('img_size', None)
                m = timm.create_model(model_name, **kwargs)
            use_cl = 'convnext' in model_name or 'resnet' in model_name
            return m, nn.Linear(m.num_features, classes), use_cl
        raise ValueError(f'Unknown arch: {arch}')

    if name in ('rmnist', 'pmnist'):
        return (nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()),
                nn.Linear(128, classes), False)
    if name in ('tiny', 'imagenet100', 'imagenetr'):
        import torchvision
        w = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
        m = torchvision.models.resnet34(weights=w, zero_init_residual=(zero_res and not pretrained))
        in_f = m.fc.in_features
        m.fc = nn.Identity()
        return m, nn.Linear(in_f, classes), True
    return CifarResNet18(init=init, norm=norm, zero_init_residual=zero_res), nn.Linear(512, classes), True


# ---------------------------------------------------------------- data
class Stream:
    """Without-replacement stream over a fixed index pool, reshuffled when exhausted."""
    def __init__(self, pool, rng):
        self.pool, self.rng = np.asarray(pool), rng
        self.order, self.off = rng.permutation(len(self.pool)), 0

    def take(self, n):
        out = []
        while n:
            k = min(n, len(self.order) - self.off)
            out.append(self.order[self.off:self.off + k]); self.off += k; n -= k
            if self.off == len(self.order):
                self.order, self.off = self.rng.permutation(len(self.pool)), 0
        return self.pool[np.concatenate(out)] if out else self.pool[:0]

    def peek(self, n):
        n = min(n, len(self.pool))
        idx = self.order[self.off:self.off + n]
        if len(idx) < n:
            idx = np.concatenate([idx, self.order[:n - len(idx)]])
        return self.pool[idx]


def load(cfg, dev, data_root):
    """Tasks as (train index array, test index array, classes) over uint8 tensors (GPU if <=2GB, else CPU)."""
    b = BENCH[cfg['benchmark']]; T = cfg['tasks']; rng = np.random.default_rng(cfg['seed'])
    z = np.load(Path(data_root) / f"{b['data']}.npz")
    xtr, ytr, xte, yte = (torch.from_numpy(z[k]) for k in ('xtr', 'ytr', 'xte', 'yte'))
    if b['kind'] == 'domain':
        import torchvision.transforms.v2.functional as TF
        parts = np.array_split(rng.permutation(len(xtr)), T)
        X, Y, TX, TY, tasks = [], [], [], [], []
        for t, ids in enumerate(parts):
            if cfg['benchmark'] == 'pmnist':
                pm = torch.from_numpy(np.load(PERMS)[t].astype(np.int64))
                X.append(xtr[ids].reshape(len(ids), -1)[:, pm].reshape(-1, 1, 28, 28)); Y.append(ytr[ids])
                TX.append(xte.reshape(len(xte), -1)[:, pm].reshape(-1, 1, 28, 28)); TY.append(yte)
                continue
            a = 30. * t
            X.append(TF.rotate(xtr[ids].unsqueeze(1), a, TF.InterpolationMode.BILINEAR)); Y.append(ytr[ids])
            TX.append(TF.rotate(xte.unsqueeze(1), a, TF.InterpolationMode.BILINEAR)); TY.append(yte)
        n, m = 0, 0
        for t in range(T):
            tasks.append((np.arange(n, n + len(X[t])), np.arange(m, m + len(TX[t])), b['classes'])); n += len(X[t]); m += len(TX[t])
        return torch.cat(X).to(dev), torch.cat(Y).long().to(dev), torch.cat(TX).to(dev), torch.cat(TY).long().to(dev), tasks
    order = rng.permutation(b['classes'])
    remap = np.empty(b['classes'], np.int64); remap[order] = np.arange(b['classes'])
    ytr, yte = torch.from_numpy(remap[ytr.numpy()]), torch.from_numpy(remap[yte.numpy()])
    k = b['classes'] // T; tasks = []
    for t in range(T):
        lo, hi = t * k, (t + 1) * k
        tasks.append((np.flatnonzero((ytr >= lo).numpy() & (ytr < hi).numpy()),
                      np.flatnonzero((yte >= lo).numpy() & (yte < hi).numpy()), hi))
    X = xtr.permute(0, 3, 1, 2).contiguous()
    TX = xte.permute(0, 3, 1, 2).contiguous()
    # Keep datasets in GPU VRAM when they fit comfortably (<=2GB on 40GB GPUs, <=6GB on 80GB H100/A100-80GB)
    gpu_cap = 6_000_000_000 if (dev.type == 'cuda' and torch.cuda.get_device_properties(dev).total_memory >= 60_000_000_000) else 2_000_000_000
    if X.numel() + TX.numel() <= gpu_cap and not cfg.get('cpu_data', False):
        return X.to(dev), ytr.to(dev), TX.to(dev), yte.to(dev), tasks
    return X, ytr.to(dev), TX, yte.to(dev), tasks


_PREP_CACHE = {}


def _get_prep_tensors(dev, n, c, h, w, mean, std):
    key = (str(dev), n, c, h, w, mean, std)
    v = _PREP_CACHE.get(key)
    if v is None:
        v = (
            torch.arange(h, device=dev),
            torch.arange(n, device=dev)[:, None, None, None],
            torch.arange(c, device=dev)[None, :, None, None],
            torch.tensor(mean, device=dev, dtype=torch.float32)[:, None, None],
            torch.tensor(std, device=dev, dtype=torch.float32)[:, None, None],
        )
        _PREP_CACHE[key] = v
    return v


def prepare(name, x, train, gen, aug='basic', img_size=None, use_channels_last=True, norm_stats=None):
    """uint8 batch -> normalized float batch, with augmentation and optional resize."""
    if name in ('rmnist', 'pmnist'):
        return ((x.float() / 255 - .1307) / .3081).flatten(1)
    x = x.float() / 255
    if norm_stats is not None:
        mean, std = norm_stats
    else:
        mean, std = (PYCIL_MEAN, PYCIL_STD) if aug == 'pycil' and name == 'cifar100' else (MEAN[name], STD[name])
    n, c, h, w = x.shape
    ar, idx_n, idx_c, m_t, s_t = _get_prep_tensors(x.device, n, c, h, w, mean, std)
    if train:
        p = max(1, h // 8)
        xp = F.pad(x, (p, p, p, p))
        i = torch.randint(0, 2 * p + 1, (n,), device=x.device, generator=gen)
        j = torch.randint(0, 2 * p + 1, (n,), device=x.device, generator=gen)
        rows, cols = (i[:, None] + ar)[:, None, :, None], (j[:, None] + ar)[:, None, None, :]
        x = xp[idx_n, idx_c, rows, cols]
        flip = torch.rand(n, device=x.device, generator=gen) < .5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        if aug == 'pycil':
            f = 1 + (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * (63 / 255)
            x = (x * f[:, None, None, None]).clamp(0, 1)
        elif aug == 'randaug':
            fb = 1 + (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * 0.25
            fc = 1 + (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * 0.25
            mean_img = x.mean(dim=(2, 3), keepdim=True)
            x = ((x - mean_img) * fc[:, None, None, None] + mean_img) * fb[:, None, None, None]
            x = x.clamp(0, 1)
            eh = max(2, h // 4)
            mask_apply = torch.rand(n, device=x.device, generator=gen) < 0.5
            ei = torch.randint(0, max(1, h - eh + 1), (n,), device=x.device, generator=gen)
            ej = torch.randint(0, max(1, w - eh + 1), (n,), device=x.device, generator=gen)
            ry = ar[None, :, None]
            rx = ar[None, None, :]
            cut = (ry >= ei[:, None, None]) & (ry < (ei + eh)[:, None, None]) & \
                  (rx >= ej[:, None, None]) & (rx < (ej + eh)[:, None, None]) & mask_apply[:, None, None]
            x = x.masked_fill(cut[:, None, :, :], 0.0)
    target_sz = img_size if img_size is not None else (224 if name in ('tiny', 'imagenetr', 'imagenet100') else None)
    if target_sz is not None and x.shape[-1] != target_sz:
        x = F.interpolate(x, size=target_sz, mode='bilinear', align_corners=False)
    x = (x - m_t) / s_t
    return x.contiguous(memory_format=torch.channels_last) if use_channels_last else x.contiguous()


# ---------------------------------------------------------------- schedules
def quotas(K, d):
    return [K // d + (i < K % d) for i in range(d)]


def _resample_counts(raw_counts, R, B_cur, B_src=None):
    """Map a recorded count sequence to length R (exact if same length & batch, else linear ratio interp)."""
    raw = list(raw_counts)
    B_src = B_src or B_cur
    if len(raw) == R and B_src == B_cur:
        return [int(v) for v in raw]
    ratios = np.asarray(raw, dtype=np.float64) / float(B_src)
    xs_src = np.linspace(0.0, 1.0, len(ratios))
    xs_dst = np.linspace(0.0, 1.0, R)
    interp = np.interp(xs_dst, xs_src, ratios)
    return [int(math.floor(B_cur * min(1., max(0., v)) + .5)) for v in interp]


def _exact_total_ramp(total, R, B_cur, span=0.6):
    """Solve clipped linear ramp intercept so integer replay counts sum to exact `total`."""
    total = int(max(0, min(R * B_cur, total)))
    u = np.linspace(-0.5, 0.5, R)
    lo, hi = -1.0, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        vals = np.clip(mid + span * u, 0.0, 1.0)
        if float(vals.sum()) * B_cur < total:
            lo = mid
        else:
            hi = mid
    vals = np.clip(0.5 * (lo + hi) + span * u, 0.0, 1.0)
    cnts = [int(math.floor(B_cur * v + .5)) for v in vals]
    diff = total - sum(cnts)
    if diff != 0:
        step = 1 if diff > 0 else -1
        # Adjust elements strictly inside [0, B_cur] in order of largest fractional residual
        frac = [B_cur * vals[r] - cnts[r] for r in range(R)]
        order = sorted(range(R), key=lambda r: -frac[r] if step > 0 else frac[r])
        rem = abs(diff)
        for r in order:
            if rem == 0:
                break
            if 0 <= cnts[r] + step <= B_cur:
                cnts[r] += step
                rem -= 1
    assert sum(cnts) == total, f'ramp sum {sum(cnts)} != {total}'
    return cnts


def _exact_total_constant(total, R, B_cur):
    """Constant schedule whose integer counts sum to exact `total`."""
    total = int(max(0, min(R * B_cur, total)))
    base, rem = divmod(total, R)
    cnts = [base] * R
    if rem:
        # Spread +1 evenly across the task
        idxs = np.linspace(0, R - 1, rem, dtype=int)
        used = set()
        for idx in idxs:
            while idx in used:
                idx = (idx + 1) % R
            used.add(idx)
            cnts[idx] += 1
    assert sum(cnts) == total
    return cnts


def _get_ref_counts(s, R, t, B_cur):
    counts_map = s['counts']
    key = str(t) if str(t) in counts_map else sorted(counts_map.keys(), key=int)[-1]
    return _resample_counts(counts_map[key], R, B_cur, s.get('source_batch', B_cur))


def offline_counts(s, R, t, seed=0):
    """Replay counts per update for offline schedules; t is the 0-based task index (t >= 1)."""
    k = s['kind']
    if k == 'fixed':
        lam = [s['ratio']] * R
    elif k == 'linear':
        lam = [s['lo'] + (s['hi'] - s['lo']) * r / (R - 1) for r in range(R)]
    elif k == 'window':
        w = s['window']; W = s['windows']
        lam = [s['base'] + (s['bump'] if (r * W) // R == w else 0.) for r in range(R)]
    elif k == 'frozen':
        return _get_ref_counts(s, R, t, B)
    elif k == 'frozen_reversed':
        return list(reversed(_get_ref_counts(s, R, t, B)))
    elif k == 'frozen_shuffled':
        cnts = list(_get_ref_counts(s, R, t, B))
        prng = np.random.default_rng([seed, 999, t])
        return prng.permutation(cnts).tolist()
    elif k == 'matched_ramp':
        if 'counts' in s:
            total = sum(_get_ref_counts(s, R, t, B))
        else:
            total = int(round(s['mean'] * R * B))
        return _exact_total_ramp(total, R, B, span=s.get('span', 0.6))
    elif k == 'matched_constant':
        if 'counts' in s:
            total = sum(_get_ref_counts(s, R, t, B))
        else:
            total = int(round(s['mean'] * R * B))
        return _exact_total_constant(total, R, B)
    else:
        return None
    return [math.floor(B * min(1., max(0., v)) + .5) for v in lam]


# ---------------------------------------------------------------- lr & optimizers
def lr_schedule(cfg, b, R):
    lr0 = cfg.get('lr', b['lr']); s = cfg.get('lr_sched', {}); kind = s.get('kind', 'cosine'); lo = s.get('min', LR_MIN)
    if kind == 'cosine':
        return lambda r: lo + .5 * (lr0 - lo) * (1 + math.cos(math.pi * r / max(1, R - 1)))
    if kind == 'linear':
        return lambda r: lo + (lr0 - lo) * (1 - r / max(1, R - 1))
    if kind == 'constant':
        return lambda r: lr0
    if kind == 'step':
        st, g = s.get('steps', [.5, .75]), s.get('gamma', .1)
        return lambda r: lr0 * g ** sum(r / max(1, R - 1) >= q for q in st)
    if kind == 'warmup':
        W = max(1, int(round(s.get('warm', .1) * R)))
        return lambda r: lr0 * (r + 1) / W if r < W else lo + .5 * (lr0 - lo) * (1 + math.cos(math.pi * (r - W) / max(1, R - 1 - W)))
    if kind == 'wsd':
        W = max(1, int(round(s.get('warm', .05) * R)))
        D = max(1, int(round(s.get('decay', .2) * R)))
        D_start = max(W, R - D)
        def fn(r):
            if r < W:
                return lr0 * (r + 1) / W
            if r < D_start:
                return lr0
            frac = (r - D_start) / max(1, R - 1 - D_start)
            return lo + (lr0 - lo) * (1.0 - frac)
        return fn
    raise ValueError(kind)


def make_optimizer(cfg, b, params, pipe):
    opt_kind = cfg.get('opt', 'sgd')
    wd = cfg.get('wd', b['wd'])
    lr0 = cfg.get('lr', b['lr'])
    if opt_kind == 'adamw':
        # Never apply weight decay to 1D params (LN/BN/bias) or positional/cls embeddings
        decay = [q for q in params if q.ndim >= 2]
        no_decay = [q for q in params if q.ndim < 2]
        groups = [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.)]
        return torch.optim.AdamW(groups, lr=lr0, betas=tuple(cfg.get('adam_betas', (0.9, 0.999))))
    if pipe['wd_bn_bias']:
        groups = [dict(params=params, weight_decay=wd)]
    else:
        groups = [dict(params=[q for q in params if q.ndim > 1], weight_decay=wd),
                  dict(params=[q for q in params if q.ndim <= 1], weight_decay=0.)]
    return torch.optim.SGD(groups, lr=lr0, momentum=cfg.get('beta', .9), nesterov=bool(cfg.get('nesterov', False)))


def save_ckpt(cfg, t, r, R, body, head, lr, tasks, memory):
    d = Path(cfg['save']['dir']); d.mkdir(parents=True, exist_ok=True)
    torch.save(dict(body=body.state_dict(), head=head.state_dict(), task=t, update=r, R=R, lr=lr, run_id=cfg.get('run_id'),
                    memory=[m.copy() for m in memory], config=cfg), d / f't{t}_r{r}.pt')


# ---------------------------------------------------------------- run
def run(cfg, data_root, out_path=None):
    global B
    B = cfg.get('batch', 200)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    name = cfg['benchmark']; b = BENCH[name]; s = cfg['schedule']; T = cfg['tasks']
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'] % 2**32)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    gen = torch.Generator(device=dev); gen.manual_seed(cfg['seed'])
    t0 = time.time()
    X, Y, TX, TY, tasks = load(cfg, dev, data_root)
    body, head, use_cl = body_and_head(name, b['classes'], cfg)
    body = body.to(dev)
    if use_cl:
        body = body.to(memory_format=torch.channels_last)
    head = head.to(dev)
    params = list(body.parameters()) + list(head.parameters())
    pipe = dict(PIPELINE, **cfg.get('pipeline', {}))
    amp = dev.type == 'cuda' and name not in ('rmnist', 'pmnist') and pipe['precision'] == 'bf16'
    aug = pipe['aug']
    img_size = cfg.get('img_size')
    arch_str = str(cfg.get('arch', '') or '')
    norm_stats = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) if 'augreg' in arch_str else (
        tuple(tuple(v) for v in cfg['norm_stats']) if 'norm_stats' in cfg else None
    )
    cl_method = cfg.get('cl_method', 'er')   # 'er' | 'icarl' | 'derpp'
    kd_weight = float(cfg.get('kd_weight', 1.0))
    kd_temp = float(cfg.get('kd_temp', 2.0))
    der_alpha = float(cfg.get('der_alpha', 0.5))
    persist_opt = bool(cfg.get('persist_opt', False))
    freeze_bn_last = bool(cfg.get('freeze_bn_last_window', False))
    log_every = cfg.get('log_every')
    val_log_every = cfg.get('val_log_every')

    mem_rng = np.random.default_rng([cfg['seed'], 1])
    memory = []           # per finished task: index array
    memory_logits = []    # for DER++: stored logits aligned with `memory`
    memory_seen = []      # for DER++: per-exemplar seen-class count at storage time (prevents distilling untrained logits)
    teacher_body, teacher_head, prev_seen = None, None, 0
    acc = np.full((T, T), np.nan)
    trace = []; loss_log = []
    counts = dict(forward=0, backward=0, probe_forward=0, eval_forward=0)
    max_steps = cfg.get('max_steps')
    opt = make_optimizer(cfg, b, params, pipe) if persist_opt else None

    def fetch_x(idx_np):
        if X.device == dev:
            return X[torch.from_numpy(idx_np).to(dev)]
        return X[torch.from_numpy(idx_np)].to(dev, non_blocking=True)

    def fetch_tx(idx_np):
        if TX.device == dev:
            return TX[torch.from_numpy(idx_np).to(dev)]
        return TX[torch.from_numpy(idx_np)].to(dev, non_blocking=True)

    for t, (tr, te, seen) in enumerate(tasks):
        R = round(cfg.get('epochs', EPOCHS) * len(tr) / B * (1 + cfg['theta'] * t))
        mem = cfg['memory']
        if memory:
            if mem['kind'] == 'fixed':
                q = quotas(mem['size'], len(memory))
                pool = np.concatenate([m[:k] for m, k in zip(memory, q)])
                pool_logits = torch.cat([ml[:k] for ml, k in zip(memory_logits, q)], dim=0) if cl_method == 'derpp' else None
                pool_seen = torch.cat([ms[:k] for ms, k in zip(memory_seen, q)], dim=0) if cl_method == 'derpp' else None
            else:
                pool = np.concatenate(memory)
                pool_logits = torch.cat(memory_logits, dim=0) if cl_method == 'derpp' else None
                pool_seen = torch.cat(memory_seen, dim=0) if cl_method == 'derpp' else None
        else:
            pool, pool_logits, pool_seen = None, None, None
        pool_idx_map = {int(idx): pos for pos, idx in enumerate(pool)} if (cl_method == 'derpp' and pool is not None) else None

        srng = np.random.default_rng([cfg['seed'], 2, t])
        new = Stream(tr, srng)
        old = Stream(pool, srng) if pool is not None else None
        union = Stream(np.concatenate([tr, pool]) if pool is not None else tr, srng) if s['kind'] == 'union' else None
        plan = offline_counts(s, R, t, seed=cfg['seed']) if pool is not None else None
        assert plan is None or len(plan) == R

        if not persist_opt:
            opt = make_optimizer(cfg, b, params, pipe)
        lr_at = lr_schedule(cfg, b, R)
        save_at = {int(round(f * (R - 1))) for tt, f in cfg.get('save', {}).get('points', []) if tt == t and f < 1}
        save_end = any(tt == t and f >= 1 for tt, f in cfg.get('save', {}).get('points', []))
        smart = s['kind'] == 'smart' and pool is not None
        loss_ctrl = s['kind'] == 'loss_ratio' and pool is not None
        mask = seen if pipe['loss_mask'] == 'seen' and b['kind'] == 'class' else None
        lam = s.get('tau', 0.2 if (smart or loss_ctrl) else 0.)
        hist, used, lams = [], [], []
        body.train(); head.train()
        steps = R if max_steps is None else min(R, max_steps)
        ts = time.time()

        # Optional fixed validation slices for per-step val loss logging
        val_new_idx = te[:min(500, len(te))] if val_log_every else None
        val_old_idx = (np.concatenate([tasks[j][1][:min(200, len(tasks[j][1]))] for j in range(t)])
                       if (val_log_every and t > 0) else None)

        for r in range(steps):
            if r in save_at:
                body.eval(); head.eval(); save_ckpt(cfg, t, r, R, body, head, lr_at(r), tasks, memory); body.train(); head.train()
                if freeze_bn_last and t > 0 and r >= int(round(0.9 * R)):
                    for m in body.modules():
                        if isinstance(m, nn.modules.batchnorm._BatchNorm):
                            m.eval()
            if freeze_bn_last and t > 0 and r == int(round(0.9 * R)):
                for m in body.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.eval()
            for g in opt.param_groups:
                g['lr'] = lr_at(r)
            if pool is None:
                nm, idx = 0, new.take(B)
            elif union is not None:
                idx = union.take(B); is_m = np.isin(idx, pool); idx = np.concatenate([idx[is_m], idx[~is_m]]); nm = int(is_m.sum())
            else:
                if smart:
                    if r > 0 and r % s['z'] == 0:
                        lam = smart_update(s, hist, lam, r, R, lr_at)
                    nm = math.floor(B * lam + .5); lams.append(lam)
                elif loss_ctrl:
                    if r > 0 and r % s.get('z', 50) == 0:
                        lam = loss_ratio_update(s, hist, lam)
                    nm = math.floor(B * lam + .5); lams.append(lam)
                else:
                    nm = plan[r]
                idx = np.concatenate([old.take(nm), new.take(B - nm)])
            used.append(int(nm)); nd = B - nm
            it_dev = torch.from_numpy(idx).to(dev)
            x = prepare(name, fetch_x(idx), True, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats)
            y = Y[it_dev]
            with torch.autocast('cuda', torch.bfloat16, enabled=amp):
                feat = body(x)
            feat = feat.float(); out = head(feat)
            out_ce = out[:, :seen] if (pipe['loss_mask'] == 'seen' and b['kind'] == 'class') else out
            per_ex_ce = F.cross_entropy(out_ce, y, reduction='none')
            loss = per_ex_ce.mean()

            if cl_method == 'icarl' and teacher_body is not None and prev_seen > 0:
                with torch.no_grad():
                    with torch.autocast('cuda', torch.bfloat16, enabled=amp):
                        t_feat = teacher_body(x)
                    t_out = teacher_head(t_feat.float())[:, :prev_seen]
                s_logp = F.log_softmax(out[:, :prev_seen] / kd_temp, dim=1)
                t_prob = F.softmax(t_out / kd_temp, dim=1)
                loss = loss + kd_weight * F.kl_div(s_logp, t_prob, reduction='batchmean') * (kd_temp ** 2)
            elif cl_method == 'derpp' and pool_logits is not None and nm > 0 and prev_seen > 0:
                m_pos = torch.tensor([pool_idx_map[int(i)] for i in idx[:nm]], device=dev, dtype=torch.long)
                ref_logits = pool_logits[m_pos, :prev_seen]
                # Mask out classes unseen when each exemplar was stored and scale by nm/B so small nm does not cause a gradient shock
                col_idx = torch.arange(prev_seen, device=dev).unsqueeze(0)
                valid = (col_idx < pool_seen[m_pos].unsqueeze(1)).float()
                sq = ((out[:nm, :prev_seen] - ref_logits) ** 2) * valid
                per_ex_mse = sq.sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
                loss = loss + der_alpha * (nm / B) * per_ex_mse.mean()

            opt.zero_grad(set_to_none=True); loss.backward()
            if cfg.get('grad_clip'):
                torch.nn.utils.clip_grad_norm_(params, float(cfg['grad_clip']))
            opt.step()
            counts['forward'] += B; counts['backward'] += B

            if smart:
                f, o = feat.detach(), out_ce.detach()
                sm = top_grad(f[:nm], o[:nm], y[:nm]) if nm else probe(
                    name, body, head, X, Y, old.take(PROBE), dev, gen, amp, counts, aug, mask, img_size, use_cl, norm_stats=norm_stats)
                sd = top_grad(f[nm:], o[nm:], y[nm:]) if nd else probe(
                    name, body, head, X, Y, new.peek(PROBE), dev, gen, amp, counts, aug, mask, img_size, use_cl, norm_stats=norm_stats)
                an, cn = float(sm.norm()), float(sd.norm())
                hist.append((an, cn, float(torch.dot(sm, sd)) / max(an * cn, FLOOR)))
            elif loss_ctrl:
                with torch.no_grad():
                    lm = float(per_ex_ce[:nm].mean()) if nm else probe_loss(
                        name, body, head, X, Y, old.take(PROBE), dev, gen, amp, counts, aug, mask, img_size, use_cl, norm_stats=norm_stats)
                    ld = float(per_ex_ce[nm:].mean()) if nd else probe_loss(
                        name, body, head, X, Y, new.peek(PROBE), dev, gen, amp, counts, aug, mask, img_size, use_cl, norm_stats=norm_stats)
                hist.append((lm, ld))

            if log_every and (r % log_every == 0 or r == steps - 1):
                entry = dict(
                    task=t, update=r, lr=float(lr_at(r)), lam=float(nm / B),
                    train_loss=float(loss.detach()),
                    mem_loss=float(per_ex_ce[:nm].detach().mean()) if nm else None,
                    new_loss=float(per_ex_ce[nm:].detach().mean()) if nd else None,
                )
                if val_log_every and (r % val_log_every == 0 or r == steps - 1):
                    body.eval(); head.eval()
                    with torch.no_grad():
                        vx = prepare(name, fetch_tx(val_new_idx), False, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats)
                        vo = head(body(vx).float())
                        if b['kind'] == 'class':
                            vo = vo[:, :seen]
                        entry['val_new_loss'] = float(F.cross_entropy(vo, TY[torch.from_numpy(val_new_idx).to(dev)]))
                        if val_old_idx is not None:
                            vxo = prepare(name, fetch_tx(val_old_idx), False, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats)
                            voo = head(body(vxo).float())
                            if b['kind'] == 'class':
                                voo = voo[:, :seen]
                            entry['val_old_loss'] = float(F.cross_entropy(voo, TY[torch.from_numpy(val_old_idx).to(dev)]))
                    body.train(); head.train()
                    if freeze_bn_last and r >= int(round(0.9 * R)):
                        for m in body.modules():
                            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                                m.eval()
                loss_log.append(entry)

        train_s = time.time() - ts
        if save_end:
            body.eval(); head.eval(); save_ckpt(cfg, t, steps, R, body, head, lr_at(steps - 1), tasks, memory)
        if plan is not None and max_steps is None:
            assert used == plan, 'replay counts diverged from the schedule'
        body.eval(); head.eval()
        with torch.no_grad():
            for j in range(t + 1):
                te_j = tasks[j][1]; correct = 0
                for k in range(0, len(te_j), 250):
                    sl = te_j[k:k + 250]
                    it_dev = torch.from_numpy(sl).to(dev)
                    with torch.autocast('cuda', torch.bfloat16, enabled=amp):
                        o = head(body(prepare(name, fetch_tx(sl), False, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats)).float())
                    if b['kind'] == 'class':
                        o = o[:, :seen]
                    correct += int((o.argmax(1) == TY[it_dev]).sum()); counts['eval_forward'] += len(sl)
                acc[t, j] = 100. * correct / len(te_j)
        trace.append(dict(task=t, updates=R, steps_run=steps, replay=used, replay_total=int(sum(used)),
                          pool=0 if pool is None else int(len(pool)),
                          lam_at_updates=lams[::s.get('z', 50)] if (smart or loss_ctrl) else None,
                          train_seconds=train_s, seconds_per_update=train_s / max(steps, 1)))
        keep = tr[mem_rng.permutation(len(tr))]
        if mem['kind'] == 'fraction':
            keep = keep[:int(round(mem['delta'] * len(tr)))]
        elif mem['kind'] == 'fixed':
            keep = keep[:mem['size']]
        memory.append(keep)
        if cl_method == 'derpp':
            with torch.no_grad():
                stored = []
                for k in range(0, len(keep), 250):
                    sl = keep[k:k + 250]
                    with torch.autocast('cuda', torch.bfloat16, enabled=amp):
                        lo = head(body(prepare(name, fetch_x(sl), False, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats)).float())
                    stored.append(lo.detach())
                memory_logits.append(torch.cat(stored, dim=0))
                memory_seen.append(torch.full((len(keep),), seen, device=dev, dtype=torch.long))
        if cl_method == 'icarl':
            teacher_body = copy.deepcopy(body).eval()
            teacher_head = copy.deepcopy(head).eval()
        prev_seen = seen
        if cfg.get('stop_after_task') is not None and t + 1 >= cfg['stop_after_task']:
            T = t + 1; acc = acc[:T, :T]; break

    stage = float(np.mean([np.mean(acc[i, :i + 1]) for i in range(T)]))
    final = float(np.mean(acc[T - 1]))
    res = dict(status='PASS', config=cfg, stage_average_accuracy=stage, final_average_accuracy=final,
               accuracy_matrix=acc.tolist(), trace=trace, counts=counts, wall_seconds=time.time() - t0,
               device=torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu', torch=torch.__version__)
    if loss_log:
        res['loss_log'] = loss_log
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out_path) + '.tmp'); tmp.write_text(json.dumps(res)); tmp.replace(out_path)
    return res


def top_grad(f, o, y):
    """Mean-CE gradient of the linear head (weight, bias) for one source, from the shared forward."""
    g = torch.softmax(o, 1); g[torch.arange(len(y), device=y.device), y] -= 1; g = g / len(y)
    return torch.cat([(g.T @ f).reshape(-1), g.sum(0)])


def _fetch_dev(X, idx, dev):
    if X.device == dev:
        return X[torch.from_numpy(idx).to(dev)]
    return X[torch.from_numpy(idx)].to(dev, non_blocking=True)


def probe(name, body, head, X, Y, idx, dev, gen, amp, counts, aug='basic', mask=None, img_size=None, use_cl=True, norm_stats=None):
    """Gradient statistics for a source absent from the batch, restoring BatchNorm running stats."""
    saved = [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
             for m in body.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    it_dev = torch.from_numpy(idx).to(dev)
    with torch.no_grad():
        with torch.autocast('cuda', torch.bfloat16, enabled=amp):
            f = body(prepare(name, _fetch_dev(X, idx, dev), True, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats))
        f = f.float(); o = head(f)
        if mask is not None:
            o = o[:, :mask]
        for m, rm, rv, nb in saved:
            m.running_mean.copy_(rm); m.running_var.copy_(rv); m.num_batches_tracked.copy_(nb)
    counts['probe_forward'] += len(idx)
    return top_grad(f, o, Y[it_dev])


def probe_loss(name, body, head, X, Y, idx, dev, gen, amp, counts, aug='basic', mask=None, img_size=None, use_cl=True, norm_stats=None):
    """Mean CE loss for a source absent from the batch, restoring BatchNorm running stats."""
    saved = [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
             for m in body.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    it_dev = torch.from_numpy(idx).to(dev)
    with torch.no_grad():
        with torch.autocast('cuda', torch.bfloat16, enabled=amp):
            f = body(prepare(name, _fetch_dev(X, idx, dev), True, gen, aug, img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats))
        f = f.float(); o = head(f)
        if mask is not None:
            o = o[:, :mask]
        for m, rm, rv, nb in saved:
            m.running_mean.copy_(rm); m.running_var.copy_(rv); m.num_batches_tracked.copy_(nb)
    counts['probe_forward'] += len(idx)
    return float(F.cross_entropy(o, Y[it_dev]))


def smart_update(s, hist, lam, r, R, lr_at):
    """Smart Replay Eq. (19)-(20) update."""
    a, b, c = np.mean(hist[-s['z']:], axis=0)
    logw = s['drho'] * (r - R) / R
    if logw > math.log(np.finfo(float).max):
        return lam
    w = math.exp(logw)
    bracket = w * a * a / max(b * b, FLOOR) + (1 - w) * a * c / max(b, math.sqrt(FLOOR)) - 1
    raw = lam + lr_at(r) * s['gamma'] * bracket
    return float(np.clip(raw, 0, 1)) if np.isfinite(raw) else lam


def loss_ratio_update(s, hist, lam):
    """Second adaptive controller: EMA of memory loss share L_mem^p / (L_mem^p + L_new^p)."""
    z = s.get('z', 50)
    alpha = float(s.get('alpha', 0.3))
    power = float(s.get('power', 1.0))
    lo, hi = float(s.get('min_lam', 0.05)), float(s.get('max_lam', 0.95))
    lm, ld = np.mean(hist[-z:], axis=0)
    lm_p = max(float(lm), FLOOR) ** power
    ld_p = max(float(ld), FLOOR) ** power
    target = lm_p / (lm_p + ld_p)
    raw = (1.0 - alpha) * lam + alpha * target
    return float(np.clip(raw, lo, hi)) if np.isfinite(raw) else lam


if __name__ == '__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text())
    res = run(cfg, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps({k: res[k] for k in ('stage_average_accuracy', 'final_average_accuracy', 'wall_seconds')}))
