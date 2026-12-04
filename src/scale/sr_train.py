"""Smart Replay paper setting (Chen et al., CVPR 2026, Sec. 5.1 and App. A), GPU-resident.

Usage: python3 src/scale/sr_train.py CONFIG.json DATA_ROOT [OUT.json]

Optional config keys (defaults give the paper setting used for every run at scale): epochs (20),
benchmark 'pmnist' (Perm-5), batch (B, 200; R scales as 1/B so examples per task are fixed), beta (SGD
momentum, 0.9), lr (peak lr, per benchmark), lr_sched {kind: cosine|constant|step|warmup, min: 1e-4,
warm: 0.1, steps: [0.5, 0.75], gamma: 0.1}, save {dir, points: [[task, frac], ...]} (model checkpoints).

One run = one config dict. The training step and the Smart Replay controller are ported from
our earlier Mammoth-based implementation (model `er_budget`): one forward pass over the mixed batch, memory examples first, mean cross-entropy
over the batch; the controller reads per-source gradients of the top layer only (paper Sec. 5.1)
from that same forward pass, averages the last z=50 of them, and updates
    lam <- clip(lam + eta_r * gamma * [w a^2/b^2 + (1-w)(a/b)cos - 1], 0, 1),  w = exp(drho (r-R)/R)
every z updates (r > 0). A source that is absent from a batch is probed with 40 examples.

Paper settings: SGD momentum 0.9, batch 200, cosine from lr to 1e-4 within each task, weight decay
1e-4 (Tiny-ImageNet) or 5e-4. Budget: R_t = (e n / B)(1 + theta (t-1)) updates for task t = 1..T,
e = 20. Memory: delta = 0.1 of each task (limited), all prior data (unlimited), or a fixed total
of K examples split in nested equal shares (small buffers). The current task is added to memory
only when it ends. Class-IL accuracy is over the classes seen so far. Stage-averaged accuracy
A = 1/T sum_i 1/i sum_{j<=i} A_ij.
"""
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
PIPELINE = dict(precision='fp32', loss_mask='all', wd_bn_bias=True, aug='basic')   # frozen in the registration amendment
BENCH = {
    'cifar100': dict(data='cifar100', classes=100, lr=.1, wd=5e-4, kind='class'),
    'cifar10': dict(data='cifar10', classes=10, lr=.1, wd=5e-4, kind='class'),
    'tiny': dict(data='tiny', classes=200, lr=.1, wd=1e-4, kind='class'),
    'rmnist': dict(data='mnist', classes=10, lr=.01, wd=5e-4, kind='domain'),
    'pmnist': dict(data='mnist', classes=10, lr=.01, wd=5e-4, kind='domain'),   # Perm-5, permutations in src/mlp/data
}
PERMS = Path(__file__).resolve().parent.parent / 'mlp' / 'data' / 'public_pixel_permutations.npy'
MEAN = {'cifar100': (.5071, .4865, .4409), 'cifar10': (.4914, .4822, .4465), 'tiny': (.485, .456, .406)}
PYCIL_MEAN, PYCIL_STD = (.5071, .4867, .4408), (.2675, .2565, .2761)
STD = {'cifar100': (.2673, .2564, .2762), 'cifar10': (.2470, .2435, .2616), 'tiny': (.229, .224, .225)}


# ---------------------------------------------------------------- backbones (App. A)
class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.sc = nn.Sequential() if s == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class CifarResNet18(nn.Module):
    """3x3 conv stem with 64 channels, [2,2,2,2] BasicBlocks, [64,128,256,512]: 11.2M parameters."""
    def __init__(self):
        super().__init__()
        layers, i = [nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU()], 64
        for o, s in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [Block(i, o, s), Block(o, o, 1)]; i = o
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.f(x)


def body_and_head(name, classes):
    if name in ('rmnist', 'pmnist'):   # 784 -> 256 -> 128, ReLU: 235.1K parameters with the 10-way head
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()), nn.Linear(128, classes)
    if name == 'tiny':     # torchvision ResNet-34: 7x7 stem, max pool, [3,4,6,3] BasicBlocks
        import torchvision
        m = torchvision.models.resnet34(num_classes=classes); head = m.fc; m.fc = nn.Identity()
        return m, head
    return CifarResNet18(), nn.Linear(512, classes)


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
    """Tasks as (train index array, test index array, classes) over device-resident uint8 tensors."""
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
            a = 30. * t   # 0, 30, 60, 90, 120 degrees (Sec. 5.1)
            X.append(TF.rotate(xtr[ids].unsqueeze(1), a, TF.InterpolationMode.BILINEAR)); Y.append(ytr[ids])
            TX.append(TF.rotate(xte.unsqueeze(1), a, TF.InterpolationMode.BILINEAR)); TY.append(yte)
        n, m = 0, 0
        for t in range(T):
            tasks.append((np.arange(n, n + len(X[t])), np.arange(m, m + len(TX[t])), b['classes'])); n += len(X[t]); m += len(TX[t])
        return torch.cat(X).to(dev), torch.cat(Y).long().to(dev), torch.cat(TX).to(dev), torch.cat(TY).long().to(dev), tasks
    order = rng.permutation(b['classes'])          # class order per seed ("seeds and task orders")
    remap = np.empty(b['classes'], np.int64); remap[order] = np.arange(b['classes'])
    ytr, yte = torch.from_numpy(remap[ytr.numpy()]), torch.from_numpy(remap[yte.numpy()])
    k = b['classes'] // T; tasks = []
    for t in range(T):
        lo, hi = t * k, (t + 1) * k
        tasks.append((np.flatnonzero((ytr >= lo).numpy() & (ytr < hi).numpy()),
                      np.flatnonzero((yte >= lo).numpy() & (yte < hi).numpy()), hi))
    return xtr.permute(0, 3, 1, 2).contiguous().to(dev), ytr.to(dev), xte.permute(0, 3, 1, 2).contiguous().to(dev), yte.to(dev), tasks


def prepare(name, x, train, gen, aug='basic'):
    """uint8 batch -> normalized float batch, with random crop + horizontal flip for training (App. A)."""
    if name in ('rmnist', 'pmnist'):
        return ((x.float() / 255 - .1307) / .3081).flatten(1)
    x = x.float() / 255
    if train:
        n, c, h, w = x.shape; p = h // 8
        xp = F.pad(x, (p, p, p, p))
        i = torch.randint(0, 2 * p + 1, (n,), device=x.device, generator=gen)
        j = torch.randint(0, 2 * p + 1, (n,), device=x.device, generator=gen)
        ar = torch.arange(h, device=x.device)
        rows, cols = (i[:, None] + ar)[:, None, :, None], (j[:, None] + ar)[:, None, None, :]
        x = xp[torch.arange(n, device=x.device)[:, None, None, None], torch.arange(c, device=x.device)[None, :, None, None], rows, cols]
        flip = torch.rand(n, device=x.device, generator=gen) < .5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        if aug == 'pycil':   # PyCIL CIFAR: ColorJitter(brightness=63/255) after crop and flip
            f = 1 + (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * (63 / 255)
            x = (x * f[:, None, None, None]).clamp(0, 1)
    if name == 'tiny':
        x = F.interpolate(x, size=224, mode='bilinear', align_corners=False)   # 224 x 224 input (App. A)
    mean, std = (PYCIL_MEAN, PYCIL_STD) if aug == 'pycil' and name == 'cifar100' else (MEAN[name], STD[name])
    m = torch.tensor(mean, device=x.device)[:, None, None]; s = torch.tensor(std, device=x.device)[:, None, None]
    x = (x - m) / s
    return x.contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------- schedules
def quotas(K, d):
    return [K // d + (i < K % d) for i in range(d)]


def offline_counts(s, R, t):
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
        return list(s['counts'][str(t)])
    else:
        return None
    return [math.floor(B * min(1., max(0., v)) + .5) for v in lam]


# ---------------------------------------------------------------- run
def lr_schedule(cfg, b, R):
    lr0 = cfg.get('lr', b['lr']); s = cfg.get('lr_sched', {}); kind = s.get('kind', 'cosine'); lo = s.get('min', LR_MIN)
    if kind == 'cosine':
        return lambda r: lo + .5 * (lr0 - lo) * (1 + math.cos(math.pi * r / (R - 1)))
    if kind == 'constant':
        return lambda r: lr0
    if kind == 'step':
        st, g = s.get('steps', [.5, .75]), s.get('gamma', .1)
        return lambda r: lr0 * g ** sum(r / (R - 1) >= q for q in st)
    if kind == 'warmup':
        W = max(1, int(round(s.get('warm', .1) * R)))
        return lambda r: lr0 * (r + 1) / W if r < W else lo + .5 * (lr0 - lo) * (1 + math.cos(math.pi * (r - W) / max(1, R - 1 - W)))
    raise ValueError(kind)


def save_ckpt(cfg, t, r, R, body, head, lr, tasks, memory):
    d = Path(cfg['save']['dir']); d.mkdir(parents=True, exist_ok=True)
    torch.save(dict(body=body.state_dict(), head=head.state_dict(), task=t, update=r, R=R, lr=lr, run_id=cfg.get('run_id'),
                    memory=[m.copy() for m in memory], config=cfg), d / f't{t}_r{r}.pt')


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
    body, head = body_and_head(name, b['classes'])
    body = body.to(dev).to(memory_format=torch.channels_last); head = head.to(dev)
    params = list(body.parameters()) + list(head.parameters())
    pipe = dict(PIPELINE, **cfg.get('pipeline', {}))
    amp = dev.type == 'cuda' and name != 'rmnist' and pipe['precision'] == 'bf16'
    aug = pipe['aug']
    mem_rng = np.random.default_rng([cfg['seed'], 1])
    memory = []          # per finished task: index array in a fixed random order
    acc = np.full((T, T), np.nan); trace = []; counts = dict(forward=0, backward=0, probe_forward=0, eval_forward=0)
    max_steps = cfg.get('max_steps')
    for t, (tr, te, seen) in enumerate(tasks):
        R = round(cfg.get('epochs', EPOCHS) * len(tr) / B * (1 + cfg['theta'] * t))
        mem = cfg['memory']
        if memory:
            if mem['kind'] == 'fixed':
                q = quotas(mem['size'], len(memory)); pool = np.concatenate([m[:k] for m, k in zip(memory, q)])
            else:
                pool = np.concatenate(memory)
        else:
            pool = None
        srng = np.random.default_rng([cfg['seed'], 2, t])
        new = Stream(tr, srng)
        old = Stream(pool, srng) if pool is not None else None
        union = Stream(np.concatenate([tr, pool]) if pool is not None else tr, srng) if s['kind'] == 'union' else None
        plan = offline_counts(s, R, t) if pool is not None else None
        assert plan is None or len(plan) == R
        if pipe['wd_bn_bias']:
            groups = [dict(params=params, weight_decay=b['wd'])]
        else:   # no weight decay on BatchNorm parameters and biases (1-D tensors)
            groups = [dict(params=[q for q in params if q.ndim > 1], weight_decay=b['wd']),
                      dict(params=[q for q in params if q.ndim <= 1], weight_decay=0.)]
        opt = torch.optim.SGD(groups, lr=cfg.get('lr', b['lr']), momentum=cfg.get('beta', .9))   # fresh per task
        lr_at = lr_schedule(cfg, b, R)
        save_at = {int(round(f * (R - 1))) for tt, f in cfg.get('save', {}).get('points', []) if tt == t and f < 1}
        save_end = any(tt == t and f >= 1 for tt, f in cfg.get('save', {}).get('points', []))
        smart = s['kind'] == 'smart' and pool is not None
        mask = seen if pipe['loss_mask'] == 'seen' and b['kind'] == 'class' else None
        lam, hist, used, lams = s.get('tau', 0.), [], [], []
        body.train(); head.train()
        steps = R if max_steps is None else min(R, max_steps)
        ts = time.time()
        for r in range(steps):
            if r in save_at:
                body.eval(); head.eval(); save_ckpt(cfg, t, r, R, body, head, lr_at(r), tasks, memory); body.train(); head.train()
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
                else:
                    nm = plan[r]
                idx = np.concatenate([old.take(nm), new.take(B - nm)])
            used.append(int(nm)); nd = B - nm
            it = torch.from_numpy(idx).to(dev)
            x = prepare(name, X[it], True, gen, aug); y = Y[it]
            with torch.autocast('cuda', torch.bfloat16, enabled=amp):
                feat = body(x)
            feat = feat.float(); out = head(feat)
            if pipe['loss_mask'] == 'seen' and b['kind'] == 'class':
                out = out[:, :seen]
            loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            counts['forward'] += B; counts['backward'] += B
            if smart:
                f, o = feat.detach(), out.detach()
                sm = top_grad(f[:nm], o[:nm], y[:nm]) if nm else probe(name, body, head, X, Y, old.take(PROBE), dev, gen, amp, counts, aug, mask)
                sd = top_grad(f[nm:], o[nm:], y[nm:]) if nd else probe(name, body, head, X, Y, new.peek(PROBE), dev, gen, amp, counts, aug, mask)
                an, cn = float(sm.norm()), float(sd.norm())
                hist.append((an, cn, float(torch.dot(sm, sd)) / max(an * cn, FLOOR)))
        train_s = time.time() - ts
        if save_end:
            body.eval(); head.eval(); save_ckpt(cfg, t, steps, R, body, head, lr_at(steps - 1), tasks, memory)
        if plan is not None and max_steps is None:
            assert used == plan, 'replay counts diverged from the schedule'
        body.eval(); head.eval()
        with torch.no_grad():
            for j in range(t + 1):
                te_j = tasks[j][1]; correct = 0
                for k in range(0, len(te_j), 500):
                    it = torch.from_numpy(te_j[k:k + 500]).to(dev)
                    with torch.autocast('cuda', torch.bfloat16, enabled=amp):
                        o = head(body(prepare(name, TX[it], False, gen, aug)).float())
                    if b['kind'] == 'class':
                        o = o[:, :seen]
                    correct += int((o.argmax(1) == TY[it]).sum()); counts['eval_forward'] += len(it)
                acc[t, j] = 100. * correct / len(te_j)
        trace.append(dict(task=t, updates=R, steps_run=steps, replay=used, replay_total=int(sum(used)),
                          pool=0 if pool is None else int(len(pool)), lam_at_updates=lams[::s.get('z', 50)] if smart else None,
                          train_seconds=train_s, seconds_per_update=train_s / max(steps, 1)))
        keep = tr[mem_rng.permutation(len(tr))]
        if mem['kind'] == 'fraction':
            keep = keep[:int(round(mem['delta'] * len(tr)))]
        elif mem['kind'] == 'fixed':
            keep = keep[:mem['size']]
        memory.append(keep)
        if cfg.get('stop_after_task') is not None and t + 1 >= cfg['stop_after_task']:
            T = t + 1; acc = acc[:T, :T]; break
    stage = float(np.mean([np.mean(acc[i, :i + 1]) for i in range(T)]))
    final = float(np.mean(acc[T - 1]))
    res = dict(status='PASS', config=cfg, stage_average_accuracy=stage, final_average_accuracy=final,
               accuracy_matrix=acc.tolist(), trace=trace, counts=counts, wall_seconds=time.time() - t0,
               device=torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu', torch=torch.__version__)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out_path) + '.tmp'); tmp.write_text(json.dumps(res)); tmp.replace(out_path)
    return res


def top_grad(f, o, y):
    """Mean-CE gradient of the linear head (weight, bias) for one source, from the shared forward."""
    g = torch.softmax(o, 1); g[torch.arange(len(y), device=y.device), y] -= 1; g = g / len(y)
    return torch.cat([(g.T @ f).reshape(-1), g.sum(0)])


def probe(name, body, head, X, Y, idx, dev, gen, amp, counts, aug='basic', mask=None):
    """Gradient statistics for a source absent from the batch. BatchNorm running statistics are
    restored afterwards, so a probe never changes the trained network (as in er_budget.grads)."""
    saved = [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
             for m in body.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    it = torch.from_numpy(idx).to(dev)
    with torch.no_grad():
        with torch.autocast('cuda', torch.bfloat16, enabled=amp):
            f = body(prepare(name, X[it], True, gen, aug))
        f = f.float(); o = head(f)
        if mask is not None:
            o = o[:, :mask]
        for m, rm, rv, nb in saved:
            m.running_mean.copy_(rm); m.running_var.copy_(rv); m.num_batches_tracked.copy_(nb)
    counts['probe_forward'] += len(idx)
    return top_grad(f, o, Y[it])


def smart_update(s, hist, lam, r, R, lr_at):
    """er_budget.smart_update with the paper's gamma and delta-rho."""
    a, b, c = np.mean(hist[-s['z']:], axis=0)
    logw = s['drho'] * (r - R) / R
    if logw > math.log(np.finfo(float).max):
        return lam
    w = math.exp(logw)
    bracket = w * a * a / max(b * b, FLOOR) + (1 - w) * a * c / max(b, math.sqrt(FLOOR)) - 1
    raw = lam + lr_at(r) * s['gamma'] * bracket
    return float(np.clip(raw, 0, 1)) if np.isfinite(raw) else lam


if __name__ == '__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text())
    res = run(cfg, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps({k: res[k] for k in ('stage_average_accuracy', 'final_average_accuracy', 'wall_seconds')}))
