#!/usr/bin/env python3
"""Current shared F4 data, model, update, and scoring functions."""
import gzip, math, struct
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
ART=Path(__file__).resolve().parent/'data'/'artifacts'
DATA=Path(__file__).resolve().parent/'data'
SOURCE=DATA
R=1200; BATCH=200; ANGLES=[0,30,60,90,120]; FLOOR=1e-12

def raw(path,prefix,n):
    xb=gzip.decompress((path/(prefix+'-images-idx3-ubyte.gz')).read_bytes()); yb=gzip.decompress((path/(prefix+'-labels-idx1-ubyte.gz')).read_bytes())
    assert struct.unpack('>IIII',xb[:16])==(2051,n,28,28)
    assert struct.unpack('>II',yb[:8])==(2049,n)
    return np.frombuffer(xb,np.uint8,offset=16).reshape(n,28,28),np.frombuffer(yb,np.uint8,offset=8).astype(np.int64)
def rotate_tensor(images,angle):
    if angle: images=np.stack([np.asarray(Image.fromarray(im).rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor=0)) for im in images])
    return torch.from_numpy(images.reshape(len(images),784).astype(np.float32)/255.)
class Stream:
    def __init__(self,ids,seed): self.ids=np.array(ids); self.rng=np.random.default_rng(seed); self.order=self.rng.permutation(self.ids); self.offset=0
    def take(self,n):
        out=[]
        while n:
            k=min(n,len(self.order)-self.offset); out.append(self.order[self.offset:self.offset+k]); self.offset+=k; n-=k
            if self.offset==len(self.order): self.order=self.rng.permutation(self.ids); self.offset=0
        return np.concatenate(out) if out else np.empty(0,dtype=np.int64)
def datasets(seed, official, rawx, rawy, testdata):
    rng=np.random.default_rng(seed); parts=rng.permutation(60000).reshape(5,12000)
    xs=[]; ys=[]; tr=[]; sentinel=[]; val=[]; fallback=[]; memories=[]; panels=[]
    start=512 if official else 1024
    for d,angle in enumerate(ANGLES):
        ids=parts[d]; xs.append(rotate_tensor(rawx[ids],angle)); ys.append(torch.from_numpy(rawy[ids])); base=d*12000
        sentinel.append(np.arange(base,base+256)); val.append(np.arange(base+256,base+512)); fallback.append(np.arange(base+512,base+1024))
        tr.append(np.arange(base+start,base+12000)); memories.append(rng.permutation(tr[-1])); panels.append(rng.choice(tr[-1],256,replace=False))
    x=torch.cat(xs); y=torch.cat(ys)
    held=np.concatenate(sentinel+val+([] if official else fallback)); trained=np.concatenate(tr)
    assert len(np.intersect1d(held,trained))==0 and len(np.unique(parts))==60000
    np.savez_compressed(ART/f'seed_{seed}_splits.npz',original_partitions=parts,training=np.stack(tr),sentinel=np.stack(sentinel),validation=np.stack(val),fallback_test=np.stack(fallback) if not official else np.empty(0),buffer_order=np.stack(memories),new_panels=np.stack(panels))
    if official: tx,ty,tid=testdata
    else: tx,ty,tid=x,y,fallback
    return {'x':x,'y':y,'tr':tr,'sentinel':sentinel,'val':val,'memory':memories,'panel':panels,'test_x':tx,'test_y':ty,'test_ids':tid}
def make_model(seed):
    torch.manual_seed(seed); return nn.Sequential(nn.Linear(784,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,10))
def lr(r): return .0001+.5*(.01-.0001)*(1+math.cos(math.pi*r/(R-1)))
def count(c,cat,kind,n):
    for suffix,num in [('examples',n),('calls',1)]: c[f'{cat}_{kind}_{suffix}']=c.get(f'{cat}_{kind}_{suffix}',0)+int(num)
def loss_grad(model,params,x,y,ids,counts,cat):
    loss=nn.functional.cross_entropy(model(x[ids]),y[ids]); grads=torch.autograd.grad(loss,params)
    count(counts,cat,'forward',len(ids)); count(counts,cat,'backward',len(ids)); return float(loss.detach()),grads
def ce(model,x,y,ids,counts,cat):
    with torch.no_grad(): loss=float(nn.functional.cross_entropy(model(x[ids]),y[ids]))
    count(counts,cat,'forward',len(ids)); return loss
def normcos(gm,gd):
    a=torch.cat([g.reshape(-1) for g in gm[-2:]]); b=torch.cat([g.reshape(-1) for g in gd[-2:]])
    an=float(a.norm()); bn=float(b.norm()); denom=an*bn
    return an,bn,float(torch.dot(a,b))/max(denom,FLOOR),denom<FLOOR
def score(model,ds,phase,counts):
    if phase=='calibration': x,y,ids=ds['x'],ds['y'],ds['val']
    else: x,y,ids=ds['test_x'],ds['test_y'],ds['test_ids']
    result=[]
    with torch.no_grad():
        for group in ids:
            correct=0
            for j in range(0,len(group),512):
                ix=group[j:j+512]; correct+=int((model(x[ix]).argmax(1)==y[ix]).sum()); count(counts,'evaluation_'+phase,'forward',len(ix))
            result.append(100.*correct/len(group))
    return result
