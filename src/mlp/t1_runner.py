#!/usr/bin/env python3
"""MLP training runner and integer replay-count allocation utilities."""
import hashlib, math, time
from fractions import Fraction
import numpy as np
import torch
import f4_base as f
R=1200; BATCH=200; DATA=None

def checkstop(): return None

def ahash(a): return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def half(x): return (2*x.numerator+x.denominator)//(2*x.denominator)
def allocate(ratios):
    total=Fraction(0); prev=0; result=[]
    for ratio in ratios:
        total+=BATCH*ratio; nxt=half(total); result.append(nxt-prev); prev=nxt
    return result
def streams(ds,seed,d,buffer):
    old=np.concatenate([m[:int(len(m)*buffer)] for m in ds['memory'][:d]]) if d else np.empty(0,dtype=np.int64)
    return f.Stream(ds['tr'][d],seed*100+10*d+1),f.Stream(old,seed*100+10*d+2) if d else None
def expected_stream(ds,seed,d,buffer,old_total):
    new,memory=streams(ds,seed,d,buffer)
    return {'domain':d,'old_total':old_total,'new_total':R*BATCH-old_total,'old_stream_sha256':ahash(memory.take(old_total) if old_total else []),'new_stream_sha256':ahash(new.take(R*BATCH-old_total))}
def audit_stage(stage,ds,seed,buffer,counts):
    d=stage['domain']; new,memory=streams(ds,seed,d,buffer); oh=hashlib.sha256(); nh=hashlib.sha256()
    assert len(stage['steps'])==R
    for r,(step,nm) in enumerate(zip(stage['steps'],counts)):
        assert step['r']==r and step['memory_count']==nm and step['new_count']==BATCH-nm
        assert abs(step['eta']-f.lr(r))<1e-16
        mids=memory.take(nm) if nm else np.empty(0,dtype=np.int64); nids=new.take(BATCH-nm)
        assert step['training_indices_sha256']==ahash(np.concatenate([mids,nids]))
        oh.update(np.asarray(mids,dtype='<i8').tobytes()); nh.update(np.asarray(nids,dtype='<i8').tobytes())
    result={'domain':d,'old_total':sum(counts),'new_total':R*BATCH-sum(counts),'old_stream_sha256':oh.hexdigest(),'new_stream_sha256':nh.hexdigest()}
    assert result==expected_stream(ds,seed,d,buffer,sum(counts))
    return result|{'all_batch_hashes_reconstructed':True,'batch_hashes_checked':R,'matches_constant_same_exposure_ordered_streams':True}
def train_domain(model,opt,ds,seed,d,b,p,counts,stage):
    start=time.time(); new,memory=streams(ds,seed,d,b); params=list(model.parameters()); x,y=ds['x'],ds['y']
    for r,nm in enumerate(p['counts']):
        checkstop(); nd=BATCH-nm; eta=f.lr(r)
        for group in opt.param_groups: group['lr']=eta
        mids=memory.take(nm) if nm else np.empty(0,dtype=np.int64); nids=new.take(nd)
        lm,gm=f.loss_grad(model,params,x,y,mids,counts,'training') if nm else (None,None)
        ld,gd=f.loss_grad(model,params,x,y,nids,counts,'training') if nd else (None,None)
        opt.zero_grad(set_to_none=True)
        for j,param in enumerate(params):
            if nm and nd: param.grad=gm[j]*(nm/BATCH)+gd[j]*(nd/BATCH)
            elif nm: param.grad=gm[j]
            else: param.grad=gd[j]
        opt.step()
        assert (lm is None or math.isfinite(lm)) and (ld is None or math.isfinite(ld))
        stage['steps'].append({'r':r,'eta':eta,'lambda_effective':nm/BATCH,'memory_count':nm,'new_count':nd,'lM_batch':lm,'lD_batch':ld,'training_indices_sha256':ahash(np.concatenate([mids,nids]))})
    assert all(torch.isfinite(param).all() for param in params)
    checkstop(); stage['endpoint_accuracies']=f.score(model,ds,'evaluation',counts); stage['runtime_seconds']=time.time()-start
