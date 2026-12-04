#!/usr/bin/env python3
"""Current T5 benchmark, Smart Replay, and stream audit dependencies."""
import hashlib, math, time
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
import f4_base as f
from policy_core import ExposurePolicy, FAMILIES, target_old, constant_counts, cumulative_counts, half_up, ramp_profile
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'
R=1200; B=200; CAL=[2027,2029]; EVAL=[1729,2718,31415,16180,14142]
PROFILES=[-1]+list(range(9))
SEQUENCE=[('rot',0),('perm',0),('rot',10),('perm',1),('rot',25),('perm',2),('rot',90),('perm',3),('rot',135),('perm',4)]

def checkstop(): return None

def checkseed(seed,phase):
    assert phase in ('calibration','evaluation') and seed in (CAL if phase=='calibration' else EVAL), 'Seed/phase mismatch'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a): return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def hupdate(h,a): h.update(np.asarray(a,dtype='<i8').tobytes())

def split(seed,phase,save=False):
    checkseed(seed,phase); rng=np.random.default_rng(seed); parts=rng.permutation(60000).reshape(10,6000)
    tr=[]; memory=[]; panel=[]; sentinel=[]; val=[]
    for d in range(10):
        tr.append(np.arange(d*6000+512,(d+1)*6000)); memory.append(rng.permutation(tr[-1])); panel.append(rng.choice(tr[-1],256,replace=False))
        sentinel.append(np.arange(d*6000,d*6000+256)); val.append(np.arange(d*6000+256,d*6000+512))
    arrays={'original_partitions':parts,'training':np.stack(tr),'buffer_order':np.stack(memory),'new_panels':np.stack(panel),'sentinel':np.stack(sentinel),'validation':np.stack(val)}
    assert not np.intersect1d(np.concatenate(sentinel+val),np.concatenate(tr)).size
    p=OUT/'splits'/f'seed_{seed}.npz'
    if save:
        p.parent.mkdir(parents=True,exist_ok=True); assert not p.exists(); np.savez_compressed(p,**arrays)
    else:
        prior=np.load(p)
        for k,a in arrays.items(): np.testing.assert_array_equal(prior[k],a)
    return {'tr':tr,'memory':memory,'sentinel':sentinel,'val':val,'parts':parts}, {'seed':seed,'phase':phase,'file':str(p),'sha256':sha(p),'arrays':{k:ah(v) for k,v in arrays.items()}}
def transform(images,d,perms):
    kind,value=SEQUENCE[d]
    x=f.rotate_tensor(images,value if kind=='rot' else 0)
    return x if kind=='rot' else x[:,perms[value]]
class Sources:
    def __init__(self,ds,seed,d,b,profile=None):
        self.d=d; self.profile=profile; self.offset=0
        self.new=f.Stream(ds['tr'][d],seed*100+10*d+1)
        pools=[m[:int(len(m)*b)] for m in ds['memory'][:d]]
        if profile is None: self.memory=f.Stream(np.concatenate(pools),seed*100+10*d+2) if d else None
        else:
            assert d in (8,9) and profile in PROFILES
            self.weights=np.ones(d)
            if 0<=profile<d: self.weights[profile]=3
            self.cdf=np.cumsum(self.weights/self.weights.sum()); self.cdf[-1]=1.
            self.u=np.random.default_rng(seed*100+10*d+5).random(target_old(d))
            self.per_source=[f.Stream(pool,seed*10000+d*100+source) for source,pool in enumerate(pools)]
            self.source_ids=np.searchsorted(self.cdf,self.u,side='right').astype(np.int64)
    def take(self,nm):
        if self.profile is None: mids=self.memory.take(nm) if nm else np.empty(0,dtype=np.int64)
        else:
            selected=self.source_ids[self.offset:self.offset+nm]; self.offset+=nm; mids=np.empty(nm,dtype=np.int64)
            for source,stream in enumerate(self.per_source):
                where=np.flatnonzero(selected==source); mids[where]=stream.take(len(where))
        return mids,self.new.take(B-nm)
def signature(ds,seed,d,b,counts,steps=None,profile=None):
    src=Sources(ds,seed,d,b,profile); oh=hashlib.sha256(); nh=hashlib.sha256(); sh=[hashlib.sha256() for _ in range(d)]; sc=[0]*d
    for r,nm in enumerate(counts):
        mids,nids=src.take(nm); hupdate(oh,mids); hupdate(nh,nids)
        if steps is not None: assert steps[r]['training_indices_sha256']==ah(np.concatenate([mids,nids]))
        for i in range(d):
            ids=mids[mids//6000==i]; hupdate(sh[i],ids); sc[i]+=len(ids)
    result={'domain':d,'old_total':sum(counts),'new_total':R*B-sum(counts),'old_ordered_sha256':oh.hexdigest(),'new_ordered_sha256':nh.hexdigest(),'per_source':[{'domain':i,'count':sc[i],'ordered_sha256':sh[i].hexdigest()} for i in range(d)]}
    if profile is not None:
        result.update(profile=profile,source_ids_sha256=ah(src.source_ids),common_uniform_sha256=hashlib.sha256(src.u.tobytes()).hexdigest(),weights=src.weights.tolist())
    return result
def audit(stage,ds,seed,b,profile=None):
    d=stage['domain']; counts=[s['memory_count'] for s in stage['steps']]; sig=signature(ds,seed,d,b,counts,stage['steps'],profile)
    same=signature(ds,seed,d,b,cumulative_counts([Fraction(sum(counts),R)]*R),profile=profile)
    assert sig==same
    return sig|{'all_batch_hashes_reconstructed':True,'batch_hashes_checked':R,'counts_sha256':ah(counts),'constant_same_total_ordered_streams_match':True}
def smart_update(lam,eta,r,delta,hist,gamma):
    assert len(hist)==r and r%50==0 and r>0
    a,b,c=np.mean(hist[-50:],axis=0); logw=delta*(r-R)/R
    rec={'r':r,'ahat':float(a),'bhat':float(b),'chat':float(c),'gamma':gamma,'delta_rho':delta,'eta':eta,'logW':logw,'interval_start':r-50,'interval_end_exclusive':r,'denominator_safeguard':bool(b*b<f.FLOOR),'projected':False,'hold_reason':None}
    if logw>math.log(np.finfo(float).max): rec['hold_reason']='exp_overflow'; return lam,rec
    w=math.exp(logw); bracket=w*a*a/max(b*b,f.FLOOR)+(1-w)*a*c/max(b,math.sqrt(f.FLOOR))-1; raw=lam+eta*gamma*bracket
    if not np.isfinite(raw): rec['hold_reason']='controller_nonfinite'; return lam,rec
    rec.update(W=w,bracket=float(bracket),raw_lambda=float(raw),projected=bool(raw<0 or raw>1)); return float(np.clip(raw,0,1)),rec
def domain(model,opt,ds,seed,d,b,arm,param,phase,counts,profile=None):
    checkstop(); began=time.time(); params=list(model.parameters()); x,y=ds['x'],ds['y']; src=Sources(ds,seed,d,b,profile)
    policy=ExposurePolicy(arm,d,R,B) if d and arm in FAMILIES+('task_count',) else None
    fixed=cumulative_counts([Fraction(str(param))*B]*R) if d and arm=='fixed' else None
    lam=.2 if d and arm=='smart' else 0.; hist=[]; controls=[]; steps=[]; control_cpu=0.; stats_cpu=0.; floors=0
    if d and arm=='smart':
        old=np.concatenate([m[:int(len(m)*b)] for m in ds['memory'][:d]])
        dp=f.Stream(ds['tr'][d],seed*100+10*d+3); mp=f.Stream(old,seed*100+10*d+4)
    for r in range(R):
        checkstop(); eta=f.lr(r)
        for group in opt.param_groups: group['lr']=eta
        if policy is not None:
            if policy.needs_observation:
                nc=f.ce(model,x,y,ds['sentinel'][d],counts,'policy_observation_new')
                oc=[f.ce(model,x,y,ds['sentinel'][i],counts,'policy_observation_old') for i in range(d)]
                nm,control=policy.step(r,nc,oc)
            else: nm,control=policy.step(r)
            lam=control['ratio_requested']
        elif fixed is not None: nm=fixed[r]; lam=param
        elif d and arm=='smart':
            if r>0 and r%50==0:
                start=time.process_time(); lam,control=smart_update(lam,eta,r,param[1],hist,param[0]); control_cpu+=time.process_time()-start; controls.append(control)
            nm=math.floor(B*lam+.5)
        else: nm=0
        nd=B-nm; mids,nids=src.take(nm)
        lm,gm=f.loss_grad(model,params,x,y,mids,counts,'training') if nm else (None,None)
        ld,gd=f.loss_grad(model,params,x,y,nids,counts,'training') if nd else (None,None)
        if d and arm=='smart':
            sm,sd=gm,gd
            if sm is None: _,sm=f.loss_grad(model,params,x,y,mp.take(40),counts,'controller_boundary_probe')
            if sd is None: _,sd=f.loss_grad(model,params,x,y,dp.take(40),counts,'controller_boundary_probe')
            start=time.process_time(); a,bb,c,floor=f.normcos(sm,sd); stats_cpu+=time.process_time()-start; hist.append((a,bb,c)); floors+=int(floor)
        opt.zero_grad(set_to_none=True)
        for j,p in enumerate(params): p.grad=gm[j]*(nm/B)+gd[j]*(nd/B) if nm and nd else gm[j] if nm else gd[j]
        opt.step(); assert (lm is None or math.isfinite(lm)) and (ld is None or math.isfinite(ld))
        steps.append({'r':r,'eta':eta,'memory_count':nm,'new_count':nd,'lambda':lam,'lambda_effective':nm/B,'training_indices_sha256':ah(np.concatenate([mids,nids]))})
    assert all(torch.isfinite(p).all() for p in params)
    stage={'domain':d,'steps':steps,'endpoint_accuracies':f.score(model,ds,phase,counts),'runtime_seconds':time.time()-began,'policy_state':policy.state() if policy else None,'smart_controls':controls,'smart_norm_cosine_history':hist,'smart_cosine_floor_count':floors,'controller_cpu_seconds':control_cpu,'statistics_cpu_seconds':stats_cpu}
    stage['stream_audit']=audit(stage,ds,seed,b,profile)
    if policy:
        assert stage['stream_audit']['old_total']==target_old(d)
        stage['ramp_clipping_count']=sum(v in (0,1) for v in policy.ratios) if arm=='i' else 0
    if profile is not None:
        path=OUT/'streams'/f'{phase}_s{seed}_b{b:.2f}_p{profile}_d{d}.npz'; path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,source_ids=src.source_ids,common_uniform=src.u,old_counts=np.array(constant_counts(d)))
        stage['allocation_stream_file']=str(path); stage['allocation_stream_sha256']=sha(path)
    return stage
