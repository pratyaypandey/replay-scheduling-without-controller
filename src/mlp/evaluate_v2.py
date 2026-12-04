#!/usr/bin/env python3
"""Current H04 evaluator over the frozen T1/T5 runtime dependency closure."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import copy, hashlib, importlib.util, json, sys, time, traceback
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
ROOT=Path(os.environ.get('REPLAY_DATA_ROOT',Path(__file__).resolve().parents[2]/'data')).resolve()
RAW=ROOT/'runs'; INPUT=ROOT/'mnist'   # MNIST idx .gz files in INPUT; splits, checkpoints and outputs under RAW
CODE=Path(__file__).resolve().parent; DATA_DIR=CODE/'data'
T1=CODE; T5=CODE
sys.path.insert(0,str(CODE)); import t1_runner as t1
sys.path.insert(0,str(CODE)); import t5_runner as t5
sys.path.insert(0,str(CODE.parent/'schedulers')); import ramp as ramp
f=t1.f
R=1200; B=200
READY=False
DATASETS={}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dump(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(p)

def stop():
    return None

def setup(seed):
    global READY
    if READY: return
    torch.set_num_threads(1); torch.set_num_interop_threads(1); f.R=R; f.checktime=stop
    # Preserve the original training functions while configuring this run directly.
    t5.EVAL=[seed]; t5.CAL=[seed]
    INPUT.mkdir(parents=True,exist_ok=True)
    for prefix in ('train','t10k'):
        for suffix in ('images-idx3-ubyte.gz','labels-idx1-ubyte.gz'):
            assert (INPUT/(prefix+'-'+suffix)).is_file(), f'missing original input {prefix}-{suffix}'
    f.SOURCE=INPUT; t1.DATA=INPUT; t5.TEST=INPUT; READY=True

def dataset(benchmark,seed,phase):
    assert type(seed) is int and seed >= 0 and benchmark in ('rot5','perm5','hetero10') and phase in ('calibration','evaluation')
    rawx,rawy=f.raw(INPUT,'train',60000); tx,ty=f.raw(INPUT,'t10k',10000)
    perms=np.load(DATA_DIR/'public_pixel_permutations.npy')
    f.ART=RAW/'splits'/benchmark/str(os.getpid()); f.ART.mkdir(parents=True,exist_ok=True)
    if benchmark=='hetero10':
        # Generate a split only when the runtime data directory lacks one.
        # Parallel runs on a fresh seed used to race here: both saw no file, one wrote while the
        # other read a partial zip. An exclusive lock makes check-and-write atomic across processes.
        t5.OUT=RAW/'hetero10'; splitpath=t5.OUT/'splits'/f'seed_{seed}.npz'
        import fcntl; splitpath.parent.mkdir(parents=True,exist_ok=True)
        with open(splitpath.with_suffix('.lock'),'w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            ds,_=t5.split(seed,phase,save=not splitpath.exists())
        tids=np.load(DATA_DIR/'official_test.npz')['original_indices']
        ds['x']=torch.cat([t5.transform(rawx[ids],d,perms) for d,ids in enumerate(ds['parts'])]); ds['y']=torch.cat([torch.from_numpy(rawy[ids]) for ids in ds['parts']])
        ds['test_x']=torch.cat([t5.transform(tx[ids],d,perms) for d,ids in enumerate(tids)]); ds['test_y']=torch.cat([torch.from_numpy(ty[ids]) for ids in tids]); ds['test_ids']=[np.arange(d*1000,(d+1)*1000) for d in range(10)]
    else:
        tids=np.random.default_rng(8675309).permutation(10000).reshape(5,2000)
        transform=lambda images,d: f.rotate_tensor(images,f.ANGLES[d]) if benchmark=='rot5' else f.rotate_tensor(images,0)[:,perms[d]]
        testx=torch.cat([transform(tx[ids],d) for d,ids in enumerate(tids)]); testy=torch.cat([torch.from_numpy(ty[ids]) for ids in tids]); testids=[np.arange(d*2000,(d+1)*2000) for d in range(5)]
        ds=f.datasets(seed,True,rawx,rawy,(testx,testy,testids)); splitpath=f.ART/f'seed_{seed}_splits.npz'
        if benchmark=='perm5':
            parts=np.load(splitpath)['original_partitions']; ds['x']=torch.cat([transform(rawx[ids],d) for d,ids in enumerate(parts)])
    arr=np.load(splitpath); manifest={'split_file':str(splitpath),'split_sha256':sha(splitpath),'arrays':{k:t1.ahash(arr[k]) for k in arr.files},'official_test_indices_sha256':t1.ahash(tids),'input_files':{p.name:sha(p) for p in sorted(INPUT.glob('*.gz'))},'permutations_sha256':sha(DATA_DIR/'public_pixel_permutations.npy'),'official_test_split_file':str(DATA_DIR/'official_test.npz') if benchmark=='hetero10' else 'numpy.default_rng(8675309).permutation(10000).reshape(5,2000)','official_test_split_file_sha256':sha(DATA_DIR/'official_test.npz') if benchmark=='hetero10' else None}
    return ds,manifest

def init(benchmark,seed,phase,ds,checkpoint_path=None):
    path=Path(checkpoint_path) if checkpoint_path else RAW/'checkpoints'/benchmark/phase/f'{seed}.pt'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(f'refusing to reuse or overwrite checkpoint: {path}')
    started=time.time(); cpu=time.process_time(); model=f.make_model(seed); opt=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0005); counts={}; stage={'domain':0,'steps':[]}
    t1.train_domain(model,opt,ds,seed,0,.1,{'counts':[0]*R},counts,stage)
    official=stage['endpoint_accuracies']; val=f.score(model,ds,'calibration',counts) if phase=='calibration' else None
    if val is not None: stage['official_endpoint_accuracies']=official; stage['endpoint_accuracies']=val
    audit=t1.audit_stage(stage,ds,seed,.1,[0]*R)
    ck={'model':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(opt.state_dict()),'counts':counts,'stage':stage,'audit':audit,'wall_seconds':time.time()-started,'cpu_seconds':time.process_time()-cpu}
    torch.save(ck,path); return ck,path,True

def run(cfg):
    seed=cfg['seed']; setup(seed); benchmark=cfg['benchmark']; phase=cfg['phase']; b=cfg['buffer']; arm=cfg['arm']; output=Path(cfg['output'])
    assert output.is_relative_to(RAW) and not output.exists(); assert b in (.02,.1)
    key=(benchmark,seed,phase)
    if key not in DATASETS: DATASETS[key]=dataset(*key)
    ds,inputs=DATASETS[key]; ck,ckpath,created=init(benchmark,seed,phase,ds,cfg.get('checkpoint_path')); model=f.make_model(seed); model.load_state_dict(ck['model']); opt=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0005); opt.load_state_dict(copy.deepcopy(ck['optimizer'])); counts=copy.deepcopy(ck['counts']); stages=[ck['stage']]; audits=[ck['audit']]; schedules=[]
    candidate=None; candidate_sha=None
    if arm=='candidate':
        path=Path(cfg['candidate_path']).resolve(); candidate_sha=sha(path); spec=importlib.util.spec_from_file_location('frozen_candidate',path); candidate=importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
    start=time.time(); cpu=time.process_time(); n=len(ds['tr']); error=None
    try:
        for d in range(1,n):
            stop()
            if arm=='smart':
                stage=t5.domain(model,opt,ds,seed,d,b,'smart',cfg['parameter'],phase,counts); vec=[x['memory_count'] for x in stage['steps']]
                if benchmark!='hetero10': stage['stream_audit']['per_source_note']='T5 source grouping assumes 6000 examples/task; its per_source labels do not apply to this 12000-example benchmark. T1 combined ordered-stream audit below is valid.'
            else:
                if arm=='fixed': vec=t1.allocate([Fraction(str(cfg['parameter']))]*R); meta={}
                elif arm=='ramp': vec=ramp.memory_counts(d,R,B); meta={}
                elif arm=='candidate':
                    answer=candidate.schedule(d,R,B,len(ds['tr'][d]),b); vec=answer['counts']; meta={k:v for k,v in answer.items() if k!='counts'}
                    assert answer['budget']==sum(vec)
                else: raise ValueError(arm)
                assert len(vec)==R and all(isinstance(x,int) and 0<=x<=B for x in vec)
                stage={'domain':d,'steps':[]}; stages.append(stage); t1.train_domain(model,opt,ds,seed,d,b,{'counts':vec},counts,stage)
                if phase=='calibration': stage['official_endpoint_accuracies']=stage['endpoint_accuracies']; stage['endpoint_accuracies']=f.score(model,ds,'calibration',counts)
                stage['schedule_metadata']=meta
            if arm=='smart': stages.append(stage)
            audits.append(t1.audit_stage(stage,ds,seed,b,vec)); schedules.append({'domain':d,'counts_sha256':t1.ahash(vec),'old_total':sum(vec),'new_total':R*B-sum(vec)})
        acc=np.array([s['endpoint_accuracies'] for s in stages]); assert acc.shape==(n,n); assert counts['training_forward_examples']==n*R*B==counts['training_backward_examples']
        physical={k:v-ck['counts'].get(k,0) for k,v in counts.items()}; raw={'status':'PASS','config':cfg,'candidate_sha256':candidate_sha,'wrapper_sha256':sha(__file__),'source_sha256':{str(p):sha(p) for p in (T1/'t1_runner.py',T1/'f4_base.py',T5/'t5_runner.py',CODE.parent/'schedulers/ramp.py')},'inputs':inputs,'checkpoint':str(ckpath),'checkpoint_sha256':sha(ckpath),'checkpoint_created_here':created,'shared_counts':ck['counts'],'logical_counts':counts,'incremental_counts':physical,'physical_checkpoint_counts_if_created_here':ck['counts'] if created else {},'checkpoint_wall_seconds':ck['wall_seconds'],'checkpoint_cpu_seconds':ck['cpu_seconds'],'wall_seconds':time.time()-start,'cpu_seconds':time.process_time()-cpu,'final_average_accuracy':float(acc[-1].mean()),'stage_average_accuracy':float(np.mean([acc[d,:d+1].mean() for d in range(n)])),'newest_accuracy':float(acc[-1,-1]),'old_mean_accuracy':float(acc[-1,:-1].mean()),'forgetting':float(np.mean([acc[d:,d].max()-acc[-1,d] for d in range(n-1)])),'endpoint_accuracies':acc.tolist(),'schedules':schedules,'audits':audits,'stages':stages,'errors':0}
        dump(output,raw); print('PASS',str(output),'accuracy',raw['final_average_accuracy'],flush=True)
    except BaseException:
        dump(output.with_suffix('.partial.json'),{'status':'FAIL','config':cfg,'traceback':traceback.format_exc(),'counts':counts,'stages':stages,'audits':audits,'inputs':inputs}); raise

if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_text())
    if not isinstance(config,dict): raise TypeError('expected one run configuration object')
    run(config)
