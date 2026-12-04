#!/usr/bin/env python3
"""One sequential, post hoc response-curve unit using unchanged R3 functions."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
import argparse, datetime, hashlib, importlib.util, json, math, signal, sys, time, traceback
from fractions import Fraction as F
from pathlib import Path
ROOT = Path('<research-repo>')
OUT = ROOT/'research/response_curve'
CONFIG = json.loads((OUT/'CONFIG.json').read_text())
SEEDS = CONFIG['seeds']
spec = importlib.util.spec_from_file_location('existing_hillclimb_caller', ROOT/'research/hillclimb/frozen/evaluate_v2.py')
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
t1, f, np, torch = h.t1, h.f, h.np, h.torch
from scipy.stats import t as student_t
R, B = 1200, 200
CACHE = {}

class CapStop(Exception): pass

def dump(path, obj):
    t1.dump(path, obj)

def state():
    path=OUT/'STATE.json'
    return json.loads(path.read_text()) if path.exists() else {'status':'ready','faults':[],'completed':0}

def log(kind, item):
    p=OUT/'raw'/f'{kind}.jsonl'; p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as stream: stream.write(json.dumps(item,allow_nan=False)+'\n')

def clock_before_launch(kind, **fields):
    now=time.time(); remaining=CONFIG['training_deadline_epoch']-now
    record={'kind':kind,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'epoch':now,'remaining_training_seconds':remaining,**fields}
    log('launches',record)
    if remaining<20: raise CapStop('Training cutoff leaves two minutes for final analysis')

def setup():
    h.RAW=OUT/'raw'; h.DEADLINE=CONFIG['training_deadline_epoch']
    h.ALLOWED=set(SEEDS); h.SEEDS['seeds']['climb']=SEEDS
    h.setup()
    t1.OUT=OUT/'raw/runner'; t1.STOP=OUT/'raw/STOP'
    def deadline(signum,frame):
        t1.STOP.touch()
        raise t1.StopTraining('Response-curve training cutoff')
    signal.signal(signal.SIGALRM,deadline)

def definitions():
    out={}
    for baseline in (.1,.3,.5):
        base=F(str(baseline)); entries={'reference':[base]*R,'matched':[base+F(1,40)]*R}
        for window in range(1,13):
            entries[f'window_{window:02d}']=[min(F(1),base+(F(3,10) if (window-1)*100<=r<window*100 else 0)) for r in range(R)]
        if baseline==.3:
            entries['double_02_11']=[base+(F(3,10) if 100<=r<200 or 1000<=r<1100 else 0) for r in range(R)]
        for arm,ratios in entries.items():
            counts=t1.allocate(ratios); label=f'b{baseline:.1f}_{arm}'
            extra=12000 if arm.startswith('double') else 0 if arm=='reference' else 6000
            assert len(counts)==R and min(counts)>=0 and max(counts)<=B
            assert sum(counts)==int(base*R*B)+extra
            out[label]={'baseline':baseline,'arm':arm,'E':float(sum(ratios)/R),
                        'counts':counts,'counts_sha256':t1.ahash(counts),
                        'old_total':sum(counts),'new_total':R*B-sum(counts),'extra_per_task':extra}
    return out

def rows():
    p=OUT/'raw/index.jsonl'
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

def obtain(seed):
    if seed not in CACHE:
        ds,inputs=h.dataset('rot5',seed,'evaluation')
        path=h.RAW/'checkpoints/rot5/evaluation'/f'{seed}.pt'
        if not path.exists(): clock_before_launch('shared_task1',seed=seed)
        ck,path,created=h.init('rot5',seed,'evaluation',ds)
        assert ck['counts']['training_forward_examples']==R*B
        dump(OUT/'raw'/f'inputs_{seed}.json',inputs)
        if created:
            log('initializations',{'seed':seed,'path':str(path),'sha256':t1.sha(path),
                                  'counts':ck['counts'],'seconds':ck['wall_seconds']})
        CACHE[seed]=(ds,ck,path)
    return CACHE[seed]

def run_arm(seed,buffer,label,profile):
    clock_before_launch('arm_preparation',seed=seed,buffer=buffer,profile=label)
    ds,ck,ckpath=obtain(seed)
    f.ART=OUT/'raw/results'/f's{seed}'; f.ART.mkdir(parents=True,exist_ok=True)
    clock_before_launch('arm_training',seed=seed,buffer=buffer,profile=label)
    item=t1.run_one(seed,ds,buffer,label,profile,ck,ckpath)
    raw=json.loads(Path(item['file']).read_text()); a=np.asarray(raw['endpoint_accuracies'],float)
    assert a.shape==(5,5) and np.isfinite(a).all() and ((0<=a)&(a<=100)).all()
    assert abs(a[-1].mean()-raw['final_average_accuracy'])<1e-9
    assert raw['compute_counts']['training_forward_examples']==1200000
    assert raw['compute_counts']['training_backward_examples']==1200000
    assert raw['compute_counts']['evaluation_evaluation_forward_examples']==50000
    audit=json.loads(Path(item['stream_audit_file']).read_text())['stages']
    assert all(x['all_batch_hashes_reconstructed'] for x in audit)
    assert all(x['old_total']==profile['old_total'] for x in audit[1:])
    for source,digest in CONFIG['sources_before'].items(): assert t1.sha(ROOT/source)==digest
    # Equal-exposure bump and matched arms must consume the same ordered streams.
    for prior in rows():
        if prior['seed']==seed and prior['buffer']==buffer and prior['budget_per_task']==profile['old_total']:
            assert prior['ordered_streams']==[{k:v for k,v in x.items() if k in ('domain','old_total','new_total','old_stream_sha256','new_stream_sha256')} for x in audit]
    result={'seed':seed,'buffer':buffer,'baseline':profile['baseline'],'arm':profile['arm'],
            'label':label,'average':float(a[-1].mean()),'old':float(a[-1,:4].mean()),
            'newest':float(a[-1,4]),'forgetting':raw['forgetting'],'file':item['file'],
            'sha256':t1.sha(item['file']),'budget_per_task':profile['old_total'],
            'extra_replay_sequence':4*profile['extra_per_task'],'counts_sha256':profile['counts_sha256'],
            'ordered_streams':[{k:v for k,v in x.items() if k in ('domain','old_total','new_total','old_stream_sha256','new_stream_sha256')} for x in audit],
            'physical_counts':{k:v-ck['counts'].get(k,0) for k,v in raw['compute_counts'].items()},
            'wall_seconds':raw['physical_runtime_seconds_excludes_shared_domain0'],'acceptance':'PASS'}
    log('index',result)
    st=state(); st.update(completed=len(rows()),last_completed={'seed':seed,'buffer':buffer,'label':label},status='running')
    dump(OUT/'STATE.json',st)
    return result

def plan():
    tasks=[]
    for baseline,buffer in CONFIG['cell_order']:
        arms=['reference','matched']+[f'window_{w:02d}' for w in CONFIG['window_order']]
        if baseline==.3 and buffer==.02: arms.insert(4,'double_02_11')
        for arm in arms:
            for seed in SEEDS: tasks.append((seed,buffer,f'b{baseline:.1f}_{arm}'))
    assert len(tasks)==425
    return tasks

def execute(smoke=False):
    st=state()
    if len(st['faults'])>=3: return
    if not smoke: assert (OUT/'SMOKE.json').exists() and json.loads((OUT/'SMOKE.json').read_text())['passed']
    setup(); profiles=definitions()
    done={(x['seed'],x['buffer'],x['label']) for x in rows()}
    tasks=[(SEEDS[0],.02,'b0.3_reference')] if smoke else plan()[:CONFIG.get('run_limit',425)]
    if smoke: assert tasks[0] not in done, 'Smoke must not silently rerun a completed arm'
    for seed,buffer,label in tasks:
        if (seed,buffer,label) in done: continue
        if len(state()['faults'])>=3: break
        try:
            result=run_arm(seed,buffer,label,profiles[label])
            if smoke:
                dump(OUT/'SMOKE.json',{'passed':True,'result_file':result['file'],'result_sha256':result['sha256'],
                    'checks':['complete five-task result','5x5 finite endpoint matrix','training/evaluation counts',
                              'original per-batch stream audit','source hashes unchanged'],
                    'seed':seed,'wall_seconds_suffix':result['wall_seconds']})
                print('SMOKE_PASS',json.dumps(result),flush=True)
        except (CapStop,t1.StopTraining,TimeoutError) as error:
            st=state();st.update(status='time cap',stop_reason=str(error));dump(OUT/'STATE.json',st);break
        except Exception as error:
            st=state();st['faults'].append({'seed':seed,'buffer':buffer,'label':label,'error':repr(error),'traceback':traceback.format_exc()})
            st['status']='fault cap' if len(st['faults'])>=3 else 'run fault';dump(OUT/'STATE.json',st)
            print('FAULT',len(st['faults']),repr(error),flush=True)
            if smoke: break
    signal.setitimer(signal.ITIMER_REAL,0)
    st=state()
    if len(rows())==425:st['status']='complete'
    elif smoke and (OUT/'SMOKE.json').exists():st['status']='smoke passed'
    elif len(rows())>=CONFIG.get('run_limit',425):st['status']='partial: time-limited to complete cells'
    st['finished_epoch']=time.time();dump(OUT/'STATE.json',st)

def interval(values):
    a=np.asarray(values,float); n=len(a)
    mean=float(a.mean()); radius=float(student_t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n)) if n>1 else None
    return {'n':n,'mean':mean,'low':None if radius is None else mean-radius,'high':None if radius is None else mean+radius,'values':a.tolist()}

def ci_text(x):
    if x is None:return 'NOT RUN'
    if x['n']!=5:return f"incomplete n={x['n']}"
    return f"{x['mean']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"

def derive(cell,reference):
    by={x['arm']:x for x in cell['arms']}
    if not all(f'window_{w:02d}' in by and by[f'window_{w:02d}']['effects']['average']['n']==5 for w in range(1,13)):return None
    gains=[by[f'window_{w:02d}']['effects']['average']['mean'] for w in range(1,13)]
    baseline=cell['baseline']; slopes=np.asarray(gains)/.3
    def pred(vec):return float(np.dot(slopes,np.asarray(vec).reshape(12,100).mean(axis=1)/B-baseline))
    def optimum(q):
        remaining=q; allocation=[0]*12
        levels=sorted(set(round(x,10) for x in gains),reverse=True)
        for value in levels:
            group=[i for i,x in enumerate(gains) if round(x,10)==value]
            amount=min(remaining,len(group)*100*B);each,extra=divmod(amount,len(group))
            for k,i in enumerate(group):allocation[i]=each+(k<extra)
            remaining-=amount
        assert remaining==0
        vec=t1.allocate([F(qw,100*B) for qw in allocation for _ in range(100)])
        assert sum(vec)==q and min(vec)>=0 and max(vec)<=B
        return vec,allocation
    spec=importlib.util.spec_from_file_location('actual_h04',ROOT/'research/hillclimb/attempts/H04/candidate.py')
    hm=importlib.util.module_from_spec(spec);spec.loader.exec_module(hm)
    hv=hm.schedule(4,R,B,11488,cell['buffer'])['counts']; hq=sum(hv)
    queries=[('baseline',round(baseline*R*B)),('one_bump_budget',round((baseline+.025)*R*B)),('H04_actual_budget',hq)]
    comparisons=[]
    for label,q in queries:
        E=F(q,R*B);opt,windowq=optimum(q)
        constant=h.ramp.constant_counts(4,R,B,exposure=E);ramp=h.ramp.memory_counts(4,R,B,exposure=E)
        row={'budget_label':label,'budget_per_task':q,'mean':float(E),'window_ratios':[x/(100*B) for x in windowq],
             'counts':opt,'predicted_delta_reference':pred(opt),'predicted_delta_constant':pred(opt)-pred(constant),
             'predicted_delta_ramp':pred(opt)-pred(ramp),'mean_absolute_ratio_difference_constant':float(np.abs(np.array(opt)-constant).mean()/B),
             'mean_absolute_ratio_difference_ramp':float(np.abs(np.array(opt)-ramp).mean()/B),
             'fraction_replay_in_first_half':sum(opt[:600])/q if q else 0}
        if q==hq: row.update(predicted_delta_H04=pred(opt)-pred(hv),mean_absolute_ratio_difference_H04=float(np.abs(np.array(opt)-hv).mean()/B))
        comparisons.append(row)
    frontier=[]
    for k in range(13):
        vec,_=optimum(k*100*B);frontier.append({'mean':k/12,'predicted_delta_reference':pred(vec)})
    best=max(range(12),key=lambda i:gains[i])
    return {'baseline':baseline,'buffer':cell['buffer'],'coefficient_per_ratio':slopes.tolist(),'window_order_best_first':[i+1 for i in sorted(range(12),key=lambda i:(-round(gains[i],10),i))],
            'frontier_breakpoints':frontier,'queries':comparisons,'H04_actual_mean':hq/(R*B),
            'local_one_bump_optimum':{'window':best+1,'gain':gains[best],'scope':'lambda in [b,b+.3], mean b+.025; this is selection on discovery results, not validation'},
            'extrapolation_warning':'Unrestricted optimum permits removals below b and increases above b+.3, neither measured by these one-sided finite bumps. No derived schedule is trained.'}

def summarize():
    data=rows();lookup={(x['baseline'],x['buffer'],x['arm'],x['seed']):x for x in data}
    cells=[];metrics=['average','old','newest'];derived=[]
    for baseline,buffer in CONFIG['cell_order']:
        refs={s:lookup[(baseline,buffer,'reference',s)] for s in SEEDS if (baseline,buffer,'reference',s) in lookup}
        cell={'baseline':baseline,'buffer':buffer,'reference':{m:interval([x[m] for x in refs.values()]) for m in metrics} if refs else {},'arms':[]}
        arms=[f'window_{w:02d}' for w in range(1,13)]+['matched']+(['double_02_11'] if baseline==.3 and buffer==.02 else [])
        for arm in arms:
            ss=[s for s in SEEDS if s in refs and (baseline,buffer,arm,s) in lookup]
            if ss:
                cell['arms'].append({'arm':arm,'seeds':ss,'effects':{m:interval([lookup[(baseline,buffer,arm,s)][m]-refs[s][m] for s in ss]) for m in metrics},
                                    'files':[lookup[(baseline,buffer,arm,s)]['file'] for s in ss]})
        if len(refs)==5:
            dr=derive(cell,refs)
            if dr:derived.append(dr)
        cells.append(cell)
    add={}
    keys=['reference','window_02','window_11','double_02_11']
    ss=[s for s in SEEDS if all((.3,.02,a,s) in lookup for a in keys)]
    if ss:
        for m in metrics:
            result=interval([lookup[(.3,.02,'double_02_11',s)][m]-lookup[(.3,.02,'window_02',s)][m]-lookup[(.3,.02,'window_11',s)][m]+lookup[(.3,.02,'reference',s)][m] for s in ss])
            result['verdict']='incomplete' if len(ss)<5 else 'nonadditivity detected' if result['low']>0 or result['high']<0 else 'no detected interaction; not proof of additivity'
            result['within_practical_0_3_band']=len(ss)==5 and result['low']>-.3 and result['high']<.3
            add[m]=result
    spread=[]
    for cell in cells:
        b,bf=cell['baseline'],cell['buffer']; needed=['reference','matched']+[f'window_{w:02d}' for w in range(1,13)]
        ss=[s for s in SEEDS if all((b,bf,a,s) in lookup for a in needed)]
        if len(ss)==5:
            spread.append({'baseline':b,'buffer':bf,'residuals':{m:interval([lookup[(b,bf,'matched',s)][m]-sum(lookup[(b,bf,f'window_{w:02d}',s)][m] for w in range(1,13))/12 for s in ss]) for m in metrics}})
    inits=[json.loads(x) for x in (OUT/'raw/initializations.jsonl').read_text().splitlines()] if (OUT/'raw/initializations.jsonl').exists() else []
    costs=t1.total([x['physical_counts'] for x in data]+[x['counts'] for x in inits])
    result={'status':state(),'post_hoc_discovery':True,'seeds':SEEDS,'complete_arms':len(data),'planned_arms':425,
            'cells':cells,'additivity':add,'uniform_spread_residual':spread,'derived':derived,'physical_compute_completed':costs,
            'physical_runtime_seconds':sum(x['wall_seconds'] for x in data)+sum(x['seconds'] for x in inits),
            'sources_after':{p:t1.sha(ROOT/p) for p in CONFIG['sources_before']},'input_index':'raw/index.jsonl'}
    dump(OUT/'results.json',result)
    lines=['# Replay response curves — post hoc discovery','',f"Status: {state()['status']}. Completed {len(data)}/425 arms. Training/scoring faults: {len(state()['faults'])}.",'',
           'load check unavailable. All arms ran sequentially on one CPU thread; no subagents or concurrent experiment were launched.',
           'Five newly reserved discovery seeds: '+', '.join(map(str,SEEDS))+'. All outcomes and schedule selection here are post hoc discovery, not confirmation.',
           'Each window bump replaces 6,000 new examples with replay per task, repeated in tasks 2–5: 24,000 extra replay examples per sequence. Divide the displayed pp effects and interval bounds by 24 for pp per 1,000 added replay examples. These are finite responses to +0.3, not infinitesimal derivatives.',
           'Final old accuracy averages tasks 1–4; newest accuracy is task 5. All tasks are evaluated at each endpoint. The same static profile in each task changes intervening states, so this is not a task-5-only causal response curve.',
           'Intervals are nominal paired Student-t 95% (five seeds, df=4), without multiplicity correction. Samples within equal-exposure arms have matching ordered streams; mixed-batch placement hashes differ as intended. First-task checkpoints are shared and charged once.', '']
    for cell in cells:
        lines += [f"## Baseline {cell['baseline']:.1f}, buffer {100*cell['buffer']:.0f}%",'', '| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |','|---|---:|---:|---:|']
        by={x['arm']:x for x in cell['arms']}
        for arm in [f'window_{w:02d}' for w in range(1,13)]+['matched']+(['double_02_11'] if cell['baseline']==.3 and cell['buffer']==.02 else []):
            label=arm
            if arm.startswith('window'):w=int(arm[-2:]);label=f'{w}: updates {(w-1)*100+1}–{w*100}'
            if arm=='matched':label='Spread evenly (+0.025)'
            x=by.get(arm)
            lines.append('| '+label+' | '+' | '.join(ci_text(x['effects'][m]) if x else 'NOT RUN' for m in metrics)+' |')
        if cell['reference']:lines += ['', 'Reference accuracy means: '+', '.join(f"{m} {cell['reference'][m]['mean']:.3f}% (n={cell['reference'][m]['n']})" for m in metrics)+'.','']
    lines += ['## Additivity — windows 2 and 11, baseline 0.3, buffer 2%','',
              'Interaction = double − window 2 − window 11 + reference, paired within seed. Zero is the additive prediction. A CI covering zero alone does not establish additivity. The separately declared practical tolerance is ±0.3 pp; a CI entirely inside it is reported as practical equivalence for this pair only.','']
    for m in metrics:
        x=add.get(m);lines.append(f"- {m}: {ci_text(x)}; "+(f"{x['verdict']}; within ±0.3 band: {x['within_practical_0_3_band']}." if x else 'NOT RUN.'))
    lines += ['','## Distributed extra replay — linearity check','',
              'The additive approximation predicts the evenly spread extra-replay effect as the mean of the 12 bump effects. Residual below is measured spread effect minus that prediction. This jointly checks amplitude linearity and aggregation, not only two-window interaction.','',
              '| b | Buffer | Average residual pp [95%] | Old residual | Newest residual |','|---:|---:|---:|---:|---:|']
    for x in spread:lines.append(f"| {x['baseline']} | {100*x['buffer']:.0f}% | "+' | '.join(ci_text(x['residuals'][m]) for m in metrics)+' |')
    lines += ['','## Additive schedule analysis — no derived schedule trained','',
              'For each baseline fit, slope k[w] = mean bump effect[w]/0.3. Predicted change = sum k[w]*(window_mean[w]−b). At any fixed budget, put replay in descending slope order, with at most one fractional boundary window (split exact ties evenly). This is the exact optimizer of that linear approximation over [0,1]. The stored 13 breakpoints describe the full piecewise-linear budget frontier.',
              'This extrapolates below b and above b+0.3 and assumes interactions vanish. It is an optimistic in-sample calculation, not a validated scheduler. A restricted alternative at mean b+0.025 and ratios in [b,b+0.3] is simply the best measured bump, also selected on these discovery seeds.',
              'Constant and span-0.6 mean-preserving linear ramp comparisons use the same integer replay budget. Original deployed H04 is compared only at its own ordinary integer budget; its influence constraint is not confused with exposure.', '',
              '| Curve fit b | Buffer | Window order (best first) | Predicted gain vs constant at mean b | vs ramp at mean b | Mean absolute ratio distance from ramp |','|---:|---:|---|---:|---:|---:|']
    for x in derived:
        q=x['queries'][0]; lines.append(f"| {x['baseline']} | {100*x['buffer']:.0f}% | {', '.join(map(str,x['window_order_best_first']))} | {q['predicted_delta_constant']:+.3f} | {q['predicted_delta_ramp']:+.3f} | {q['mean_absolute_ratio_difference_ramp']:.3f} |")
    lines += ['','| Curve fit b | Buffer | Original H04 mean | Predicted optimum gain over H04 at that budget | Mean absolute ratio difference |','|---:|---:|---:|---:|---:|']
    for x in derived:
        q=x['queries'][2];lines.append(f"| {x['baseline']} | {100*x['buffer']:.0f}% | {x['H04_actual_mean']:.6f} | {q['predicted_delta_H04']:+.3f} | {q['mean_absolute_ratio_difference_H04']:.3f} |")
    lines += ['','Exact derived count vectors, budget frontiers, per-seed differences, source hashes and completed-work compute counts are in [results.json](results.json). Source outcomes and ordered sample-stream hashes are indexed by raw/index.jsonl. [Seed reservations](SEEDS.json), [protocol/config](CONFIG.json), [smoke](SMOKE.json), and [launch clocks](raw/launches.jsonl).',
              'Setup corrections: the void previous start queried a nonexistent Round 4 protocol path; the restart uses existing public seed metadata. Denied environment probes and corrected pre-training paths are not counted as faults.',
              'No training or metric implementation was changed. No per-task sentinel observations or model fitting were added. Counts include actual training and endpoint evaluation calls/examples. An interrupted partial, if any, remains under raw/ and is excluded from completed-arm totals.', '',
              'Principles: Prove It Works required a completed smoke result and existing batch audits. Sequence Work into Verifiable Units kept the full launch behind the smoke acceptance check. No subagent review was used, as instructed.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result

def plot(result):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,12),sharex=True)
    colors={'average':'#2457A6','old':'#D87917','newest':'#17805D'}
    for cell in result['cells']:
        ax=axes[[.1,.3,.5].index(cell['baseline']),[.02,.1].index(cell['buffer'])]
        by={x['arm']:x for x in cell['arms']}
        for m in colors:
            vals=[by.get(f'window_{w:02d}',{}).get('effects',{}).get(m) for w in range(1,13)]
            y=[x['mean'] if x and x['n']==5 else np.nan for x in vals]
            lo=[x['low'] if x and x['n']==5 else np.nan for x in vals];hi=[x['high'] if x and x['n']==5 else np.nan for x in vals]
            ax.plot(range(1,13),y,'o-',color=colors[m],label=m);ax.fill_between(range(1,13),lo,hi,color=colors[m],alpha=.12)
        ax.axhline(0,color='gray',lw=.7);ax.set_title(f"Baseline {cell['baseline']:.1f}, buffer {100*cell['buffer']:.0f}%")
        ax.set_xticks(range(1,13));ax.set_ylabel('Paired accuracy change (pp)');ax.grid(alpha=.15)
    axes[0,0].legend();axes[2,0].set_xlabel('100-update window (1-based)');axes[2,1].set_xlabel('100-update window (1-based)')
    fig.suptitle('Post hoc discovery: +0.3 replay in one window\nFive paired seeds; nominal 95% intervals; same profile in tasks 2–5',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'curves.png',dpi=170);fig.savefig(OUT/'curves.pdf');plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','smoke','run','summary']);args=parser.parse_args()
    if args.mode=='prepare':
        dump(OUT/'PROFILES.json',definitions());dump(OUT/'STATE.json',{'status':'prepared','faults':[],'completed':0,'script_sha256':t1.sha(__file__)})
        print('PREPARED',len(plan()),'arms',flush=True)
    elif args.mode in ('smoke','run'):execute(args.mode=='smoke')
    else:
        try: result=summarize();plot(result);print('SUMMARY',len(rows()),flush=True)
        except Exception as error:
            st=state();st['faults'].append({'kind':'scoring','error':repr(error),'traceback':traceback.format_exc()});dump(OUT/'STATE.json',st);raise

if __name__=='__main__':main()
