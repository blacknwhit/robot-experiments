"""Frozen 50 x 20 allocation, paired receipts, and task-cluster inference."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from . import HERE, SMOKE_STEPS, STEPS, require
from .plan import fingerprint, read

CELLS = {'A':('U','raw'), 'B':('U','long'), 'C':('C','raw'), 'D':('C','long')}
PANEL_ID = '23fd2c036db8333bac16306a517774c934f70a2bfddfc77ea34ace51cea83fc9'
PILOT = dict(case_id='smoke-only', task='CloseBlenderLid', suite='atomic_seen', horizon=900,
             scene_seed=3404816877, policy_noise_start=2110310000, run_order='ABCD')


def panel():
    file = HERE/'panel.csv'
    require(hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==PANEL_ID,'frozen panel changed')
    with file.open(encoding='utf8',newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('horizon','scene_seed','policy_noise_start'):
            r[k] = int(r[k])
        require(0<r['horizon']<=5000 and sorted(r['run_order'])==list(CELLS),'panel row')
    require(len(rows)==len({r['scene_seed']for r in rows})==len({r['case_id']for r in rows})==1000,
            'duplicate panel readout')
    require(PILOT['scene_seed'] not in {r['scene_seed']for r in rows},'pilot overlap')
    tasks=Counter(x['task'] for x in rows)
    require(len(tasks)==50 and set(tasks.values())=={20},'panel coverage')
    return rows


def assign(workers):
    require(1<=workers<=1000,'invalid shard count')
    bins=[[] for _ in range(workers)]
    load=[0]*workers
    for r in sorted(panel(),key=lambda x:-x['horizon']):
        i=min(range(workers),key=load.__getitem__)
        bins[i].append(r)
        load[i]+=r['horizon']
    return bins


def validate(block,case,models=None,smoke=False):
    require(block['case']==case and block['smoke'] is smoke and block['panel']==PANEL_ID,
            'scope mismatch')
    require(block['step']==(SMOKE_STEPS if smoke else STEPS) and block['complete'] is True,
            'step or receipt mismatch')
    if models is not None:
        require(block['models']==models,'model identity')
    require(set(block['models'])=={'U','C'} and len(set(block['models'].values()))==2,'model pair')
    records=block['results']
    require(set(records)==set(CELLS),'incomplete group')
    for key in ('state_hash','raw0_hash'):
        require(len({v[key] for v in records.values()})==1,'mismatched initial '+key)
    first=records[case['run_order'][0]]
    require(first['native_hash']==first['raw0_hash'],'anchor must be a native reset image')
    initial={k:r['first_action'] for k,r in records.items()}
    for k,r in records.items():
        require(r['initial_predictions']==(initial if k in ('A','C') else {}),
                'executed first command differs from matched prediction')
    for v in [*block['models'].values(),block['code_id'],
              *initial.values(),
              *(x[k] for x in records.values() for k in ('state_hash','raw0_hash','native_hash','actions_hash'))]:
        require(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v),'missing SHA256')
    for k,x in records.items():
        require((x['arm'],x['mode'])==CELLS[k] and x['key']==k, 'cell routing')
        require(type(x['success']) is bool and type(x['steps']) is int and type(x['requests']) is int and
                0<x['steps']<=case['horizon'] and x['requests']==(x['steps']+4)//5,'terminal data')
        if smoke:
            require(x['success'] or x['steps']==15,'smoke length')
        else:
            require(x['success'] or x['steps']==case['horizon'],'incomplete rollout')
        require(x['renderer']['backend']=='egl' and x['seed']==case['scene_seed']
                and x['noise']==case['policy_noise_start'],'reset mismatch')
        expected = list(range(min(10,x['requests']))) if k in ('A','C') else []
        require([d['request'] for d in x['shadow']]==expected,'missing matched actions')
        for s in x['shadow']:
            require(all(np.isfinite(s[z]) and 0<=s[z]<=np.sqrt(3)+1e-6 for z in CELLS),'invalid command')
            for arm in ('A','C'):
                require(0<=s[arm+'_cos_n']<=5 and abs(s[arm+'_cos_sum'])<=s[arm+'_cos_n']+1e-7
                        and 0<=s[arm+'_mode_mismatch']<=5,'invalid direction or mode')
    return block


def estimate(rows):
    """Each row contains one task's 20 success vectors in A,B,C,D order."""
    y=np.asarray(rows,dtype=float)
    require(y.shape==(50,20,4) and np.isin(y,[0.,1.]).all(),'need 4,000 outcomes')
    w=np.array([[1,-1,-1,1],[1,0,-1,0],[0,0,-1,1],[-1,1,0,0],[0,-1,0,1]])
    names=['interaction','raw_U_minus_C','gain_C','gain_U','long_C_minus_U']
    values=100*y.mean(1)@w.T
    samples=np.random.default_rng(2026122903).integers(0,50,(20000,50))
    low,high=np.quantile(values[samples].mean(1),[.025,.975],axis=0)
    d=values[:,0]
    return dict(successes=dict(zip(CELLS,y.sum(axis=(0,1)).astype(int).tolist())),
                per_cell=1000,percent=dict(zip(CELLS,(100*y.mean(axis=(0,1))).tolist())),
                estimate_ci95_pp={k:[round(float(v),6)for v in (values[:,i].mean(),low[i],high[i])]
                                  for i,k in enumerate(names)},
                higher_equal_lower=[int((d>1e-7).sum()),int((abs(d)<=1e-7).sum()),int((d<-1e-7).sum())],
                primary='interaction',seed=42)


def summarize(folder):
    groups=defaultdict(list)
    measures=defaultdict(list)
    direction=defaultdict(list)
    models=version=None
    stable=[]
    evidence=[]
    for case in panel():
        f=folder/(case['case_id']+'.json')
        block=validate(read(f),case,models)
        if models is None:
            models,version=block['models'],block['code_id']
        require(version==block['code_id'],'mixed inference code')
        z=block['results']
        y=[int(z[key]['success']) for key in CELLS]
        groups[case['task']].append(y)
        evidence.append(fingerprint(block))
        if len({r['native_hash']for r in z.values()})==1:
            stable.append(y)
        for branch in ('A','C'):
            for lo,hi in [(0,2),(2,5),(5,10)]:
                records=z[branch]['shadow'][lo:hi]
                if records:
                    measures[f'{branch}_{lo*5+1}_{hi*5}'].append(
                        np.mean([[q[k] for k in CELLS]for q in records],axis=0))
                    direction[f'{branch}_{lo*5+1}_{hi*5}'].extend(records)
    out=estimate([groups[k]for k in sorted(groups)])
    shadow={}
    for p,vals in sorted(measures.items()):
        means=np.mean(vals,axis=0)
        shadow[p]=dict(scenes=len(vals),mean_norm=dict(zip(CELLS,means.tolist())),
                       raw_over_long_U=float(means[0]/means[1]) if means[1]>0 else None,
                       raw_over_long_C=float(means[2]/means[3]) if means[3]>0 else None)
        for arm,k in [('U','A'),('C','C')]:
            m=direction[p]
            n=sum(z[k+'_cos_n'] for z in m)
            shadow[p][arm+'_cosine']=sum(z[k+'_cos_sum'] for z in m)/n if n else None
            shadow[p][arm+'_base_disagreement']=sum(z[k+'_mode_mismatch'] for z in m)/(5*len(m))
    out.update(shadow=shadow,models=models,version=version,receipts_sha=fingerprint(evidence),
               natural_equal=dict(n=len(stable),successes=np.sum(stable,axis=0).tolist() if stable else []))
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    print(json.dumps(summarize(ap.parse_args().folder),indent=2,allow_nan=False))
