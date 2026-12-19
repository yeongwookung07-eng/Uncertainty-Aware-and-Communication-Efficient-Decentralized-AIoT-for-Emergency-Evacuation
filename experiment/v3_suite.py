from experiment.v3 import OUT,SCENES,V3,run_jobs,trial
from experiment.v3_values import POLICIES
import pandas as pd
import json,hashlib

ENVS = ['Severe','Extreme','Long']
BASE = ['B0','B2','B3','B5','M1','M3C','Fusion']
def frame(name):
    with (OUT/f'{name}.jsonl').open() as f:
        return pd.DataFrame([dict(r,env=k[0],seed=k[1],model=k[2],ep=k[3],rule=k[4],
                       u=k[5],weight=k[6],policy=k[7]) for k,r in map(json.loads,f)])

def batch(name,configs,envs=ENVS):
    jobs = [(env,seed,*cfg) for env in envs for seed in range(103001,103011) for cfg in configs]
    run_jobs(jobs,OUT/f'{name}.jsonl',trial)
    assert len(frame(name))==len(jobs)

def choose(data,by):
    scores = data.groupby(by).mean(numeric_only=True)
    score = scores.ecr-scores.hazard_exposure/300-scores.avoidable*.1-scores.pet/3000
    return score.idxmax()

def screen():
    batch('E17_restore',[('Fusion',e,0,None,.25,None) for e in (5,6)],['Recovery'])
    ep = int(frame('E17_test').groupby('ep').cdr.mean().idxmax())
    if frame('E17_restore').groupby('ep').cdr.mean().diff().iloc[-1]>0 and ep==5:
        ep=6
    batch('E17_sweep',[('Fusion',e,0,None,.25,None) for e in (0,ep)],
          [s for s in SCENES if '_' in s])
    batch('E18_raw',[(m,0,0,None,.25,None) for m in ['B3','M1','M3','M3C','Fusion',*V3]])
    batch('E18',[(m,ep,0,None,.25,None) for m in ['M3C','Fusion',*V3]])
    batch('E19',[('B',ep,0,u,w,None) for u in range(1,6) for w in [.1,.25,.5,1]]+
          [('B',ep,0,0,0,None),('B',ep,0,0,0,'refresh')])
    batch('E21',[('B',ep,0,3,.25,p) for p in POLICIES],['Extreme','Long'])
    d = pd.concat([frame(n) for n in ['E18','E19','E21']])
    d = d[d.model.isin(V3)&d.env.isin(['Extreme','Long'])].copy()
    d['spec'] = d.apply(lambda r: json.dumps([r.model,ep,0,None if pd.isna(r.u) else int(r.u),r.weight,r.policy]),axis=1)
    cfg = json.loads(choose(d,'spec'))
    batch('E20',[(cfg[0],ep,r,*cfg[3:]) for r in range(6)])
    cfg[2] = int(choose(frame('E20'),'rule'))
    return cfg

def final(cfg):
    lock = OUT/'freeze.json'
    paths = list((OUT.parents[2]/'model').rglob('*.joblib'))+list((OUT.parents[2]/'model').rglob('*.pt'))
    paths.append(OUT.parent/'additional/two_stage.joblib')
    paths.extend(OUT.parents[1]/f for f in ['v3.py','v3_suite.py','protocol.py','paired_messages.py'])
    meta = dict(config=cfg,seeds=[150001,150100],scenes=SCENES,
        hashes={str(p.relative_to(OUT.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    if lock.exists():
        assert json.loads(lock.read_text())==meta
    else:
        assert not (OUT/'E23.jsonl').exists()
        lock.write_text(json.dumps(meta,indent=2))
    jobs = [(env,seed,*c) for env in ['Normal','Moderate',*ENVS] for seed in range(150001,150101)
            for c in [(m,0,0,None,.25,None) for m in BASE]+[tuple(cfg)]]
    assert len(set(jobs))==4000
    run_jobs(jobs,OUT/'E23.jsonl',trial)
    assert len(frame('E23'))==4000

if __name__=='__main__':
    assert len(frame('E17_test'))==2100
    final(screen())
