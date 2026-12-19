from experiment.v3_audit import *
from collections import Counter
from experiment.v3_suite import frame
from pathlib import Path
import random
D=OUT/'release'
D.mkdir(exist_ok=True)

class Inspect(Logged):
    def deliver(self,packets):
        before=self.sent
        super().deliver(packets)
        assert self.sent-before<=int(len(packets)*self.budget)
    def move(self,directions):
        out=super().move(directions)
        if self.capture:
            self.log.append(dict(t=self.time,n=dict(Counter(self.people.values())),routes=directions.copy(),
              heat={n:round((self.heat[n]+self.smoke[n])/2,3) for n in self.nodes},
              sent=self.sent,rx=self.received,exposure=self.exposure/self.total,left=len(self.people),
              links=[(d,n) for (d,n),t in self.last_sent.items() if t==self.time and isinstance(d,str)]))
        return out

def check(k):
    env,seed,m,e,r,u,w,p=k
    s=Inspect(m,seed,SCENES[env],e,r,u,w,p)
    s.capture=env=='Extreme' and m in ['B3','D']
    s.log=[]
    init=[s.sources,sorted(s.closed),sorted(s.failed),s.people.copy(),s.pace,s.cfg,s.heat.copy()]
    s.history={i:[n] for i,n in s.people.items()}
    row=s.execute()
    if s.capture:
        data=dict(init=init,log=s.log,owners=s.owner,graph=s.graph,stuck={i:s.history[i] for i in s.people},
                  transit=s.transit,danger=s.endangers)
        (D/f'{seed}_{m}.json').write_text(json.dumps(data))
    row['fingerprint']=hashlib.sha256(json.dumps(init,sort_keys=True).encode()).hexdigest()
    return k,row

if __name__=='__main__':
    lock=json.loads((OUT/'freeze.json').read_text())
    for path,digest in lock['hashes'].items():
        assert hashlib.sha256((OUT.parents[2]/path).read_bytes()).hexdigest()==digest,path
    for env in ['Normal','Moderate','Severe','Extreme','Long']:
        assert SCENES[env]==lock['scenes'][env]
    a=frame('E23').query("env=='Extreme'").pivot(index='seed',columns='model',values='ecr')
    diff=a.D-a.B3
    median=int((diff-diff.median()).abs().idxmin())
    seeds=sorted(set([median,150037,150057,150050,*range(150001,150008)]))
    seeds=[median,150037,150057,150050]+[x for x in seeds if x not in [median,150037,150057,150050]][:6]
    print(seeds,flush=True)
    ref={tuple(k):r for k,r in map(json.loads,open(OUT/'E23.jsonl')) if k[1] in seeds and k[2] in ['B3','M3C','Fusion','D']}
    assert len(ref)==200
    import tempfile
    dest=Path(tempfile.mkdtemp(prefix='recheck-',dir=D))
    run_jobs(list(ref),dest/'checks.jsonl',check)
    records=[]
    for k,r in map(json.loads,open(dest/'checks.jsonl')):
        old=ref[tuple(k)]
        delta=[n for n in old if not n.endswith('_ms') and n not in ['runtime','memory_mb','deadline_miss_rate'] and old[n]!=r[n]]
        records.append([*k[:3],r['fingerprint'],','.join(delta),old['runtime'],r['runtime']])
    f=pd.DataFrame(records,columns='env seed model fingerprint differences original_s replay_s'.split())
    f.to_csv(dest/'verification.csv',index=False)
    assert len(f)==200 and f.differences.eq('').all()
    assert f.groupby(['env','seed']).fingerprint.nunique().eq(1).all()
    print(dest)
    print(f.differences.value_counts(),f.groupby(['env','seed']).fingerprint.nunique().max())
