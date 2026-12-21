"""Post-freeze stress tests. No fitting or selection on evaluation seeds."""
from experiment.v3_audit import Logged,OUT,SCENES,run_jobs
from collections import defaultdict
import hashlib,json
import pandas as pd
from scipy.stats import t,ttest_rel
import numpy as np

DEST=OUT/'trust'
DEST.mkdir(exist_ok=True)
class Delay(Logged):
    def guidance(self):
        for agent,n,obs in self.buffer.pop(self.time,[]):
            self.sign_memory.setdefault(agent,{})[n]=obs
        return super().guidance()

    def move(self,directions):
        if self.lag:
            ready=self.sign_memory
            self.sign_memory={}
        value=super().move(directions)
        if self.lag:
            for a,seen in self.sign_memory.items():
                for n,obs in seen.items():
                    self.buffer[self.time+self.lag].append((a,n,obs))
            self.sign_memory=ready
        return value

def simulate(key):
    seed,model,lag=key
    sim=Delay(model,seed,SCENES['Extreme'],6,5)
    sim.buffer=defaultdict(list)
    sim.lag=lag
    r=sim.execute()
    r['complete']=int(r['incomplete']==0)
    r['below90']=int(r['ecr']<.9)
    return key,r

def report(data,name,base,fields):
    g=data.groupby('arm')
    s=g[fields].agg(['mean','std','min','max'])
    s.to_csv(DEST/f'{name}_summary.csv')
    tests=[]
    for key in fields:
        a=data.pivot(index='seed',columns='arm',values=key)
        assert not a.isna().any().any()
        for m in a:
            if m==base:continue
            x=a[m]-a[base]
            h=t.ppf(.975,len(x)-1)*x.sem()
            p=ttest_rel(a[m],a[base]).pvalue if x.std() else float(x.mean()==0)
            tests.append([key,m,base,len(x),x.mean(),x.mean()-h,x.mean()+h,p])
    z=pd.DataFrame(tests,columns='metric arm base n delta lower upper p'.split()).sort_values('p')
    z['holm']=(z.p*np.arange(len(z),0,-1)).cummax().clip(upper=1)
    z.to_csv(DEST/f'{name}_paired.csv',index=False)
    print(g[fields].mean().round(5).to_string(),flush=True)

if __name__=='__main__':
    lock=json.loads((OUT/'freeze.json').read_text())
    for path,digest in lock['hashes'].items():
        assert hashlib.sha256((OUT.parents[2]/path).read_bytes()).hexdigest()==digest
    assert SCENES['Extreme']==lock['scenes']['Extreme']
    jobs=[(i,m,d) for i in range(172001,172101) for m,d in [('D',0),('D',3),('D',10),('D',30),('M3C',0)]]
    path=DEST/'extreme.jsonl'
    run_jobs(jobs,path,simulate)
    data=pd.DataFrame([dict(r,seed=i,arm=m+str(d)) for (i,m,d),r in map(json.loads,path.open())])
    assert len(data)==500
    report(data,'extreme','D0','ecr complete below90 pet hazard_exposure missing avoidable'.split())
