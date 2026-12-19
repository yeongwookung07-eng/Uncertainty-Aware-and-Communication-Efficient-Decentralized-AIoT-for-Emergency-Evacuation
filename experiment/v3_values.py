from experiment.v3 import OUT, WEIGHTS, load
from experiment.protocol import models
from experiment.paired_messages import intervention,FIELDS
from experiment import critical
from copy import copy
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib

POLICIES = dict(Completion=[.6,.2,.1,.1],Safety=[.3,.5,.1,.1],
                Balanced=[.4,.3,.2,.1],Exposure=[.2,.6,.1,.1])

def components(base,signs):
    sim = copy(base)
    for key in ['people','transit','heat','smoke','usage']:
        setattr(sim,key,getattr(base,key).copy())
    count = len(sim.people)
    visited = {i:{n} for i,n in sim.people.items()}
    loops = wait = 0
    for _ in range(18):
        wait += len(sim.people)
        arrivals = [(i,n) for i,(t,n) in sim.transit.items() if t<=sim.time and n not in sim.closed]
        sim.move(signs.copy())
        for i,n in arrivals:
            loops += n in visited[i]
            visited[i].add(n)
        sim.time += 1
        sim.fire()
    return np.array([len(sim.people),(sim.exposure-base.exposure)/18,wait/18,loops/18])/count

def train(prefix,x,y):
    np.savez_compressed(OUT/f'{prefix}_components.npz',x=x,y=y)
    extra = {}
    for name,w in POLICIES.items():
        gain = np.maximum(y@w,0)
        gain /= np.maximum(gain.sum(1,keepdims=True),1e-12)
        model = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,random_state=21,
                             early_stopping=False).fit(x,gain.ravel())
        joblib.dump(model,WEIGHTS/f'{prefix}{name}.joblib')
        extra[name] = model
    return extra

if __name__=='__main__':
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    net = models()
    x,y = [],[]
    for seed in range(20000,21000):
        rows = list(intervention(seed,net.tab,load('model/risk.joblib'),net.risk,evaluate=components))
        x.extend(r[3:3+len(FIELDS)] for r in rows)
        y.append([r[-1] for r in rows])
    train('',np.asarray(x),np.asarray(y))
    print('Map A trained',flush=True)
    extra = train('E13',*critical.train_data(90001,1800,components=True))
    artifacts = joblib.load(critical.OUT/'critical.joblib')
    rows = [row for seed in range(104001,104101) for row in critical.evaluate(seed,300,artifacts,extra)]
    df = pd.DataFrame(rows,columns='seed people loss budget delay policy ecr pet het detour sent'.split())
    df['bytes_payload'] = df.sent*32
    df.to_csv(OUT/'E21_E13.csv.gz',index=False)
