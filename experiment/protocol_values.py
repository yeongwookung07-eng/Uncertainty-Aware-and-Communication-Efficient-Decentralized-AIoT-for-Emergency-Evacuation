from copy import copy
from experiment.protocol import DEST, models
import numpy as np
import pandas as pd
import joblib
from experiment.distributed_data import ROOT
from experiment.paired_messages import intervention, FIELDS, COLUMNS
from experiment.train_priority import compare, ranking
from sklearn.metrics import r2_score

HORIZONS = [10,30,60]


def costs(base,signs,horizons=HORIZONS):
    sim = copy(base)
    for attr in ['people','transit','heat','smoke','usage']:
        setattr(sim,attr,getattr(base,attr).copy())
    count = len(sim.people)
    waiting = 0
    values = []
    for step in range(1,61):
        waiting += len(sim.people)
        sim.move(signs.copy())
        if step in horizons:
            values.append((5*len(sim.people)+(3*(sim.exposure-base.exposure)+waiting)/step)/count)
        sim.time += 1
        sim.fire()
    return np.array(values)


def main():
    net = models()
    old = joblib.load(ROOT/'model/risk.joblib')
    frames = []
    for seed in range(60001,61001):
        group = list(intervention(seed,net.tab,old,net.risk,evaluate=costs,candidate_count=30))
        frame = pd.DataFrame(group,columns=['seed','agent','sensor',*FIELDS,*['old_'+s for s in COLUMNS],
                                           'without','with','difference'])
        x = frame[FIELDS].to_numpy()
        frame['score'] = compare(x[None,:,:],net.ranker)[0]
        frame['prediction'] = net.value.predict(x)
        for i,h in enumerate(HORIZONS):
            frame[f'y{h}'] = [r[-1][i] for r in group]
        frames.append(frame.drop(columns=['without','with','difference']))
    data = pd.concat(frames,ignore_index=True)
    data.to_csv(DEST/'E05_messages.csv.gz',index=False)
    metrics = []
    for h in HORIZONS:
        y = data[f'y{h}'].values
        error = y-data.prediction
        for name in ['temperature','risk','prediction','score']:
            for k in [1,3,5,10]:
                stats = ranking(y.reshape(-1,30),data[name].values.reshape(-1,30),k)
                metrics.append(dict(horizon=h,policy=name,**stats,mae=abs(error).mean(),
                                    rmse=np.sqrt((error**2).mean()),r2=r2_score(y,data.prediction)))
    pd.DataFrame(metrics).to_csv(DEST/'E05.csv',index=False)


if __name__=='__main__':
    main()
