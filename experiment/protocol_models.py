from experiment.protocol import DEST, Run, models, memory
from experiment.distributed_data import DATA, INPUT, MODELS, OUT
from experiment.evaluate_distributed import scores
from experiment.train_distributed import TabPredictor
from experiment.paired_messages import FIELDS
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve


def compare():
    train,test = [pd.read_csv(DATA/f'{s}.csv.gz') for s in ('train','test')]
    x = test[INPUT].to_numpy(dtype='float32')
    y = test.target.to_numpy()
    missing = test.missing.eq(1)
    risk = ((test.temperature-20)/80+test.smoke)/2
    linear = risk+test.slope*(test.age+test.eta)
    outputs = {name:vals.mask(missing,train.target.mean()).clip(0,1).to_numpy()
               for name,vals in [('Last',risk),('Linear',linear)]}
    algorithms = {'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
                  'RF':RandomForestClassifier(n_estimators=40,max_depth=12,random_state=9,n_jobs=1),
                  'MLP':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,32),
                                          max_iter=40,batch_size=1024,random_state=9))}
    for name,model in algorithms.items():
        model.fit(train[INPUT].to_numpy(dtype='float32'),train.target)
        joblib.dump(model,DEST/f'{name}.joblib')
        outputs[name] = model.predict_proba(x)[:,1]
    outputs['M1'] = models().risk.predict_proba(x)[:,1]
    groups = {'All':np.ones(len(y),bool),'Normal':test.case=='normal','Stale':test.age>=5,
              'Loss':test.loss>=.7,'Failure':test.case=='failure','Rapid':test.case=='rapid',
              'New map':test.case=='unseen'}
    bins = []
    for k in (1,4,8,16,32):
        votes = TabPredictor(k).votes(x)
        p = votes.mean(1)
        outputs['M3' if k==8 else f'K{k}'] = p
        if k>1:
            u = votes.var(1)
            for i,index in enumerate(np.array_split(np.argsort(u),5),1):
                bins.append(dict(k=k,group=i,variance=u[index].mean(),
                                 error=((p[index]>=.5)!=y[index]).mean()))
    pd.DataFrame(bins).to_csv(DEST/'E08.csv',index=False)
    rows,grid = [],[]
    for name,p in outputs.items():
        for group,mask in groups.items():
            rows.append(dict(model=name,scenario=group,n=int(mask.sum()),**scores(y[mask],p[mask])))
        for age in (0,5,10,20,30):
            for eta in (5,10,20,30):
                mask = ((test.age==age)&(test.eta==eta)).to_numpy()
                grid.append(dict(model=name,age=age,eta=eta,n=mask.sum(),
                                 brier=np.mean((p[mask]-y[mask])**2) if mask.any() else None))
    pd.DataFrame(rows).to_csv(DEST/'E01.csv',index=False)
    pd.DataFrame(grid).to_csv(DEST/'E02C.csv',index=False)
    np.savez_compressed(DEST/'E01_predictions.npz',truth=y,**outputs)


def benchmark():
    net = models()
    rows = []
    def measure(name,fn,size=None,parameters=None):
        for _ in range(100):
            fn()
        times = []
        for _ in range(1000):
            start = perf_counter()
            fn()
            times.append((perf_counter()-start)*1000)
        rows.append(dict(model=name,mean_ms=np.mean(times),p50=np.median(times),p95=np.percentile(times,95),
                         p99=np.percentile(times,99),peak_process_mb=memory(),bytes=size,parameters=parameters,
                         **{f'miss_{d}ms':np.mean(np.array(times)>d) for d in (50,100,200,500,1000)}))
    x = pd.read_csv(DATA/'test.csv.gz',nrows=1200)[INPUT].to_numpy(dtype='float32')
    v = pd.read_csv(DATA/'messages_test.csv.gz',nrows=2)[FIELDS].to_numpy()
    for name,model,path,inputs in [('M1',net.risk,'risk',x[:1]),('M2',net.value,'value',v[:1]),
                                   ('Rank',net.ranker,'ranker',v[:1]-v[1:])]:
        fn = getattr(model,'predict_proba',model.predict)
        measure(name,lambda:fn(inputs),(MODELS/f'{path}.joblib').stat().st_size)
        rows[-1].update(trees=model.n_iter_,nodes=sum(len(tree[0].nodes) for tree in model._predictors))
    for name in ['MLP','RF','Logistic']:
        model = joblib.load(DEST/f'{name}.joblib')
        measure(name,lambda:model.predict_proba(x[:1]),(DEST/f'{name}.joblib').stat().st_size)
    for k in [1,4,8,16,32]:
        tab = TabPredictor(k)
        measure(f'TabM-{k}',lambda:tab.votes(x[:1]),(MODELS/f'tab{k}.pt').stat().st_size,
                sum(p.numel() for p in tab.net.parameters()))
    for n in [5,10,12,20,30,50]:
        measure(f'risk_batch_{n}x{2*n}',lambda:net.tab.votes(np.resize(x,(2*n*n,len(INPUT)))))
    sim = Run('FULL',70001,dict(budget=.25))
    sim.time = 1
    sim.fire()
    def decide():
        sim.sense_and_send()
        sim.guidance()
    measure('FULL',decide)
    pd.DataFrame(rows).to_csv(DEST/'E11.csv',index=False)


if __name__=='__main__':
    compare()
    benchmark()
