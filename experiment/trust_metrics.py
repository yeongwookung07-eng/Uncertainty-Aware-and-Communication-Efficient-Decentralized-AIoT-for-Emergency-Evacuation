from experiment.final_trust import *
from experiment.protocol import models
from experiment.distributed_data import DATA,INPUT
from experiment.evaluate_distributed import scores
from sklearn.metrics import confusion_matrix
from experiment.v3 import load
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def risk():
    net=models()
    d=pd.read_csv(DATA/'test.csv.gz')
    y=d.target.to_numpy()
    x=d[INPUT].to_numpy(dtype='float32')
    p=net.risk.predict_proba(x)[:,1]
    v=net.tab.votes(x)
    saved=np.load(OUT.parent/'protocol/E01_predictions.npz')
    assert np.array_equal(saved['truth'],y)
    forecasts=dict(Last=saved['Last'],M1=p,M3=v.mean(1))
    results=[]
    points=[]
    rng=np.random.default_rng(42)
    for m,proba in forecasts.items():
        assert np.allclose(proba,saved[m],atol=1e-5)
        confidence=np.maximum(proba,1-proba)
        for group,mask in dict(All=np.ones(len(y),bool),Missing=d.missing.eq(1),Stale=d.age.ge(5),
                               Loss=d.loss.ge(.7),NewMap=d.case.eq('unseen'),Confident=confidence>=.9).items():
            a,b=y[mask],proba[mask]
            tn,fp,fn,tp=confusion_matrix(a,b>=.5).ravel()
            r=scores(a,b)
            part=pd.DataFrame(dict(seed=d.seed[mask].to_numpy(),hit=(b>=.5)==a))
            z=part.groupby('seed').hit.agg(['sum','size']).to_numpy()
            boots=z[rng.integers(len(z),size=(2000,len(z)))].sum(1)
            lo,hi=np.quantile(boots[:,0]/boots[:,1],[.025,.975])
            results.append(dict(model=m,group=group,n=len(a),tn=tn,fp=fp,fn=fn,tp=tp,lower=lo,upper=hi,
                                specificity=tn/(tn+fp),balanced=(tn/(tn+fp)+r['recall'])/2,**r))
        for binid in range(10):
            keep=np.minimum((proba*10).astype(int),9)==binid
            if keep.any():points.append([m,binid,keep.sum(),proba[keep].mean(),y[keep].mean()])
    a=pd.DataFrame(results)
    a.to_csv(DEST/'accuracy.csv',index=False)
    b=pd.DataFrame(points,columns='model bin n predicted observed'.split())
    b.to_csv(DEST/'reliability.csv',index=False)
    print(a.query("group in ['All','Missing','NewMap','Confident']").round(5)[['model','group','n','accuracy','lower','upper','recall','fn','fp','ece','brier']].to_string(index=False))
    fig,ax=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    ax[0].plot([0,1],[0,1],'--',color='gray',label='Ideal')
    for m,g in b.groupby('model'):ax[0].plot(g.predicted,g.observed,'o-',label=m)
    ax[0].set(xlabel='Predicted risk',ylabel='Observed risk',title='Calibration by probability bin')
    ax[0].legend()
    a.query("group=='All'").set_index('model')[['accuracy','recall','balanced']].mul(100).plot.bar(ax=ax[1],rot=0)
    ax[1].set(title='Risk classification at 0.5',ylabel='Percent',ylim=(0,116))
    ax[1].legend(ncols=3,fontsize=8)
    fig.suptitle('Test set  /  300 episodes  /  36,000 predictions')
    fig.savefig(DEST/'accuracy.png',dpi=170)
    plt.close()

def cases():
    from experiment.check_final import Inspect
    rows=[]
    for k,r in map(json.loads,(OUT/'E23.jsonl').open()):
        if k[0]!='Extreme' or k[2]!='D' or not r['incomplete']:continue
        s=Inspect('D',k[1],SCENES['Extreme'],6,5)
        s.capture=True
        s.log=[]
        out=s.execute()
        assert all(r[n]==out[n] for n in ['ecr','pet','hazard_exposure','loop_people','incomplete'])
        exits=[n for n in s.nodes if n.startswith('E') and n not in s.closed]
        last=max(s.endangers.get(n,301) for n in exits)
        rows.append(dict(seed=k[1],incomplete=r['incomplete'],ecr=r['ecr'],fire=s.sources,closed=sorted(s.closed),
            failed=sorted(s.failed),stuck=dict(Counter(s.people.values())),
            repeat=sum(len(set(s.history[i]))<len(s.history[i]) for i in s.people),
            all_open_exits_hazardous_at=last if last<=300 else None,remaining_then=s.log[last-1]['left'] if last<=300 else None))
    assert len(rows)==6
    pd.DataFrame(rows).sort_values('seed').to_csv(DEST/'E24.csv',index=False)
if __name__=='__main__':
    risk()
    cases()
