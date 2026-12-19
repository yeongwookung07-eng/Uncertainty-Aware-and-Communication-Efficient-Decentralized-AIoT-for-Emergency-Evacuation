import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import ndcg_score, mean_squared_error, mean_absolute_error, r2_score
from experiment.paired_messages import FIELDS, COLUMNS
from experiment.distributed_data import DATA, MODELS, OUT, ROOT
from experiment.evaluate_distributed import save, plt


def compare(x,ranker):
    delta = x[:, :, None, :] - x[:, None, :, :]
    return ranker.predict_proba(delta.reshape(-1,x.shape[-1]))[:,1].reshape(delta.shape[:3]).mean(2)


def ranking(y,p,k):
    gains = y.clip(min=0)
    mask = gains.max(1)>0
    chosen = np.take_along_axis(y,np.argsort(-p,axis=1)[:,:k],axis=1)
    ideal = np.sort(y,axis=1)[:,-k:]
    valid = (np.ptp(y,axis=1)>0)&(np.ptp(p,axis=1)>0)
    correlations = [np.corrcoef(rankdata(a),rankdata(b))[0,1] for a,b in zip(y[valid],p[valid])]
    return dict(k=k,positive_groups=mask.sum(),variable_groups=valid.sum(),
                spearman=np.mean(correlations) if correlations else np.nan,
                precision=(chosen[mask]>0).mean(),ndcg=ndcg_score(gains[mask],p[mask],k=k),
                regret=(ideal.sum(1)-chosen.sum(1)).mean())


def load(split):
    d = pd.read_csv(DATA/f'messages_{split}.csv.gz')
    assert d.seed.is_monotonic_increasing and d.groupby('seed').size().eq(12).all()
    assert np.allclose(d['without']-d['with'],d.value)
    return d,d[FIELDS].to_numpy(),d.value.to_numpy()


def main():
    _,x,y = load('train')
    _,v,t = load('validation')
    reg = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=10,early_stopping=False,random_state=1)
    reg.fit(x,y)
    history = [(i,mean_squared_error(y,p),mean_squared_error(t,q))
               for i,(p,q) in enumerate(zip(reg.staged_predict(x),reg.staged_predict(v)),1)]
    reg.set_params(max_iter=min(history,key=lambda row:row[2])[0]).fit(x,y)
    # Only compare different outcomes within the same decision group.
    groups = x.reshape(-1,12,len(FIELDS))
    truth = y.reshape(-1,12)
    g,i,j = np.where(truth[:,:,None]>truth[:,None,:])
    diff = groups[g,i]-groups[g,j]
    ranker = HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=8,early_stopping=False,random_state=1)
    ranker.fit(np.vstack([diff,-diff]),np.repeat([1,0],len(diff)))
    joblib.dump(reg,MODELS/'value.joblib')
    joblib.dump(ranker,MODELS/'ranker.joblib')
    loss = pd.DataFrame(history,columns=['step','train','validation'])
    loss.to_csv(OUT/'value_loss.csv',index=False)
    loss.plot(x='step')
    save('value_loss','Iteration','MSE')
    metrics,curves = [],[]
    for split in ['train','validation','test']:
        d,x,y = load(split)
        prev = joblib.load(ROOT/'model/value.joblib').predict(d[['old_'+c for c in COLUMNS]].to_numpy())
        pred = reg.predict(x)
        for name,p in [('value',pred),('previous',prev),('zero',np.zeros_like(y))]:
            mse = mean_squared_error(y,p)
            metrics.append(dict(split=split,model=name,mse=mse,mae=mean_absolute_error(y,p),
                                rmse=np.sqrt(mse),r2=r2_score(y,p)))
        scores = compare(x.reshape(-1,12,len(FIELDS)),ranker)
        for name,p in [('pairwise',scores),('value',pred),('previous',prev),('temperature',d.temperature.to_numpy())]:
            for k in (range(1,13) if split=='test' else [3]):
                curves.append(dict(split=split,model=name,**ranking(y.reshape(-1,12),p.reshape(-1,12),k)))
    pd.DataFrame(metrics).to_csv(OUT/'regression.csv',index=False)
    table = pd.DataFrame(curves)
    table.to_csv(OUT/'ranking.csv',index=False)
    for metric in ['precision','ndcg','regret']:
        for name,part in table[table.split=='test'].groupby('model'):
            plt.plot(part.k,part[metric],label=name)
        save('value_'+metric,'Packet budget K (of 12)',metric)
    plt.scatter(y,pred,s=8,alpha=.4)
    save('value_scatter','Actual message value','Predicted message value')
    rng = np.random.default_rng(1)
    changes = {}
    for i,field in enumerate(FIELDS):
        z = x.copy()
        rng.shuffle(z[:,i])
        changes[field] = mean_squared_error(y,reg.predict(z))-mean_squared_error(y,pred)
    pd.Series(changes).sort_values().plot.barh(figsize=(8,6))
    save('value_importance','Increase in MSE after permutation','')


if __name__=='__main__':
    main()
