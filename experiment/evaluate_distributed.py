import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn import metrics as m
from sklearn.calibration import calibration_curve
from experiment.distributed_data import INPUT, DATA, OUT, MODELS
from experiment.agents import Agents
from experiment.train_distributed import TabPredictor


def save(name,x,y):
    plt.xlabel(x)
    plt.ylabel(y)
    if plt.gca().get_legend_handles_labels()[0]:
        plt.legend()
    plt.tight_layout()
    plt.savefig(OUT/f'{name}.png',dpi=160)
    plt.close()


def scores(y,p):
    y = np.asarray(y)
    pred = p>=.5
    bins = np.minimum((p*10).astype(int),9)
    ece = np.abs(np.bincount(bins,weights=p-y)).sum()/len(p)
    rec = m.recall_score(y,pred,zero_division=0)
    precision,recall,_ = m.precision_recall_curve(y,p)
    return dict(loss=m.log_loss(y,p),accuracy=(y==pred).mean(),
                precision=m.precision_score(y,pred,zero_division=0),recall=rec,
                f1=m.f1_score(y,pred),auc=m.roc_auc_score(y,p),pr_auc=m.auc(recall,precision),
                fnr=1-rec,brier=np.mean((p-y)**2),ece=ece)


def evaluate():
    torch.set_num_threads(2)
    d = pd.read_csv(DATA/'test.csv.gz')
    y = d.target.to_numpy()
    x = d[INPUT].to_numpy(dtype='float32')
    old = d[['temperature','smoke','slope','age','loss','crowd','eta']].to_numpy(dtype=float)
    old[d.missing==1, :4] = np.nan
    old[d.missing==1,5] = np.nan
    model = joblib.load(MODELS/'risk.joblib')
    predictions = {'risk':model.predict_proba(x)[:,1]}
    for method in ['risk','tabm']:
        agent = Agents(method)
        predictions['old_'+method] = np.concatenate([agent.estimate(b)[0] for b in np.array_split(old,18)])
    results,uncertainty,losses = [],[],[]
    for k in [1,4,8,16,32]:
        stored = np.load(OUT/f'tab{k}.npz')
        votes = stored['votes']
        predictions[f'tab{k}'] = votes.mean(1)
        for i,p in enumerate(votes.T):
            losses.append([k,i,m.log_loss(y,p)])
        errors = ((votes.mean(1)>=.5)!=y)
        var = votes.var(1)
        for case,mask in [('all',np.ones(len(y),bool))]+[(case,(d.case==case).values) for case in d.case.unique()]:
            err = errors[mask]
            u = var[mask]
            auc = m.roc_auc_score(err,u) if 0<err.sum()<len(err) and k>1 else None
            uncertainty.append([k,case,u.mean(),err.mean(),auc])
        if k>1:
            order = np.argsort(var)
            count = np.arange(1,len(y)+1)
            plt.plot(count/len(y),errors[order].cumsum()/count,label=f'K={k}')
    save('coverage','Coverage','Classification error')
    pd.DataFrame(uncertainty,columns=['k','case','variance','error','error_auc']).to_csv(OUT/'uncertainty.csv',index=False)
    pd.DataFrame(losses,columns=['k','member','bce']).to_csv(OUT/'members.csv',index=False)
    for name,p in predictions.items():
        for group,mask in [('all',np.ones(len(y),bool)),('missing',d.missing==1),('observed',d.missing==0),
                           ('unseen',d.case=='unseen')]:
            results.append(dict(model=name,group=group,**scores(y[mask],p[mask])))
    pd.DataFrame(results).to_csv(OUT/'classification.csv',index=False)
    for name,history in pd.read_csv(OUT/'risk_loss.csv').groupby('model'):
        plt.plot(history.step,history.train,label='Train')
        plt.plot(history.step,history.validation,label='Validation')
        save(name+'_loss','Iteration / epoch','BCE')
    for name in ['risk','tab8']:
        p = predictions[name]
        m.ConfusionMatrixDisplay.from_predictions(y,p>=.5,values_format='d',cmap='Blues')
        save(name+'_matrix','Predicted','Actual')
    for curve in ['roc','pr','calibration','age','eta']:
        for name in ['old_risk','old_tabm','risk','tab8']:
            p = predictions[name]
            if curve=='roc':
                a,b,_ = m.roc_curve(y,p)
            elif curve=='pr':
                b,a,_ = m.precision_recall_curve(y,p)
            elif curve=='calibration':
                b,a = calibration_curve(y,p,n_bins=10)
            else:
                grouped = pd.Series((p-y)**2).groupby(d[curve]).mean()
                grouped = grouped[grouped.index>=0]
                a,b = grouped.index,grouped.values
            plt.plot(a,b,label=name)
        if curve=='calibration':
            plt.plot([0,1],[0,1],'k--')
        labels = dict(roc=('False positive rate','Recall'),pr=('Recall','Precision'),
                      calibration=('Predicted','Observed'),age=('AoI (s)','Brier score'),eta=('ETA (s)','Brier score'))
        save(curve,*labels[curve])
    tab = TabPredictor(8)
    for name,fn in [('risk',lambda z:model.predict_proba(z)[:,1]),('tab8',lambda z:tab.votes(z).mean(1))]:
        rng = np.random.default_rng(1)
        changes = {}
        for i,field in enumerate(INPUT):
            z = x.copy()
            rng.shuffle(z[:,i])
            changes[field] = ((fn(z)-y)**2).mean()-((predictions[name]-y)**2).mean()
        pd.Series(changes).sort_values().plot.barh(figsize=(8,6))
        save(name+'_importance','Increase in Brier score after permutation','')


if __name__=='__main__':
    evaluate()
