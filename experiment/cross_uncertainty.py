from experiment.additional import OUT, predictor
from experiment.distributed_data import DATA, INPUT
from experiment.protocol import models
from experiment.evaluate_distributed import scores
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def entropy(p):
    p = p.astype(float).clip(1e-12,1-1e-12)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)


def evaluate():
    risk = models().risk
    val = pd.read_csv(DATA/'validation.csv.gz')
    validated = risk.predict_proba(val[INPUT].to_numpy('float32'))[:,1]
    prec,rec,threshold = precision_recall_curve(val.target,validated)
    f1 = 2*prec*rec/(prec+rec+1e-12)
    choices = {'default':.5,'max_f1':threshold[f1[:-1].argmax()],
               'recall95':threshold[np.flatnonzero(rec[:-1]>=.95)[-1]]}
    test = pd.read_csv(DATA/'test.csv.gz')
    x = test[INPUT].to_numpy('float32')
    p = risk.predict_proba(x)[:,1]
    y = test.target.values
    rows = []
    for split,prob,truth in [('validation',validated,val.target.values),('test',p,y)]:
        for rule,t in choices.items():
            decisions = prob>=t
            hits = decisions & (truth==1)
            rows.append(dict(split=split,rule=rule,threshold=t,precision=hits.sum()/decisions.sum(),
                             recall=hits.sum()/truth.sum(),f1=2*hits.sum()/(decisions.sum()+truth.sum()),
                             fp=int((decisions & (truth==0)).sum()),fn=int((~decisions & (truth==1)).sum())))
    pd.DataFrame(rows).to_csv(OUT/'threshold.csv',index=False)
    rng = np.random.default_rng(4242)
    random = rng.random(len(y))
    metrics = []
    output = test[['seed','agent','node','second','target']].copy()
    output['m1_p'] = p
    output['m1_error'] = (p>=.5)!=y
    output['m1_class'] = p>=.5
    curves = []
    for k in [4,8,16]:
        votes = predictor(k).votes(x)
        tab = votes.mean(1).astype(float)
        variance = votes.var(1).astype(float)
        disagreement = np.abs(p-tab)
        output[f'tab{k}_p'] = tab
        output[f'tab{k}_variance'] = variance
        output[f'tab{k}_class'] = tab>=.5
        output[f'tab{k}_error'] = (tab>=.5)!=y
        measures = {'random':random,'M1_confidence':np.minimum(p,1-p),'M1_entropy':entropy(p),
                    'TabM_confidence':np.minimum(tab,1-tab),'TabM_entropy':entropy(tab),
                    'TabM_variance':variance,'disagreement':disagreement,
                    'variance_disagreement':4*variance+disagreement,
                    'variance_entropy':4*variance+entropy(tab)}
        for target,prob in [('M1',p),('TabM',tab)]:
            error = ((prob>=.5)!=y).astype(int)
            for method,u in measures.items():
                # Seeded tie-breaking, keep lowest uncertainty first.
                idx = np.lexsort((random,u))
                risk_curve = np.cumsum(error[idx])/np.arange(1,len(y)+1)
                metrics.append(dict(k=k,target=target,method=method,
                    auroc=roc_auc_score(error,u),auprc=average_precision_score(error,u),
                    aurc=risk_curve.mean(),capture10=error[idx[-len(y)//10:]].sum()/error.sum()))
                if k==8:
                    for i in range(1,101):
                        curves.append([target,method,i,risk_curve[i*len(y)//100-1]])
    output.to_csv(OUT/'E15_predictions.csv.gz',index=False)
    table = pd.DataFrame(metrics)
    table.to_csv(OUT/'E15.csv',index=False)
    print(table.query('k==8').round(5).to_string(index=False))
    curve = pd.DataFrame(curves,columns=['target','method','coverage','error'])
    curve.to_csv(OUT/'coverage.csv',index=False)
    fig,axes = plt.subplots(1,2,figsize=(11,5),sharey=True)
    for ax,target in zip(axes,['M1','TabM']):
        for method,d in curve[curve.target==target].groupby('method'):
            ax.plot(d.coverage,d.error,label=method)
        ax.set(title=target+' error',xlabel='Coverage (%)')
    axes[0].set_ylabel('Retained error rate')
    axes[1].legend(loc='upper left',bbox_to_anchor=(1,1))
    fig.tight_layout()
    fig.savefig(OUT/'risk_coverage.png',dpi=160)


if __name__=='__main__':
    evaluate()
