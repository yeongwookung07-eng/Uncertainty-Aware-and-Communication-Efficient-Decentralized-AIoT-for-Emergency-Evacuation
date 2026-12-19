from experiment.additional import OUT
from experiment.protocol import DEST, models
from experiment.critical import train_data, twostage
from experiment.distributed_data import DATA
from experiment.paired_messages import FIELDS
from experiment.train_priority import compare, ranking
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, r2_score
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
import joblib
import numpy as np
import pandas as pd


def describe(name,y):
    a = y.ravel()
    return dict(dataset=name,n=a.size,mean=a.mean(),std=a.std(ddof=1),zero=(a==0).mean(),
                positive=(a>0).mean(),negative=(a<0).mean(),constant=(np.ptp(y,axis=1)==0).mean(),
                minimum=a.min(),maximum=a.max(),**{f'p{i}':np.percentile(a,i) for i in [50,90,95,99]})


def fit():
    train,val = [pd.read_csv(DATA/f'messages_{s}.csv.gz') for s in ['train','validation']]
    x = train[FIELDS].values
    y = train.value.values.reshape(-1,12)
    classifier = HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=8,early_stopping=False,
                         class_weight='balanced',random_state=23).fit(x,y.ravel()>1e-8)
    p = classifier.predict_proba(val[FIELDS].values)[:,1]
    cut = max(np.arange(.05,1,.05),key=lambda c:f1_score(val.value>1e-8,p>=c))
    gains = y.clip(min=0)
    gains /= np.maximum(gains.sum(1,keepdims=True),1e-12)
    alt = HistGradientBoostingRegressor(max_iter=50,max_leaf_nodes=8,early_stopping=False,
                                        random_state=23).fit(x,gains.ravel())
    trained = classifier,models().ranker,alt,cut
    joblib.dump(trained,OUT/'two_stage.joblib')
    return trained


def classify(y,prob,cut):
    flag = y.ravel()>1e-8
    p = prob.ravel()
    return dict(threshold=cut,recall=recall_score(flag,p>=cut),precision=precision_score(flag,p>=cut,zero_division=0),
                f1=f1_score(flag,p>=cut),ap=average_precision_score(flag,p))


def main():
    stats,ranking_rows,stage_rows = [],[],[]
    for name in ['train','validation','test']:
        frame = pd.read_csv(DATA/f'messages_{name}.csv.gz')
        stats.append(describe(name,frame.value.values.reshape(-1,12)))
    net = models()
    rng = np.random.default_rng(5)
    old = fit()
    critical = joblib.load(OUT/'critical.joblib')
    c = np.load(OUT/'critical_train.npz')
    stats.append(describe('E13 train',c['values']))
    x,y = train_data(99001,1000)
    for dataset in ['E13','E05','independent']:
        if dataset=='E13':
            labels = [(300,y)]
            trained = critical
        else:
            df = pd.read_csv(DEST/'E05_messages.csv.gz' if dataset=='E05' else OUT/'horizon.csv.gz')
            x = df[FIELDS].values
            labels = [(h,df[f'y{h}'].values.reshape(-1,30)) for h in [5,10,20,30,60] if f'y{h}' in df]
            trained = old
        two,alt,prob = twostage(x,trained)
        simple = x[:,:len(FIELDS)]
        reg = net.value.predict(simple).reshape(-1,30)
        rank = np.vstack([compare(chunk,net.ranker) for chunk in np.array_split(simple.reshape(-1,30,len(FIELDS)),25)])
        age = simple[:,3].reshape(-1,30)
        score = dict(Random=rng.random(reg.shape),Temperature=simple[:,12].reshape(-1,30),
                     Risk=simple[:,14].reshape(-1,30),Age=np.where(age<0,999,age)+rng.random(reg.shape)*.01,
                     Variance=simple[:,1].reshape(-1,30),Ranking=rank,Regression=reg,
                     TwoStage=two,Listwise=alt)
        for h,y in labels:
            stats.append(describe(f'{dataset}-{h}',y))
            stage_rows.append(dict(dataset=dataset,horizon=h,r2=r2_score(y.ravel(),reg.ravel()),
                                    **classify(y,prob,trained[-1])))
            for name,p in score.items():
                for k in [3,5]:
                    ranking_rows.append(dict(dataset=dataset,horizon=h,method=name,**ranking(y,p,k)))
    pd.DataFrame(stats).to_csv(OUT/'targets.csv',index=False)
    pd.DataFrame(ranking_rows).to_csv(OUT/'ranking.csv',index=False)
    pd.DataFrame(stage_rows).to_csv(OUT/'usefulness.csv',index=False)


if __name__=='__main__':
    main()
