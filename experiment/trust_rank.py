from experiment.final_trust import DEST,pd,np
from experiment.distributed_data import DATA
from experiment.v3 import load
from experiment.paired_messages import FIELDS
from experiment.train_priority import compare
from sklearn.metrics import ndcg_score

if __name__=='__main__':
    d=pd.read_csv(DATA/'messages_test.csv.gz')
    assert d.groupby('seed').size().eq(12).all()
    d=d.sort_values('seed',kind='stable')
    x=d[FIELDS].to_numpy().reshape(-1,12,len(FIELDS))
    y=d.value.to_numpy().reshape(-1,12)
    keep=y.max(1)>1e-8
    _,rank,ls,_=load('experiment/result/additional/two_stage.joblib')
    pred=ls.predict(x.reshape(-1,len(FIELDS))).reshape(y.shape)
    x[:,:,1]=0
    a=[]
    for name,p in [('M3C',compare(x,rank)),('Listwise',pred),('Risk',x[:,:,14])]:
        win=p==p.max(1,keepdims=True)
        hit=(win & (y>1e-8)).sum(1)/win.sum(1)
        best=(win & np.isclose(y,y.max(1,keepdims=True),atol=1e-8,rtol=0)).sum(1)/win.sum(1)
        a.append(dict(method=name,groups=len(y),positive=int(keep.sum()),top1_positive=hit[keep].mean(),
                      top1_best=best[keep].mean(),ndcg3=ndcg_score(y[keep].clip(min=0),p[keep],k=3)))
    print(pd.DataFrame(a).to_string(index=False))
    pd.DataFrame(a).to_csv(DEST/'rank.csv',index=False)
