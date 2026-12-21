"""E26 selector-only transfer on original E13 queues. No sign-level R5/EP6."""
from experiment.final_trust import *
from experiment.critical import world,local,encode,outcomes,cost,models,compare,FIELDS
from experiment.v3 import load

def run(seed):
    w=world(seed,300)
    length,cap=w[:2]
    net=models()
    rank=load('experiment/result/additional/two_stage.joblib')[2]
    state=[np.zeros((2,30)) for _ in range(3)]
    last=np.full((2,30),-1)
    pending=np.zeros((2,30),bool)
    queues=np.zeros((2,3))
    total=np.zeros((4,2))
    for step,(p,closed,crowd,drop,tie) in enumerate(w[-1]):
        age=np.where(last<0,-1,(step-last)*30)
        x=np.array([encode(*local(w,step,300,.5,.1,15,a))[:,:len(FIELDS)] for a in age])
        x[0,:,1]=0
        pair=compare(x[:1],net.ranker)[0]
        value=net.value.predict(x[0])
        score=rank.predict(x[1])
        chosen=np.zeros_like(pending)
        for j,keys in enumerate([(tie,value,pair,p>=.6,closed),(tie,score,p>=.6,closed)]):
            chosen[j,np.lexsort(keys)[-3:]]=True
        if step:
            for a,b in zip(state,w[-1][step-1][:3]):
                a[pending]=np.broadcast_to(b,a.shape)[pending]
            last[pending]=step-1
        pending=chosen & (drop>=.5)
        choice=cost(state,length,cap).argmin(1)
        total+=np.asarray(outcomes(choice,w,step,queues))
    return [[seed,m,*total[:,j]/300] for j,m in enumerate(['M3C','D'])]

if __name__=='__main__':
    rows=[r for i in range(173001,173101) for r in run(i)]
    df=pd.DataFrame(rows,columns='seed arm ecr pet exposure detour'.split())
    df.to_csv(DEST/'E26_queue.csv',index=False)
    report(df,'queue','D',['ecr','pet','exposure','detour'])
