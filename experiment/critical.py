"""E13. A queueing model with nine upstream signs and three isolated exit agents."""
from experiment.additional import OUT
from experiment.protocol import models
from experiment.train_priority import compare
from experiment.paired_messages import FIELDS
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
import joblib
import pandas as pd
import numpy as np

CHANNEL = np.arange(30)
EXIT = CHANNEL%10==0
ROUTE = CHANNEL//10
METHODS = ['None','Random','RR','Risk','Age','Event','Regression','Ranking','TwoStage','Listwise','Full']
NAMES = FIELDS+['changed','redundancy','margin','affected','queue_change']
DEADLINE = 300


def world(seed,people):
    rng = np.random.default_rng(seed)
    length = np.array([50,60,70])+rng.integers(-6,7,3)
    capacity = rng.permutation([1,2,3])
    closure = rng.integers(3)
    when = rng.choice([18,42,75])
    fire = rng.choice([i for i in range(3) if i!=closure])
    ignition = rng.integers(10,45)
    population = rng.multinomial(people,[1/3]*3)
    waves = []
    for i,second in enumerate([20,50,80]):
        intensity = np.clip((second-ignition)/45,0,1)
        smoke = rng.uniform(.01,.16,30)
        smoke[ROUTE==fire] += intensity*rng.uniform(.45,.83,10)
        closed = (CHANNEL==closure*10)&(second>=when)
        load = rng.integers(0,10,30)
        load[EXIT] = rng.integers(0,80,3)
        waves.append((smoke,closed,load,rng.random(30),rng.random(30)))
    return length,capacity,closure,when,fire,ignition,population,waves


def cost(knowledge,length,capacity):
    p,closed,load = knowledge
    return length+load[...,EXIT]/capacity+95*p.reshape(*p.shape[:-1],3,10).mean(-1)+300*closed[...,EXIT]


def outcomes(choice,w,phase,people_before):
    length,cap,blocked,when,fire,ignition,counts,waves = w
    count = counts[phase]
    arrival = 30+phase*30+length[choice]
    stuck = (choice==blocked)&(arrival>=when)
    # Physical closure becomes locally visible at arrival. Use a long return corridor.
    dest = np.where(stuck,(choice+1)%3,choice)
    arrival = arrival+stuck*125
    load = waves[phase][2][EXIT][dest]
    start = np.maximum(arrival,people_before[np.arange(len(choice)),dest])
    finish = start[:,None]+(load[:,None]+np.arange(count))//cap[dest,None]+1
    exposure = (choice==fire)*np.maximum(0,np.minimum(arrival,DEADLINE)-np.maximum(ignition+25,30+phase*30))
    exposure = exposure + (dest==fire)*(np.maximum(0,np.minimum(finish,DEADLINE)-arrival[:,None])).mean(1)
    people_before[np.arange(len(choice)),dest] = finish[:,-1]
    return np.sum(finish<=DEADLINE,axis=1),np.minimum(finish,DEADLINE).sum(1),exposure*count,stuck*count


def local(w,phase,people,loss,budget,delay,age):
    length,cap,_,_,_,_,counts,waves = w
    p,closed,crowd = waves[phase][:3]
    prev = waves[phase-1] if phase else (np.zeros(30),np.zeros(30,bool),np.zeros(30))
    delta = p-prev[0]
    t = 20+30*phase
    local_avg = np.repeat(p.reshape(3,10).mean(1),10)
    local_max = np.repeat(p.reshape(3,10).max(1),10)
    # Each sender sees only its own ten sensors. No remote ground truth in inputs.
    def matrix(*columns):
        return np.column_stack([np.broadcast_to(c,(30,)) for c in columns])
    tab = matrix(20+80*p,p,80*delta/30,delta/30,delay,30,20+80*local_avg,
                 local_avg,1,loss,np.where(p>=.6,0,-1),0,t,20+80*local_max,local_max,9,10)
    raw = matrix(0,0,delta/30,age,crowd,prev[2],2,22,budget,age,9,
                 np.where(EXIT,~closed,-1),20+80*p,p,p,EXIT,length[ROUTE],delay,loss,
                 closed!=prev[1],np.abs(delta)<.05,length[ROUTE]*(.6-p),people/3,crowd-prev[2])
    return tab,raw


def encode(tab,raw):
    votes = models().tab.votes(tab.astype('float32'))
    raw[:,0],raw[:,1] = votes.mean(1),votes.var(1)
    return raw


def train_data(start,size,components=False):
    rows,targets = [],[]
    rng = np.random.default_rng(start)
    for seed in range(start,start+size):
        people = rng.choice([200,300,500])
        w = world(seed,people)
        phase = rng.integers(3)
        current = w[-1][phase]
        known = np.arange(30)<0
        if phase:
            known = rng.random(30)<rng.uniform(.05,.8)
        old = w[-1][phase-1]
        state = [np.where(known,a,0) for a in old[:3]]
        cases = []
        for base,actual in zip(state,current[:3]):
            array = np.tile(base,(31,1))
            array[CHANNEL+1,CHANNEL] = actual
            cases.append(array)
        selected = cost(cases,w[0],w[1]).argmin(1)
        n,pet,het,detour = outcomes(selected,w,phase,np.zeros((31,3)))
        loss = (5*(w[6][phase]-n)+(pet+3*het)/300)/w[6][phase]
        if components:
            count = w[6][phase]
            loss = np.column_stack([count-n,het/DEADLINE,pet/DEADLINE,detour])/count
        targets.append(loss[0]-loss[1:])
        rows.append(local(w,phase,people,rng.choice([0,.3,.5,.7]),rng.choice([.05,.1,.25,.5]),
                          rng.choice([0,5,15]),np.where(known,30,-1)))
    return encode(*(np.vstack(col) for col in zip(*rows))),np.asarray(targets)


def train():
    x,y = train_data(90001,1800)
    v,t = train_data(93001,300)
    np.savez_compressed(OUT/'critical_train.npz',x=x,values=y,validation=v,targets=t)
    positive = y.ravel()>1e-8
    stage = HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=12,random_state=21,
                                           early_stopping=False,class_weight='balanced').fit(x,positive)
    g,i,j = np.where(y[:,:,None]>y[:,None,:]+1e-8)
    grouped = x.reshape(-1,30,x.shape[1])
    pairs = grouped[g,i]-grouped[g,j]
    ranker = HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=10,random_state=21,
                 early_stopping=False).fit(np.vstack([pairs,-pairs]),np.repeat([1,0],len(pairs)))
    # A second ranker fits the normalized gains of each decision list.
    gains = np.maximum(y,0)
    gains /= np.maximum(gains.sum(1,keepdims=True),1e-12)
    listwise = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,random_state=21,
                         early_stopping=False).fit(x,gains.ravel())
    pv = stage.predict_proba(v)[:,1]
    threshold = max(np.arange(.05,1,.05),key=lambda a:f1_score(t.ravel()>1e-8,pv>=a))
    joblib.dump((stage,ranker,listwise,threshold),OUT/'critical.joblib')
    print('train positive',positive.mean(),'threshold',threshold,flush=True)


def twostage(x,artifacts):
    stage,ranker,listwise,cut = artifacts
    p = stage.predict_proba(x)[:,1].reshape(-1,30)
    priority = p.copy()
    for idx,group in enumerate(x.reshape(-1,30,x.shape[1])):
        mask = p[idx]>=cut
        if mask.sum()>1:
            priority[idx,mask] = 1+compare(group[None,mask,:],ranker)[0]
    return priority,listwise.predict(x).reshape(-1,30),p


def evaluate(seed,people,artifacts,extra=None):
    extra = extra or {}
    w = world(seed,people)
    length,capacity,_,_,_,_,counts,waves = w
    # Budget and loss are paired across policies. One broadcast reaches the upstream signs.
    settings = [(loss,budget,delay,m) for loss in [0,.3,.5,.7] for budget in [.05,.1,.25,.5]
                for delay in [0,5,15] for m in [*METHODS,*extra]]
    loss,budget,delay,method = [np.array(a) for a in zip(*settings)]
    total = len(settings)
    known = [np.zeros((total,30)) for _ in range(3)]
    last = np.full((total,30),-1)
    sent = np.zeros(total)
    queue = np.zeros((total,3))
    results = np.zeros((4,total))
    prev = np.zeros_like(last,dtype=bool)
    for phase,(p,closed,load,drop,random_score) in enumerate(waves):
        age = np.where(last<0,-1,30*(phase-last))
        need = np.isin(method,['Ranking','Regression','TwoStage','Listwise',*extra])
        # Cache identical sender views across budget/loss/age combinations.
        keys,lookup = np.unique(np.column_stack([loss[need],budget[need],delay[need],age[need]]),
                                axis=0,return_inverse=True)
        inputs = [local(w,phase,people,a,b,d,z) for a,b,d,*z in keys]
        x = encode(*(np.vstack(col) for col in zip(*inputs)))
        simple = x[:,:len(FIELDS)]
        values = models().value.predict(simple).reshape(-1,30)
        ranked = compare(simple.reshape(-1,30,len(FIELDS)),models().ranker)
        two,alt,_ = twostage(x,artifacts)
        score = np.zeros_like(last,dtype=float)
        for m,v in [('Ranking',ranked),('Regression',values),('TwoStage',two),('Listwise',alt)]:
            score[method==m] = v[lookup[method[need]==m]]
        for m,model in extra.items():
            score[method==m] = model.predict(x).reshape(-1,30)[lookup[method[need]==m]]
        score[method=='Random'] = random_score
        score[method=='Risk'] = p
        score[method=='Age'] = -last[method=='Age']+random_score*.01
        score[method=='RR'] = -((CHANNEL-phase*(budget[method=='RR',None]*30).astype(int))%30)
        score[method=='Event'] = abs(p-(waves[phase-1][0] if phase else 0))+closed
        limit = np.where(method=='Full',30,np.where(method=='None',0,(budget*30).astype(int)))
        send = np.argsort(np.argsort(-score,axis=1,kind='stable'),axis=1)<limit[:,None]
        sent += send.sum(1)
        received = send&(drop>=loss[:,None])
        if phase:
            for array,val in zip(known,waves[phase-1][:3]):
                array[prev] = np.broadcast_to(val,array.shape)[prev]
            last[prev] = phase-1
        prev = received&(delay[:,None]>10)
        now = received&~prev
        for array,val in zip(known,[p,closed,load]):
            array[now] = np.broadcast_to(val,array.shape)[now]
        last[now] = phase
        choice = cost(known,length,capacity).argmin(1)
        results += np.asarray(outcomes(choice,w,phase,queue))
    return [[seed,people,*s,*results[:,i]/people,sent[i]] for i,s in enumerate(settings)]


if __name__=='__main__':
    train()
    artifacts = joblib.load(OUT/'critical.joblib')
    for name,start,n in [('pilot',94001,10),('final',95001,100)]:
        rows = []
        for seed in range(start,start+n):
            for people in [200,300,500]:
                rows.extend(evaluate(seed,people,artifacts))
            if seed%10==0:
                print(name,seed,flush=True)
        df = pd.DataFrame(rows,columns='seed people loss budget delay policy ecr pet het detour sent'.split())
        df.to_csv(OUT/f'E13_{name}.csv.gz',index=False)
