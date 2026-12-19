from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import torch
from tabm import TabM
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from experiment.distributed_data import DATA, MODELS, OUT, INPUT


def network(k):
    return TabM.make(n_num_features=len(INPUT),d_out=1,k=k,d_block=32,n_blocks=2,dropout=.1)


class TabPredictor:
    def __init__(self,k):
        state,self.mean,self.scale = torch.load(MODELS/f'tab{k}.pt',weights_only=True)
        self.net = network(k)
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def votes(self,x):
        z = (torch.as_tensor(x,dtype=torch.float32)-self.mean)/self.scale
        return torch.cat([self.net(batch).squeeze(-1).sigmoid() for batch in z.split(2048)]).numpy()


def train():
    torch.set_num_threads(2)
    MODELS.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    train,valid,test = [pd.read_csv(DATA/f'{s}.csv.gz') for s in ['train','validation','test']]
    x,v,q = [d[INPUT].to_numpy(dtype=np.float32) for d in [train,valid,test]]
    losses = []
    model = HistGradientBoostingClassifier(max_iter=100,early_stopping=False,random_state=42)
    model.fit(x,train.target)
    for i,(a,b) in enumerate(zip(model.staged_predict_proba(x),model.staged_predict_proba(v)),1):
        losses.append(['risk',i,log_loss(train.target,a),log_loss(valid.target,b)])
    model.set_params(max_iter=min(losses,key=lambda r:r[-1])[1]).fit(x,train.target)
    joblib.dump(model,MODELS/'risk.joblib')
    print('risk saved',flush=True)
    x = torch.from_numpy(x)
    mean,scale = x.mean(0),x.std(0).clamp_min(1e-5)
    z = (x-mean)/scale
    y = torch.tensor(train.target.values,dtype=torch.float32)
    stats = []
    for k in [8,1,4,16,32]:
        torch.manual_seed(42)
        net = network(k)
        optimizer = torch.optim.AdamW(net.parameters(),lr=.004)
        best = float('inf')
        for epoch in range(1,13):
            net.train()
            total = 0
            for idx in torch.randperm(len(y)).split(2048):
                logits = net(z[idx]).squeeze(-1)
                truth = y[idx,None].expand_as(logits)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,truth)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()*len(idx)
            net.eval()
            with torch.no_grad():
                batches = ((torch.from_numpy(v)-mean)/scale).split(2048)
                votes = torch.cat([net(b).squeeze(-1).sigmoid() for b in batches])
                score = log_loss(valid.target,votes.mean(1).numpy())
                individual = torch.nn.functional.binary_cross_entropy(votes,
                    torch.tensor(valid.target.values,dtype=torch.float32)[:,None].expand_as(votes))
            losses.append([f'tab{k}',epoch,total/len(y),individual.item()])
            if score<best:
                best,best_epoch = score,epoch
                torch.save((net.state_dict(),mean,scale),MODELS/f'tab{k}.pt')
        predictor = TabPredictor(k)
        votes = predictor.votes(q)
        assert votes.shape==(len(q),k)
        np.savez_compressed(OUT/f'tab{k}.npz',votes=votes,mean=votes.mean(1),variance=votes.var(1))
        start = perf_counter()
        for _ in range(200):
            predictor.votes(q[:1])
        latency = (perf_counter()-start)*5
        params = sum(p.numel() for p in net.parameters())
        stats.append(dict(k=k,epoch=best_epoch,validation_bce=best,single_ms=latency,
                          parameters=params,weights_bytes=sum(p.numel()*p.element_size() for p in net.parameters()),
                          checkpoint_bytes=(MODELS/f'tab{k}.pt').stat().st_size))
        print(stats[-1],flush=True)
        pd.DataFrame(stats).to_csv(OUT/'size.csv',index=False)
        pd.DataFrame(losses,columns=['model','step','train','validation']).to_csv(OUT/'risk_loss.csv',index=False)


if __name__=='__main__':
    train()
