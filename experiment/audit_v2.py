from copy import deepcopy
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import accuracy_score,log_loss
from experiment.cooperative import Cooperative
from experiment.distributed_data import INPUT, DATA, MODELS, OUT, context
from experiment.paired_messages import FIELDS, message_inputs
from experiment.train_distributed import TabPredictor


def audit():
    torch.set_num_threads(1)
    seeds = set()
    results = []
    assert not set(INPUT+FIELDS).intersection({'seed','agent','node','target','with','without','value','case'})
    model = joblib.load(MODELS/'risk.joblib')
    for split in ['train','validation','test']:
        data = pd.read_csv(DATA/f'{split}.csv.gz')
        messages = pd.read_csv(DATA/f'messages_{split}.csv.gz')
        for frame,size in [(data,120),(messages,12)]:
            assert frame.groupby('seed').size().eq(size).all()
            streams = {int(seed)+i for seed in frame.seed.unique() for i in range(3)}
            assert not seeds.intersection(streams)
            seeds.update(streams)
        assert np.allclose(messages['without']-messages['with'],messages.value)
        assert data.loc[data.missing.eq(1),['temperature','smoke','age']].eq(-1).all().all()
        assert (data.missing.eq(1) | data.age.between(0,data.second)).all()
        assert not data.loc[data.case.eq('no_fire'),'target'].any()
        x = data[INPUT].to_numpy(dtype='float32')
        if split=='train':
            train = torch.from_numpy(x)
        for k in [1,4,8,16,32]:
            tab = TabPredictor(k)
            torch.testing.assert_close(tab.mean,train.mean(0))
            torch.testing.assert_close(tab.scale,train.std(0).clamp_min(1e-5))
            if split=='test':
                votes = np.load(OUT/f'tab{k}.npz')['votes']
                np.testing.assert_allclose(tab.votes(x[:256]),votes[:256],atol=1e-5)
        for name,p in [('risk',model.predict_proba(x)[:,1]),('tab8',TabPredictor(8).votes(x).mean(1))]:
            results.append(dict(split=split,model=name,accuracy=accuracy_score(data.target,p>=.5),
                                all_safe_accuracy=1-data.target.mean(),loss=log_loss(data.target,p)))
    sim = Cooperative(seed=30001,server_down=True,budget=.25,loss=.5)
    for _ in range(10):
        sim.step()
    assert len(sim.signs)==12 and sim.received>0
    candidates = [(d,n,sim.views[sim.owner[n]][n]) for n in sim.sensors if n not in sim.failed
                  for d in ['J0'] if sim.owner[n]!='J0']
    def inputs(s):
        return np.array([context(s,'J0',n,5) for n in s.sensors]),message_inputs(s,candidates,s.tab)
    before = inputs(sim)
    hidden = deepcopy(sim)
    hidden.heat = hidden.smoke = dict.fromkeys(sim.nodes,1.)
    hidden.people.clear()
    hidden.transit.clear()
    hidden.failed = set(sim.sensors)
    hidden.closed = set(sim.nodes)
    for a,b in zip(before,inputs(hidden)):
        np.testing.assert_allclose(a,b)
    print(pd.DataFrame(results))
    pd.DataFrame(results).to_csv(OUT/'audit.csv',index=False)


if __name__=='__main__':
    audit()
