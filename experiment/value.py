"""Paired short-horizon interventions on an identical evacuation state."""
from copy import copy
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import ndcg_score, mean_absolute_error
from environment.simulation import Simulation, route
from experiment.agents import vector, message, forecast
from experiment.risk import ROOT, MODEL, RESULT, predict, features

COLUMNS = 'probability uncertainty risk slope crowd closed distance exit loss delay'.split()
HORIZON = 18


def rollout(base, signs):
    sim = copy(base)
    sim.people = base.people.copy()
    sim.transit = base.transit.copy()
    sim.heat = base.heat.copy()
    sim.smoke = base.smoke.copy()
    count = len(sim.people)
    waiting = 0
    for _ in range(HORIZON):
        waiting += len(sim.people)
        sim.move(signs.copy())
        sim.time += 1
        sim.fire()
    exposure = sim.exposure-base.exposure
    return (5*len(sim.people) + (3*exposure+waiting)/HORIZON)/count


def intervention(seed, models):
    rng = random.Random(seed)
    sim = Simulation(seed=seed, people=rng.randint(120,300), fires=rng.randint(1,3),
                     loss=rng.choice([0,.3,.5,.7]), delay=rng.choice([0,1,3,5]), failure=0)
    if rng.random() < .5:
        sim.closed.add(f'E{rng.randrange(4)}')
    # Start evacuation at different stages of fire development.
    for _ in range(rng.randrange(5,65)):
        sim.fire()
    for _ in range(rng.randint(3,7)):
        sim.step()
    packets = []
    sim.deliver = packets.extend
    sim.time += 1
    sim.fire()
    sim.sense_and_send()
    candidates = [p[2:] for p in rng.sample(packets, 12)]
    for _ in range(sim.delay):
        sim.move({})
        sim.time += 1
        sim.fire()
    pairs = [(f'J{i}',n) for i in range(12) for n in sim.sensors]
    current = [(d,n,sim.views[d].get(n)) for d,n in pairs]
    rows = [vector(sim,*args) for args in current+candidates]
    probs, std = predict(models, features(rows))
    views = {f'J{i}':{} for i in range(12)}
    for (d,n,obs),p,u in zip(current,probs,std):
        views[d][n] = forecast(obs,p,u)
    signs = {n:route(sim.graph,n,views[sim.owner[n]],sim.time,'B3')
             for n in sim.nodes if n[0] in 'JC'}
    baseline = rollout(sim,signs)
    for (d,n,obs),p,u in zip(candidates,probs[len(current):],std[len(current):]):
        view = dict(views[d])
        view[n] = forecast(obs,p,u)
        updated = signs.copy()
        for start in signs:
            if sim.owner[start] == d:
                updated[start] = route(sim.graph,start,view,sim.time,'B3')
        cost = baseline if updated == signs else rollout(sim,updated)
        yield [seed,d,n,*message(sim,d,n,obs,p,u),baseline,cost,baseline-cost]


def main():
    models = joblib.load(MODEL / 'risk.joblib')
    report = []
    for split, start, size in [('train',2001,1000),('validation',3001,200),('test',3201,300)]:
        rows = [row for seed in range(start,start+size) for row in intervention(seed,models)]
        frame = pd.DataFrame(rows,columns=['scenario','receiver','sensor',*COLUMNS,'without','with','value'])
        frame.to_csv(ROOT / f'data/generated/counterfactual_{split}.csv.gz',index=False)
        if split == 'train':
            reg = HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=10,
                                                early_stopping=False,random_state=1)
            reg.fit(frame[COLUMNS].to_numpy(),frame.value)
            joblib.dump(reg,MODEL / 'value.joblib')
        truth = frame.value.to_numpy().reshape(size,-1)
        gains = truth.clip(min=0)
        useful = gains.max(1)>0
        for method, scores in [('risk',frame.risk.to_numpy()),('value',reg.predict(frame[COLUMNS].to_numpy()))]:
            ranking = scores.reshape(size,-1)
            chosen = np.argsort(-ranking,axis=1)[:,:3]
            report.append(dict(split=split,model=method,groups=size,positive_groups=useful.sum(),
                changed=(truth!=0).sum(),mae=mean_absolute_error(truth,ranking),
                ndcg3=ndcg_score(gains[useful],ranking[useful],k=3) if useful.any() else None,
                top3_mean=np.take_along_axis(truth,chosen,axis=1).mean()))
        print(report[-1],flush=True)
    pd.DataFrame(report).to_csv(RESULT/'ranking.csv',index=False)


if __name__ == '__main__':
    main()
