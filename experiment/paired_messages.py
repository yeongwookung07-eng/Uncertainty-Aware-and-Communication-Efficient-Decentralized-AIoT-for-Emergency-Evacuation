from collections import Counter
import random
import joblib
import numpy as np
import pandas as pd
import torch
from environment.simulation import Simulation, route
from experiment.agents import forecast, distances, vector, message
from experiment.distributed_data import DATA, ROOT, MODELS, context
from experiment.risk import features, predict
from experiment.train_distributed import TabPredictor
from experiment.value import rollout, COLUMNS

FIELDS = 'predicted variance delta receiver_age crowd usage alternatives bytes capacity since_sent neighbors exit_available temperature smoke risk exit distance delay loss'.split()


def message_inputs(sim, candidates, predictor):
    # Local traffic counters count prior guidance requests per source node.
    rows, inputs = [], []
    for d,n,obs in candidates:
        owner = sim.owner[n]
        view = sim.views[owner]
        inputs.append(context(sim,owner,n,max(1,distances(d)[n])))
        ack = sim.ack.get((d,n))
        alternatives = sum(not v.startswith('R') and v!=n and
                           (v not in view or not view[v].closed) for v in sim.graph[d])
        size = len(f'{n},{obs.time},{obs.temperature:.3f},{obs.smoke:.4f},{obs.crowd},{int(obs.closed)}'.encode())
        degree = sum(not v.startswith(('R','E')) for v in sim.graph[owner])
        rows.append([obs.slope,sim.time-ack if ack is not None else -1,obs.crowd,
                     sim.usage[n],alternatives,size,sim.budget,
                     sim.time-sim.last_sent[d,n] if (d,n) in sim.last_sent else -1,
                     degree,int(not obs.closed) if n.startswith('E') else -1,
                     obs.temperature,obs.smoke,obs.risk,int(n.startswith('E')),
                     distances(d)[n],sim.delay,sim.loss])
    votes = predictor.votes(np.asarray(inputs,dtype='float32'))
    return np.column_stack((votes.mean(1),votes.var(1),rows))


class LocalSimulation(Simulation):
    layout = 'A'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ack = {}
        self.usage = Counter()

    def deliver(self,packets):
        super().deliver(packets)
        # Assume immediate acknowledgments of delivered packets.
        for dest,view in self.views.items():
            for n,obs in view.items():
                if dest!=self.owner[n]:
                    self.ack[dest,n] = obs.time

    def move(self,directions):
        waiting = Counter(n for i,n in self.people.items() if i not in self.transit)
        result = super().move(directions)
        for n,count in waiting.items():
            if n in self.sensors and n not in self.failed:
                self.usage[n] += count
        return result


def intervention(seed, predictor, previous, risk, *, evaluate=rollout, candidate_count=12):
    rng = random.Random(seed)
    sim = LocalSimulation(seed=seed,people=rng.randint(120,300),fires=rng.randint(1,3),
                     loss=rng.choice([0,.3,.5,.7]),delay=rng.choice([0,1,3,5]),
                     failure=rng.choice([0,.1,.3]),budget=rng.choice([.1,.25,.5,1]))
    sim.layout = 'A'
    if rng.random()<.5:
        sim.closed.add(f'E{seed%4}')
    for _ in range(rng.randrange(5,65)):
        sim.fire()
    for _ in range(rng.randint(3,8)):
        sim.step()
    packets = []
    sim.deliver = packets.extend
    sim.time += 1
    sim.fire()
    sim.sense_and_send()
    candidates = [p[2:] for p in rng.sample(packets,min(len(packets),candidate_count))]
    rows = message_inputs(sim,candidates,predictor)
    for _ in range(sim.delay):
        sim.move({})
        sim.time += 1
        sim.fire()
    pairs = [(f'J{i}',n) for i in range(12) for n in sim.sensors]
    inputs = [context(sim,d,n,max(1,distances(d)[n])) for d,n in pairs]
    for d,n,obs in candidates:
        view = sim.views[d]
        old = view.get(n)
        view[n] = obs
        inputs.append(context(sim,d,n,max(1,distances(d)[n])))
        if old is None:
            del view[n]
        else:
            view[n] = old
    votes = predictor.votes(np.array(inputs,dtype='float32'))
    mean = risk.predict_proba(np.asarray(inputs,dtype="float32"))[:,1]
    var = votes.var(1)
    views = {f'J{i}':{} for i in range(12)}
    for i,(d,n) in enumerate(pairs):
        views[d][n] = forecast(sim.views[d].get(n),mean[i],np.sqrt(var[i]))
    signs = {n:route(sim.graph,n,views[sim.owner[n]],sim.time,'B3')
             for n in sim.nodes if n[0] in 'JC'}
    # Rollouts only advance movement, without updating the live guidance counters.
    from copy import copy
    base = copy(sim)
    base.usage = sim.usage.copy()
    baseline = evaluate(base,signs)
    old_p,old_std = predict(previous,features([vector(sim,*args) for args in candidates]))
    for i,(d,n,obs) in enumerate(candidates):
        j = len(pairs)+i
        view = views[d].copy()
        view[n] = forecast(obs,mean[j],np.sqrt(var[j]))
        updated = signs.copy()
        for start in signs:
            if sim.owner[start]==d:
                updated[start] = route(sim.graph,start,view,sim.time,'B3')
        base.usage = sim.usage.copy()
        cost = evaluate(base,updated) if updated!=signs else baseline
        yield [seed,d,n,*rows[i],*message(sim,d,n,obs,old_p[i],old_std[i]),
               baseline,cost,baseline-cost]


if __name__=='__main__':
    torch.set_num_threads(1)
    predictor = TabPredictor(8)
    risk = joblib.load(MODELS/"risk.joblib")
    previous = joblib.load(ROOT/'model/risk.joblib')
    for split,start,count in [('train',20000,1000),('validation',23000,200),('test',26000,300)]:
        data = [row for seed in range(start,start+count) for row in intervention(seed,predictor,previous,risk)]
        frame = pd.DataFrame(data,columns=['seed','receiver','node',*FIELDS,
                             *['old_'+c for c in COLUMNS],'without','with','value'])
        frame.to_csv(DATA/f'messages_{split}.csv.gz',index=False)
        print(split,len(frame),frame.value.ne(0).sum(),flush=True)
