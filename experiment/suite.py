"""Run after risk, value and train_tabm_value. Shared seeds across all policies."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter
import joblib
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from environment.simulation import Simulation
from experiment.agents import Agents, message, blocked_edges
from experiment.risk import ROOT, MODEL, RESULT, COLUMNS, features
from experiment.value import COLUMNS as VALUE_COLUMNS

LIMIT = 60
REPEATS = 30


def train_controls():
    folder = ROOT / 'data/generated'
    data = pd.read_csv(folder/'train.csv.gz')
    forest = RandomForestClassifier(n_estimators=24, max_depth=10, random_state=42)
    forest.fit(features(data[COLUMNS]), data.future_unsafe)
    joblib.dump([forest], MODEL/'forest.joblib')
    pairs = pd.read_csv(folder/'counterfactual_train.csv.gz')
    reg = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=10, random_state=1,
                                        early_stopping=False)
    reg.fit(pairs[VALUE_COLUMNS[2:]].to_numpy(), pairs.value)
    joblib.dump(reg, MODEL/'communication_only.joblib')


@lru_cache(None)
def weights(name):
    return joblib.load(MODEL/f'{name}.joblib')


@lru_cache(None)
def dual():
    import torch
    torch.set_num_threads(1)
    return Agents('tabm','tabm')


class Trial(Agents):
    def __init__(self, method, seed, config):
        self.method = method
        self.config = config
        fields = ('people','loss','delay','budget','failure','server_down','fires','outage')
        options = dict(people=150, loss=0, delay=0, failure=0, fires=2)
        options.update({k:config[k] for k in fields if k in config})
        policy = method if method.startswith('B') else 'B3'
        Simulation.__init__(self, policy=policy, seed=seed, **options)
        self.predictor = 'risk'
        self.models = weights('forest' if method=='RF' else 'risk')
        self.value = weights('communication_only' if method=='C' else 'value')
        if method=='Dual':
            self.predictor = 'tabm'
            net = dual()
            self.net, self.mean, self.scale, self.value = net.net, net.mean, net.scale, net.value
        if config.get('closed'):
            self.closed.add(f'E{seed%4}')
        if config.get('crowd'):
            for i in range(90):
                self.people[i] = 'R5'
        layout = config.get('layout','A')
        self.layout = layout
        if layout != 'A':
            for a,b in blocked_edges(layout):
                del self.graph[a][b]
                del self.graph[b][a]
            self.sources = ['J5','J6']
            self.heat = dict.fromkeys(self.nodes,0.)
            for node in self.sources:
                self.heat[node] = .7
        if config.get('spatial'):
            nearby = list(self.sources)
            for n in nearby:
                nearby.extend(v for v in self.graph[n] if v not in nearby)
            self.failed = set([n for n in nearby if n in self.sensors][:len(self.failed)])
        for _ in range(15+seed%31):
            super().fire()
        self.critical = self.arrived = self.attempts = self.unsafe = self.missed = 0


    def fire(self):
        if self.config.get('partition') and self.time==12:
            self.heat['J5'] = self.smoke['J5'] = 1.
        super().fire()
        if self.config.get('fast'):
            super().fire()

    def order_packets(self, packets):
        if self.config.get('partition'):
            packets = [p for p in packets if (int(p[2][1:])%4<2)==(int(self.owner[p[3]][1:])%4<2)]
        self.critical += sum(p[4].closed or p[4].risk >= .6 for p in packets)
        if not packets or self.budget==1:
            return Simulation.order_packets(self,packets)
        if self.method in ('Full','Dual'):
            return super().order_packets(packets)
        if self.method=='C':
            scores = self.value.predict([message(self,*p[2:],0,0)[2:] for p in packets])
            return [packets[i] for i in sorted(range(len(packets)), key=lambda i:
                    (packets[i][4].closed,packets[i][4].risk>=.6,scores[i],packets[i][1]),reverse=True)]
        if self.method=='RoundRobin':
            start = (self.time-1)*int(len(packets)*self.budget)%len(packets)
            return packets[start:]+packets[:start]
        if self.method=='Periodic':
            return sorted(packets,key=lambda p: (self.time+self.sensors.index(p[3]))%4)
        if self.method=='Event':
            return sorted(packets,key=lambda p: (p[4].closed,abs(p[4].slope)),reverse=True)
        return Simulation.order_packets(self,packets)

    def deliver(self, packets):
        super().deliver(packets)
        for dest,view in self.views.items():
            self.arrived += sum(obs.time+self.delay==self.time and self.owner[node]!=dest
                                and (obs.closed or obs.risk>=.6) for node,obs in view.items())

    def guidance(self):
        if self.method in ('Full','Dual','U','RF'):
            return super().guidance()
        return {}

    def move(self, directions):
        waiting = set(self.people).difference(self.transit)
        result = super().move(directions)
        for person in waiting:
            self.attempts += 1
            dest = directions[self.people[person]]
            danger = (self.heat[dest]+self.smoke[dest])/2 >= .6
            self.unsafe += danger or dest in self.closed
            self.missed += dest==self.people[person] or dest in self.closed
        return result


def cases():
    for delay in [0,1,3,5,10,20,30]:
        yield 'E1',str(delay),dict(delay=delay),['B3','B5','RF','Full']
    for loss in [0,.1,.3,.5,.7,.9,1]:
        yield 'E2',str(loss),dict(loss=loss),['B2','B3','Full']
    for budget in [1,.75,.5,.25,.1,.05]:
        yield 'E3',str(budget),dict(budget=budget),['B3','RoundRobin','Periodic','Event','B4','Full']
    for spatial in (False,True):
        for down in (False,True):
            for failure in [0,.1,.3,.5]:
                name = f'{"spatial" if spatial else "random"}-down{int(down)}-{failure}'
                yield 'E4',name,dict(spatial=spatial,server_down=down,failure=failure),['B2','B3','Full']
    yield 'E5','combined',dict(loss=.5,delay=3,budget=.25,failure=.3),['B3','U','C','Full','Dual']
    disasters = {
        'A':{},
        'B':dict(loss=.5,delay=10,closed=True),
        'C':dict(loss=.7,failure=.3,budget=.25,server_down=True,closed=True,crowd=True,people=300),
        'D':dict(failure=.5,partition=True,server_down=True,fires=3)}
    for name,config in disasters.items():
        yield 'E6',name,config,['B0','B1','B2','B3','B4','B5','Full','Dual']
    for layout in 'ABC':
        config = dict(layout=layout,people=300,fast=True,spatial=True,failure=.3,outage=(8,20))
        yield 'E7',layout,config,['B3','Full','Dual']


def run(task):
    experiment, condition, config, method, seed = task
    sim = Trial(method,seed,config)
    count = len(sim.people)
    duration = 0
    start = perf_counter()
    while sim.people and sim.time < LIMIT:
        duration += len(sim.people)
        sim.step()
    elapsed = perf_counter()-start
    assert len(sim.people)+sim.evacuated==count and sim.received<=sim.sent
    return dict(experiment=experiment,condition=condition,method=method,seed=seed,
                completion=sim.evacuated/count,exposure=sim.exposure,
                unsafe=sim.unsafe/sim.attempts,unresolved=sim.missed/sim.attempts,
                capped_seconds=duration/count,sent=sim.sent,received=sim.received,
                critical_delivery=sim.arrived/sim.critical if sim.critical else None,
                ms_per_step=1000*elapsed/sim.time)


def main():
    train_controls()
    tasks = [(e,c,config,m,s) for e,c,config,methods in cases()
             for m in methods for s in range(5001,5001+REPEATS)]
    rows = []
    with ProcessPoolExecutor(max_workers=7) as pool:
        for row in pool.map(run,tasks,chunksize=5):
            rows.append(row)
            if len(rows)%300==0:
                print(len(rows),len(tasks),row['experiment'],flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULT/'trials.csv',index=False)
    keys = ['experiment','condition','method']
    metrics = list(frame.columns[4:])
    long = frame.melt(id_vars=keys+['seed'],value_vars=metrics)
    def summarize(data):
        stats = data.groupby(keys+['variable']).value.agg(['count','mean','std'])
        margin = t.ppf(.975,stats['count']-1)*stats['std']/stats['count']**.5
        return stats.assign(lower=stats['mean']-margin,upper=stats['mean']+margin)
    summarize(long).to_csv(RESULT/'summary.csv')
    pairing = ['experiment','condition','seed','variable']
    baseline = long[long.method=='B3'][pairing+['value']].rename(columns={'value':'baseline'})
    paired = long.merge(baseline,on=pairing,validate='many_to_one')
    paired.value -= paired.baseline
    summarize(paired).to_csv(RESULT/'paired_vs_B3.csv')


if __name__=='__main__':
    main()
