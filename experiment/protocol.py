"""Frozen v2 evaluation. All rates are fractions; times in seconds except *_ms."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
import random
import resource
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import psutil
import time
from functools import lru_cache
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import torch
from environment.simulation import Simulation, Reading, route
from experiment.agents import distances, blocked_edges, forecast
from experiment.cooperative import Cooperative
from experiment.paired_messages import LocalSimulation, message_inputs
from experiment.distributed_data import OUT, context

DEST = OUT.parent/'protocol'
LIMIT = 300
SIGNS = [f'J{i}' for i in range(12)]
COMM = {'M2','M1C','M3C','FULL','Fusion','Learned','NoVar'}
TAB = {'M3','M3C','M3U','FULL','Fusion'}
POLICIES = {'Random','RR','Periodic','Highest','Event','Age','Learned','NoVar','HighestU'}


@lru_cache(None)
def models():
    torch.set_num_threads(1)
    return Cooperative()


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)


class Run(Cooperative):
    def __init__(self, method,seed,cfg,record=False):
        self.cfg,self.method,self.seed = cfg,method,seed
        policy = {'B2':'B2','StaticFallback':'B2','LastRoute':'B2','B0':'B0',
                  'B1':'B1','B4':'B5','B5':'B4'}.get(method,'B3')
        LocalSimulation.__init__(self,policy=policy,seed=seed,people=cfg.get('people',200),
            fires=cfg.get('fires',1),loss=cfg.get('loss',0),budget=cfg.get('budget',1),
            failure=cfg.get('failure',0),delay=cfg.get('delay',0))
        self.layout = cfg.get('layout','A')
        for a,b in blocked_edges(self.layout):
            del self.graph[a][b]
            del self.graph[b][a]
        if self.layout!='A':
            self.static = {n:route(self.graph,n,{},0,'B0') for n in self.nodes}
        self.total = len(self.people)
        self.closed = set(random.Random(seed).sample([f'E{i}' for i in range(4)],cfg.get('blocked',0)))
        self.fault = cfg.get('fault','random')
        self.broken = self.failed.copy()
        if self.fault=='spatial':
            self.broken = set(self.nearest()[:len(self.failed)])
        self.failed = self.broken if self.fault in ('random','spatial') else set()
        self.risk,self.tab,self.value,self.ranker = (getattr(models(),n) for n in ('risk','tab','value','ranker'))
        self.start_fire = self.sources[:]
        if cfg.get('timeline') or cfg.get('safe'):
            self.sources = []
            self.heat = dict.fromkeys(self.nodes,0.)
        self.partition = False
        self.trace = [] if record else None
        self.initial = self.people.copy()
        self.last = self.static.copy()
        self.stats = Counter()
        self.arrival = []
        self.ages,self.timings = [],[]
        self.history = {i:[n] for i,n in self.people.items()}
        self.counts = Counter()
        self.future = defaultdict(list)
        self.checks = defaultdict(list)
        self.calibration = np.zeros((10,3))
        self.predictions = {}
        self.timeline = []
        self.frozen = {}
        self.agent_down = Counter()
        self.variance = {}
        self.risk_map = {}
        self.scale = cfg.get('delta',1 if method in ('FULL','M3U','Fusion') else 0)

    def nearest(self):
        return sorted(self.sensors,key=lambda n:min(distances(s,self.layout)[n] for s in self.sources))

    def fire(self):
        t = self.time
        down = self.cfg.get('down',999)
        self.server_down = down<=t<self.cfg.get('restore',999)
        self.partition = t>=self.cfg.get('partition',999)
        if self.cfg.get('timeline'):
            # Pilot evacuation takes about 30 s. Compress the event sequence.
            if t==2:
                self.sources = self.start_fire
                self.heat[self.sources[0]] = .7
            if t==4:
                self.smoke[self.sources[0]] = .9
            if t==6:
                self.failed = set(self.nearest()[:9])
            if t>=8:
                self.loss = .5
            if t==12:
                self.closed.add(f'E{self.seed%4}')
            if t>=14:
                self.budget = .25
            if t==18:
                self.smoke['J5'] = self.heat['J5'] = 1.
        super().fire()
        if self.cfg.get('fast'):
            super().fire()
        for n in self.future.pop(t,[]):
            self.stats['danger'] += self.danger(n)
        for n,p,missing in self.checks.pop(t,[]):
            y = self.danger(n)
            self.stats['positive'] += y
            self.stats['fn'] += y and p<.5
            self.stats['brier'] += (p-y)**2
            self.stats['eval'] += 1
            self.stats['unknown'] += missing
            self.stats['correct'] += missing and ((p>=.5)==y)
            self.calibration[min(9,int(p*10))] += (1,p,y)

    def danger(self,n):
        return (self.heat[n]+self.smoke[n])>=1.2

    def sense_and_send(self):
        if self.fault=='intermittent':
            self.failed = self.broken if (self.time//5)%2==0 else set()
        original_heat,original_smoke = self.heat,self.smoke
        if self.fault in ('noisy','frozen'):
            self.heat,self.smoke = self.heat.copy(),self.smoke.copy()
            rng = random.Random(self.seed*1000+self.time)
            for n in sorted(self.broken):
                if self.fault=='noisy':
                    self.heat[n] = np.clip(self.heat[n]+rng.gauss(0,.25),0,1)
                    self.smoke[n] = np.clip(self.smoke[n]+rng.gauss(0,.25),0,1)
                else:
                    self.heat[n],self.smoke[n] = self.frozen.setdefault(n,(self.heat[n],self.smoke[n]))
        super().sense_and_send()
        self.heat,self.smoke = original_heat,original_smoke

    def order_packets(self,packets):
        if self.fault=='frozen':
            for i,(key,r,d,n,obs) in enumerate(packets):
                if n in self.broken:
                    fixed = self.frozen.setdefault(('obs',n),obs)
                    obs = Reading(obs.time,fixed.temperature,fixed.smoke,fixed.crowd,fixed.closed,0.)
                    self.views[self.owner[n]][n] = obs
                    packets[i] = ((obs.closed,obs.risk>=.6,0,obs.crowd),r,d,n,obs)
        self.stats['possible'] += len(packets)
        self.stats['critical'] += sum(p[-1].closed or p[-1].risk>=.6 for p in packets)
        if not packets or self.budget==1:
            return packets
        start = perf_counter()
        method = self.method
        if method in COMM or method=='HighestU':
            x = message_inputs(self,[p[2:] for p in packets],self.tab)
            if method in ('M2','M1C'):
                x[:,0] = [p[4].risk for p in packets]
                if method=='M1C':
                    inputs = [context(self,self.owner[n],n,max(1,distances(d)[n])) for _,_,d,n,_ in packets]
                    x[:,0] = self.risk.predict_proba(np.asarray(inputs,dtype='float32'))[:,1]
            if method in ('M2','M1C','M3C','NoVar'):
                x[:,1] = 0
            if method=='HighestU':
                result = [packets[i] for i in np.argsort(-x[:,1])]
            else:
                delta = x[:,None,:]-x[None,:,:]
                wins = self.ranker.predict_proba(delta.reshape(-1,x.shape[1]))[:,1]
                score = wins.reshape(len(x),-1).mean(1)
                values = self.value.predict(x)
                def key(i):
                    obs = packets[i][4]
                    return obs.closed,obs.risk>=.6,score[i],values[i],packets[i][1]
                result = [packets[i] for i in sorted(range(len(x)),key=key,reverse=True)]
        elif method in ('Random','Highest','Event','Age','Periodic','B5'):
            def priority(p):
                key,r,d,n,obs = p
                if method=='Highest':
                    return obs.risk,r
                if method=='Event':
                    return abs(obs.slope),r
                if method=='Age':
                    return -self.ack.get((d,n),-1),r
                if method=='Periodic':
                    return (self.time+self.sensors.index(n))%4
                return (key,r) if method=='B5' else r
            result = sorted(packets,key=priority,reverse=True)
        else:
            offset = ((self.time-1)*int(len(packets)*self.budget))%len(packets)
            result = packets[offset:]+packets[:offset]
        self.stats['selection'] += perf_counter()-start
        return result

    def deliver(self,packets):
        # Exogenous loss draws are keyed to links, independent of scheduling.
        rng = random.Random(self.seed*1000+self.time)
        drops = {(d,n):rng.random() for _,_,d,n,_ in sorted(packets,key=lambda p:p[2:4])}
        burst = random.Random(self.seed*1000+(self.time-1)//5).random()
        count = int(len(packets)*self.budget)
        for _,_,d,n,obs in packets[:count]:
            self.sent += 1
            self.last_sent[d,n] = self.time
            draw = burst if self.cfg.get('burst') else drops[d,n]
            if draw>=self.loss:
                self.pending[self.time+self.delay].append((d,n,obs))
        for d,n,obs in self.pending.pop(self.time,[]):
            if self.partition and (int(self.owner[n][1:])%4<2)!=(d=='server' or int(d[1:])%4<2):
                continue
            self.views[d][n] = obs
            self.ack[d,n] = obs.time
            self.received += 1
            self.stats['urgent'] += obs.closed or obs.risk>=.6

    def guidance(self):
        method = self.method
        central = self.policy=='B2'
        views = self.views
        if central and self.server_down:
            return (self.last if method=='LastRoute' else self.static).copy()
        if method=='B0':
            return self.static.copy()
        if method=='B1':
            return {}
        if method=='Oracle':
            crowd = Counter(self.people.values())
            actual = {n:Reading(self.time,20+80*self.heat[n],self.smoke[n],crowd[n],n in self.closed,0) for n in self.nodes}
            views = dict.fromkeys(SIGNS,actual)
        if method in TAB or method in POLICIES or method in ('M1','M1C'):
            pairs = [(d,n) for d in SIGNS for n in self.sensors]
            x = np.asarray([context(self,d,n,max(1,distances(d,self.layout)[n])) for d,n in pairs],dtype='float32')
            if method in TAB or method in POLICIES:
                votes = self.tab.votes(x)
                p,u = votes.mean(1),votes.std(1)
            else:
                u = np.zeros(len(x))
            if method in ('M1','M1C','Fusion'):
                p = self.risk.predict_proba(x)[:,1]
            views = defaultdict(dict)
            self.stats['variance'] += float(np.mean(u*u))
            if self.trace is not None:
                self.risk_map = dict(zip(self.sensors,p.reshape(12,-1).mean(0)))
                self.variance = dict(zip(self.sensors,(u*u).reshape(12,-1).mean(0)))
            for (d,n),prob,std in zip(pairs,p,u):
                views[d][n] = forecast(self.views[d].get(n),float(prob),float(std)*self.scale)
        for i,d in enumerate(SIGNS):
            # Deterministic rotating target, common to every method.
            n = self.sensors[(self.time+7*i)%len(self.sensors)]
            eta = max(1,distances(d,self.layout)[n])
            obs = views['server' if central else d].get(n)
            if obs:
                score = obs.risk
                if method=='B4':
                    score += obs.slope*(self.time-obs.time+eta)
                self.checks[self.time+eta].append((n,min(1.,max(0.,score)),n not in self.views[d]))
        directions = {n:route(self.graph,n,views['server' if central else self.owner[n]],self.time,self.policy)
                      for n in self.nodes if n[0] in 'JC'}
        self.last = directions.copy()
        return directions

    def execute(self):
        start = perf_counter()
        for t in range(1,LIMIT+1):
            self.time = t
            self.fire()
            before = self.sent
            clock = perf_counter()
            self.sense_and_send()
            directions = self.guidance()
            self.timings.append((perf_counter()-clock)*1000)
            self.ages.extend(t-obs.time for d,view in self.views.items() for n,obs in view.items()
                             if d!=self.owner[n])
            if self.cfg.get('low'):
                for n in SIGNS:
                    if random.Random(self.seed*10000+t*20+int(n[1:])).random()<.5:
                        directions[n] = self.static[n]
            for d in SIGNS:
                if self.server_down and self.policy=='B2' or directions.get(d)==d:
                    self.agent_down[d] += 1
                if directions.get(d) and directions.get(directions[d])==d:
                    self.stats['conflicts'] += 1
            waiting = set(self.people).difference(self.transit)
            old = len(self.people)
            arrivals = [(i,v) for i,(end,v) in self.transit.items() if t==end and v not in self.closed]
            self.move(directions)
            self.arrival.extend([t]*(old-len(self.people)))
            for i,n in arrivals:
                self.stats['loops'] += n in self.history[i][-3:-1]
                self.history[i].append(n)
                self.stats['moves'] += 1
            for i in waiting:
                node = self.people[i]
                dest = directions[node]
                if dest==node:
                    self.stats['unresolved'] += 1
                else:
                    self.stats['decisions'] += 1
                    eta = round(self.graph[node][dest]*self.pace[i])
                    self.future[t+eta].append(dest)
            if self.trace is not None:
                self.trace.append((self.people.copy(),self.transit.copy(),directions.copy(),self.failed.copy(),
                                   self.closed.copy(),self.risk_map,self.variance,{n:self.danger(n) for n in self.nodes},
                                   self.exposure,self.sent,self.server_down))
            self.timeline.append((self.evacuated,self.sent-before))
            assert self.evacuated+len(self.people)==self.total
            if not self.people:
                break
        length = self.time
        while self.future or self.checks:
            self.time += 1
            self.fire()
        s = self.stats
        duration = np.asarray(self.timings)
        def ratio(a,b):
            return a/b if b else None
        down = sum(self.agent_down.values())
        return dict(evacuated=self.evacuated,incomplete=len(self.people),ecr=self.evacuated/self.total,
            mean_time=ratio(sum(self.arrival),self.evacuated),p95_time=np.percentile(self.arrival,95) if self.arrival else None,
            pet=(sum(self.arrival)+LIMIT*len(self.people))/self.total,hazard_exposure=self.exposure/self.total,
            unsafe_routing=ratio(s['danger'],s['decisions']),unresolved_guidance=ratio(s['unresolved'],s['decisions']+s['unresolved']),
            loops=ratio(s['loops'],s['moves']),conflicts=s['conflicts']/(12*length),availability=1-down/(12*length),
            sent_messages=self.sent,delivered_messages=self.received,transmitted_bytes=32*self.sent+8*self.received,
            overhead=8*self.received,delivery=ratio(self.received,self.sent),critical=ratio(s['urgent'],s['critical']),
            saving=ratio(s['possible']-self.sent,s['possible']),aoi=np.mean(self.ages) if self.ages else None,
            aoi95=np.percentile(self.ages,95) if self.ages else None,selection_ms=s['selection']*1000/length,
            inference_ms=duration.mean(),p95_ms=np.percentile(duration,95),deadline_miss_rate=(duration>1000).mean(),
            prediction_error=ratio(s['brier'],s['eval']),fnr=ratio(s['fn'],s['positive']),
            missing_accuracy=ratio(s['correct'],s['unknown']),ece=ratio(abs(self.calibration[:,1]-self.calibration[:,2]).sum(),s['eval']),
            uncertainty=s['variance']/length,steps=length,runtime=perf_counter()-start,memory_mb=memory(),
            agents=[self.agent_down[d] for d in SIGNS],timeline=self.timeline)


def design():
    for delay in (0,1,3,5,10,20,30):
        yield 'E02',str(delay),dict(delay=delay),'B3 B4 M1 M3 M3U Oracle'
    for burst in (False,True):
        for loss in (0,.1,.3,.5,.7,.9,1):
            yield 'E03B' if burst else 'E03',str(loss),dict(loss=loss,burst=burst),'B0 B2 B3 M1 M3 FULL Oracle'
    for budget in (1,.75,.5,.25,.1,.05):
        yield 'E04',str(budget),dict(budget=budget),'Random RR Periodic Highest Event Age Learned'
        if budget!=.75:
            for loss in (0,.3,.5,.7):
                yield 'E04C',f'{budget}-{loss}',dict(budget=budget,loss=loss),'RR Learned'
    for kind in ('random','spatial','noisy','frozen','intermittent'):
        for rate in (0,.1,.2,.3,.5):
            yield 'E06',f'{kind}-{rate}',dict(fault=kind,failure=rate),'B3 B4 M1 M3 FULL'
    for down in (999,0,10,30,60,120):
        yield 'E07',str(down),dict(down=down),'StaticFallback LastRoute B5 M1 FULL'
    for mode,change in [('partition',dict(partition=10)),('recovery',dict(restore=20))]:
        yield 'E07',mode,dict(down=10,**change),'StaticFallback LastRoute B5 M1 FULL'
    for delta in (0,.25,.5,1,2):
        yield 'E08C',str(delta),dict(delay=5,loss=.3,delta=delta),'M3U'
    yield 'E08D','limited',dict(delay=5,loss=.3,budget=.25),'NoVar Learned HighestU FULL'
    for name,loss,delay,failure,budget in [('Normal',0,0,0,1),('Moderate',.3,5,.1,.5),('Severe',.7,15,.3,.25)]:
        yield 'E09',name,dict(loss=loss,delay=delay,failure=failure,budget=budget),'B3 M1 M2 M3 M1C M3C M3U FULL Fusion'
    for name,change in [('A',{}),('B',dict(layout='B')),('C',dict(layout='C')),('300',dict(people=300)),
                        ('two_exits',dict(blocked=2)),('three_fires',dict(fires=3)),('fast',dict(fast=True)),
                        ('spatial',dict(fault='spatial')),('burst',dict(burst=True)),('noise',dict(fault='noisy')),
                        ('low',dict(low=True))]:
        yield 'E10',name,dict(loss=.3,failure=.3,**change),'B3 M1 FULL'
    for name,n,loss,delay,failure,budget,fires,blocked,down,part in [
        ('Normal',100,0,0,0,1,1,0,999,999),('Moderate',150,.2,3,.1,.75,1,1,999,999),
        ('Severe',200,.5,10,.3,.25,2,1,0,999),('Extreme',300,.7,20,.5,.1,3,2,0,0)]:
        yield 'E12',name,dict(people=n,loss=loss,delay=delay,failure=failure,budget=budget,
                            fires=fires,blocked=blocked,down=down,partition=part),'B0 B1 B2 B3 B5 M1 M3 FULL Fusion'
    yield 'E12','Timeline',dict(timeline=True,down=10,partition=24),'B0 B2 B3 B5 M1 M3 FULL Fusion'


def tasks(stage):
    jobs = defaultdict(list)
    for exp,condition,cfg,methods in design():
        if stage=='pilot' and (exp,condition) not in [('E02','5'),('E03','0.5'),('E04','0.25'),
            ('E06','random-0.3'),('E07','10'),('E08C','1'),('E09','Moderate'),('E12','Timeline')]:
            continue
        for method in methods.split():
            clean = {k:v for k,v in cfg.items() if v!=dict(budget=1,people=200,fires=1,down=999,
                    partition=999,fault='random',delta=1).get(k,0)}
            if cfg.get('down')==0:
                clean['down'] = 0
            if 'delta' in cfg:
                clean['delta'] = cfg['delta']
            if not clean.get('failure'):
                clean.pop('fault',None)
            if not clean.get('loss'):
                clean.pop('burst',None)
            if method not in ('LastRoute','StaticFallback','B2'):
                clean.pop('restore',None)
            for seed in (range(40001,40011) if stage=='pilot' else range(50001,50031)):
                jobs[method,seed,json.dumps(clean,sort_keys=True)].append((exp,condition))
    return jobs


def trial(key):
    method,seed,config = key
    sim = Run(method,seed,json.loads(config))
    return key,sim.execute()


def sanity():
    for seed in range(30001,30004):
        for method in ('B3','M1','M2','M3','FULL','B2'):
            cfg = dict(loss=1,failure=.3,budget=.25,safe=True,down=0)
            sim = Run(method,seed,cfg)
            a = sim.execute()
            assert a['ecr']==1 and a['delivered_messages']==0 and a['hazard_exposure']==0
            assert a['sent_messages']<=sim.stats['possible']*.25
            assert not any(set(v)&sim.failed for v in sim.views.values())
            if method=='B2':
                assert not sim.sent
            b = Run(method,seed,cfg).execute()
            assert all(a[k]==b[k] for k in ('pet','timeline','agents','unsafe_routing'))
    print('sanity passed',flush=True)


def launch(stage):
    jobs = tasks(stage)
    path = DEST/f'{stage}.jsonl'
    run_jobs(jobs,path,trial)


def run_jobs(jobs,path,worker):
    completed = set()
    if path.exists():
        with path.open() as f:
            for line in f:
                completed.add(tuple(json.loads(line)[0]))
    todo = [key for key in jobs if key not in completed]
    random.Random(42).shuffle(todo)
    print(path.name,len(todo),flush=True)
    # Keep a bounded number of trials in flight and react to system-wide CPU load.
    cores = psutil.cpu_count() or 1
    maximum = max(1,int(.8*cores))
    target = min(4,maximum)
    pending = set()
    done = 0
    psutil.cpu_percent()
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=maximum) as pool,path.open('a') as f:
        while todo or pending:
            if perf_counter()-tick >= .5:
                usage = psutil.cpu_percent()
                tick = perf_counter()
                if usage >= 90:
                    target = 0
                elif usage > 84:
                    target = max(1,target-1)
                elif usage < 79:
                    target = min(maximum,target+1)
            while todo and len(pending)<target:
                pending.add(pool.submit(worker,todo.pop()))
            if not pending:
                time.sleep(.2)
                continue
            finished,pending = wait(pending,timeout=.25,return_when=FIRST_COMPLETED)
            for job in finished:
                print(json.dumps(job.result()),file=f,flush=True)
                done += 1
                if done%100==0:
                    print(done,target,flush=True)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    sanity()
    launch('pilot')
    launch('final')
