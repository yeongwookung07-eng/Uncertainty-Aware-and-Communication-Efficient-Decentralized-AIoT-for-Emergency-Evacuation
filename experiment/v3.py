"""E17–E23. Local message protection, model combinations and route controls."""
from experiment.protocol import Run, SIGNS, run_jobs
from experiment.additional import CONFIG
from experiment.distributed_data import ROOT, context
from experiment.paired_messages import message_inputs
from experiment.agents import distances, forecast
from environment.simulation import Reading, route
from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter
import numpy as np
import heapq
import random
import joblib

OUT = ROOT/'experiment/result/v3'
WEIGHTS = ROOT/'model/v3'
LONG = dict(people=300,loss=.5,delay=15,budget=.1,failure=0,blocked=1,fires=1,down=0,long=True)
SCENES = {**CONFIG,'Long':LONG,'Recovery':dict(CONFIG['Extreme'],recover=65,failure=0)}
for param,values in dict(loss=[0,.3,.5,.7,.9],budget=[.05,.1,.25,.5],failure=[.1,.3,.5]).items():
    for value in values:
        SCENES[f'{param}_{value}'] = dict(CONFIG['Severe'],**{param:value})
V3 = {'A':('M1','two',3),'B':('M1','list',3),'C':('M1','list',1),
      'D':('M3','list',0),'E':('M3','two',0),'F':('M1','two',1)}
NEIGHBORS = {d:[v for v in SIGNS if abs(int(v[1:])//4-int(d[1:])//4)+
              abs(int(v[1:])%4-int(d[1:])%4)==1] for d in SIGNS}


@lru_cache(None)
def load(name):
    return joblib.load(ROOT/name)


def accept(view,node,obs):
    old = view.get(node)
    if old and (old.time>obs.time or (old.time==obs.time and old.closed and not obs.closed)):
        return False
    view[node] = obs
    return True


def check_memory():
    view = {}
    for t,closed,expected in [(1,False,False),(3,True,True),(2,False,True),(4,False,False)]:
        accept(view,'E0',Reading(t,20,0,0,closed,0))
        assert view['E0'].closed==expected


class Trial(Run):
    def __init__(self,name,seed,cfg,ep=0,rule=0,u=None,weight=.25,policy=None):
        super().__init__('Fusion' if name in V3 else name,seed,cfg)
        self.name,self.ep,self.rule = name,ep,rule
        self.base,self.selector,self.uncertainty = V3.get(name,('M1','original',3))
        if policy:
            self.selector = policy
        if u is not None:
            self.uncertainty = u
        self.weight = weight
        self.known = {}
        self.first = {}
        self.attempts = Counter()
        self.confirmed = set()
        self.links = {}
        self.sign_memory = {}
        self.missed = set()

        self.rejected = Counter()
        self.rerouted = Counter()
        self.active = {}
        self.last_direction = {}
        self.loop_people = set()
        self.actions = Counter()
        self.endangers = {}
        self.alarm = {}
        self.closed_at = 0
        self.costs = Counter()

        if cfg.get('long'):
            self.closed_at = 18
            self.later = self.closed.copy()
            self.closed.clear()
            for n in self.nodes:
                for v in self.graph[n]:
                    self.graph[n][v] *= 3
            self.static = {n:route(self.graph,n,{},0,'B0') for n in self.nodes}
            self.last = self.static.copy()
            self.people = {i:f'R{4+i%4}' for i in self.people}

    def fire(self):
        if self.time==self.closed_at and self.closed_at:
            self.closed.update(self.later)
        super().fire()
        if self.time>=self.cfg.get('recover',999):
            self.partition = False
        for n in self.nodes:
            if self.danger(n):
                self.endangers.setdefault(n,self.time)

    def select(self,packets):
        if not packets or self.budget==1:
            return packets
        if self.selector=='original':
            return super().order_packets(packets)
        x = message_inputs(self,[p[2:] for p in packets],self.tab)
        stage,ranker,lists,cut = load('experiment/result/additional/two_stage.joblib')
        if self.selector=='two':
            score = stage.predict_proba(x)[:,1]
            mask = score>=cut
            if mask.sum()>1:
                z = x[mask]
                delta = z[:,None]-z[None,:]
                wins = ranker.predict_proba(delta.reshape(-1,z.shape[1]))[:,1]
                score[mask] = 1+wins.reshape(len(z),-1).mean(1)
        elif self.selector=='refresh':
            score = lists.predict(x)+x[:,1]*4
        elif self.selector=='list':
            score = lists.predict(x)
        else:
            score = load(f'model/v3/{self.selector}.joblib').predict(x)
        def key(i):
            obs = packets[i][4]
            return obs.closed,obs.risk>=.6,score[i],packets[i][1]
        return [packets[i] for i in sorted(range(len(x)),key=key,reverse=True)]

    def order_packets(self,packets):
        if self.selector=='original':
            return super().order_packets(packets)
        self.stats['possible'] += len(packets)
        self.stats['critical'] += sum(p[4].closed or p[4].risk>=.6 for p in packets)
        start = perf_counter()
        ordered = self.select(packets)
        self.stats['selection'] += perf_counter()-start
        return ordered

    def deliver(self,packets):
        if not self.ep:
            super().deliver(packets)
            return
        t = self.time
        quota = int(len(packets)*self.budget)
        self.costs['slots'] += quota
        # A closure version remains stable while the source repeats the same state.
        for d in SIGNS:
            for n,obs in self.views[d].items():
                if not n.startswith('E'):
                    continue
                key = d,n
                if obs.closed:
                    self.alarm.setdefault(key,obs)
                elif key in self.alarm and obs.time>self.alarm[key].time:
                    del self.alarm[key]
        queue = []
        for (src,n),obs in self.alarm.items():
            if src!=self.owner[n] and self.ep<5:
                continue
            for dst in NEIGHBORS[src]:
                link = src,dst,n,obs.time
                blocked = self.partition and (int(src[1:])%4<2)!=(int(dst[1:])%4<2)
                if self.ep>=6 and self.links.get(link,False) and not blocked:
                    self.attempts[link] = 0
                    self.confirmed.discard(link)
                    self.costs['sync'] += 1
                self.links[link] = blocked
                if link in self.confirmed or dst==self.owner[n]:
                    continue
                if self.attempts[link]<(3 if self.ep>=2 else 1):
                    if t-self.last_sent.get((link,n),-999)>self.delay:
                        queue.append((self.attempts[link],link,obs))
        selected = []
        special = set()
        for attempt,link,obs in sorted(queue)[:max(1,(quota+2)//3) if quota else 0]:
            src,dst,n,_ = link
            special.add((dst,n))
            self.last_sent[link,n] = t
            self.attempts[link] += 1
            self.costs['retry'] += attempt>0
            self.costs['relay'] += src!=self.owner[n]
            selected.append((src,dst,n,obs,link))
        # Ordinary samples still use the original closure-first priority.
        for _,_,d,n,obs in packets:
            if len(selected)>=quota:
                break
            if (d,n) not in special:
                selected.append((self.owner[n],d,n,obs,None))
        assert len(selected)<=quota
        rng = random.Random(self.seed*1000+t)
        draws = {(d,n):rng.random() for _,_,d,n,_ in sorted(packets,key=lambda p:p[2:4])}
        for src,d,n,obs,link in selected:
            self.sent += 1
            self.last_sent[d,n] = t
            draw = draws[d,n] if src==self.owner[n] and (d,n) in draws else rng.random()
            if draw>=self.loss:
                self.pending[t+self.delay].append((src,d,n,obs,link))
        for src,d,n,obs,link in self.pending.pop(t,[]):
            if self.partition and (int(src[1:])%4<2)!=(int(d[1:])%4<2):
                continue
            self.received += 1
            self.stats['urgent'] += obs.closed or obs.risk>=.6
            if link and self.ep>=3:
                self.confirmed.add(link)
            self.ack[d,n] = max(obs.time,self.ack.get((d,n),0))
            if self.ep>=4:
                accept(self.views[d],n,obs)
            else:
                self.views[d][n] = obs

    def guidance(self):
        for d in SIGNS:
            for n in self.closed:
                obs = self.views[d].get(n)
                if obs and obs.closed:
                    self.first.setdefault((d,n),self.time-self.closed_at)
            if self.rule in (2,5):
                for n,obs in self.sign_memory.get(d,{}).items():
                    accept(self.views[d],n,obs)
        if self.name not in V3:
            return super().guidance()
        pairs = [(d,n) for d in SIGNS for n in self.sensors]
        x = np.array([context(self,d,n,max(1,distances(d)[n])*(3 if self.cfg.get('long') else 1))
                      for d,n in pairs],dtype='float32')
        if self.base=='M3' or self.uncertainty in (3,4,5):
            votes = self.tab.votes(x)
            mean = votes.mean(1)
            var = 4*votes.var(1)
        p = mean if self.base=='M3' else self.risk.predict_proba(x)[:,1]
        conf = 2*np.minimum(p,1-p)
        if self.uncertainty==2:
            q = p.clip(1e-10,1-1e-10)
            u = -q*np.log2(q)-(1-q)*np.log2(1-q)
        elif self.uncertainty==3:
            u = var
        elif self.uncertainty==4:
            u = abs(p-mean)
        elif self.uncertainty==5:
            u = (var+conf)/2
        else:
            u = conf if self.uncertainty else np.zeros_like(p)
        views = defaultdict(dict)
        for (d,n),prob,extra in zip(pairs,p,u):
            views[d][n] = forecast(self.views[d].get(n),float(prob),float(extra)*self.weight)
        return {n:route(self.graph,n,views[self.owner[n]],self.time,'B3') for n in self.nodes if n[0] in 'JC'}

    def move(self,directions):
        t = self.time
        waiting = set(self.people).difference(self.transit)
        if self.rule in (1,3,4,5):
            start = perf_counter()
            groups = defaultdict(list)
            for i in sorted(waiting):
                groups[self.people[i]].append(i)
            for n,group in groups.items():
                if n not in directions:
                    continue
                d = directions[n]
                view = self.views[self.owner[n]]
                recent = Counter()
                for i in group:
                    h = self.history[i]
                    if self.rule in (1,5):
                        recent.update(h[-3:-1])
                    if self.rule in (3,5) and n in h[-6:-1]:
                        index = len(h)-2-h[-6:-1][::-1].index(n)
                        recent[h[index+1]] += 2
                old,when = self.active.get(n,(d,t))
                if self.rule in (4,5) and old!=d and t-when<3 and old!=n:
                    obs = view.get(old)
                    if not obs or (not obs.closed and obs.risk<.6):
                        d = old
                if recent[d]:
                    graph = self.graph.copy()
                    graph[n] = {v:length+min(50,25*recent[v]/len(group))
                                for v,length in self.graph[n].items()}
                    alt = route(graph,n,view,t,'B3')
                    obs = view.get(alt)
                    if alt!=n and (not obs or obs.risk<.6):
                        d = alt
                self.active[n] = d,when if old==d else t
                directions[n] = d
            self.timings[-1] += (perf_counter()-start)*1000
        for person,(end,n) in self.transit.items():
            if end==t and n not in self.closed and n in self.history[person][-3:-1]:
                self.loop_people.add(person)
        result = super().move(directions)
        for i in waiting:
            n = self.people[i]
            d = directions[n]
            prev = self.last_direction.get(i)
            if prev:
                self.rerouted[i] += prev[1]==n and prev[2]!=d
            repeat = prev==(t-1,n,d)
            self.last_direction[i] = t,n,d
            if d==n:
                continue
            if d in self.closed:
                self.rejected[i] += 1
                agent = self.owner[n]
                obs = self.views[agent].get(d)
                if not obs or not obs.closed:
                    self.missed.add(i)
                if self.rule in (2,5):
                    # A rejected physical crossing provides local evidence one tick later.
                    self.sign_memory.setdefault(agent,{})[d] = Reading(t,20,0,0,True,0)
        return result

    def execute(self):
        row = super().execute()
        for _ in range(30):
            self.time += 1
            self.fire()
        counts = Counter()
        for (t,n,d,pace,repeat),count in self.actions.items():
            danger = self.endangers.get(d,999)<=t+round(self.graph[n][d]*pace)
            counts['repeat'] += count*(danger and repeat)
            if self.alternative(t,n,d,pace):
                counts['possible'] += count
                counts['avoidable'] += count*danger
                counts['avoidable_repeat'] += count*(danger and repeat)
        times = list(self.first.values())
        row.update(cdr=len(times)/(12*len(self.closed)) if self.closed else None,
                   awareness=np.mean(times) if times else None,p95=np.percentile(times,95) if times else None,
                   maximum=max(times,default=None),missing=len(self.missed),loop_people=len(self.loop_people),
                   changes=sum(self.rerouted.values())/self.total,revisits=sum(max(0,x-1) for x in self.rejected.values()),
                   repeat=counts['repeat'],
                   avoidable_repeat=counts['avoidable_repeat'],avoidable=counts['avoidable']/max(1,counts['possible']),
                   retry=self.costs['retry'],relayed=self.costs['relay'],sync=self.costs['sync'])
        row.pop('timeline')
        row.pop('agents')
        return row

    def alternative(self,t,n,d,pace):
        todo = [(t,n)]
        seen = set()
        while todo:
            arrival,v = heapq.heappop(todo)
            if v in seen:
                continue
            seen.add(v)
            if v.startswith('E'):
                return True
            for nxt,length in self.graph[v].items():
                if nxt in seen or (v==n and nxt==d):
                    continue
                at = arrival+round(length*pace)
                if at<=300 and at<self.endangers.get(nxt,999) and not (nxt in self.closed and at>=self.closed_at):
                    heapq.heappush(todo,(at,nxt))
        return False


def trial(key):
    env,seed,model,ep,rule,u,w,policy = key
    return key,Trial(model,seed,SCENES[env],ep,rule,u,w,policy).execute()


def protection():
    check_memory()
    for name,count,start in [('pilot',10,101001),('test',100,102001)]:
        jobs = [(env,seed,'Fusion',ep,0,None,.25,None) for env in ['Severe','Extreme','Long']
                for seed in range(start,start+count) for ep in range(7)]
        run_jobs(jobs,OUT/f'E17_{name}.jsonl',trial)


if __name__=='__main__':
    protection()
