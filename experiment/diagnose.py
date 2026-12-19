from experiment.additional import OUT, CONFIG
from experiment.protocol import Run, DEST, SIGNS
from experiment.agents import distances
from experiment.distributed_data import context
from collections import Counter, defaultdict
from functools import lru_cache
from copy import copy
import heapq
import pandas as pd
import numpy as np


class Inspect(Run):
    def __init__(self,method,seed,config):
        super().__init__(method,seed,config)
        self.first_message = None
        self.actions = []
        self.visits = Counter()
        self.evidence = defaultdict(Counter)
        self.missed_exit = Counter()
        self.actual = {}
        self.closure = {}
        self.total_remote = Counter()

    def fire(self):
        super().fire()
        self.actual[self.time] = {n for n in self.nodes if self.danger(n)}
        self.closure[self.time] = self.closed.copy()

    def deliver(self,packets):
        before = self.received
        super().deliver(packets)
        if self.received>before and self.first_message is None:
            self.first_message = self.time
        for d,view in self.views.items():
            self.total_remote[d] += sum(obs.time+self.delay==self.time and self.owner[n]!=d for n,obs in view.items())

    def move(self,directions):
        waiting = set(self.people).difference(self.transit)
        result = super().move(directions)
        pairs = {(self.people[i],directions[self.people[i]]) for i in waiting if self.people[i][0] in 'JC'}
        predicted = {}
        if self.method=='Fusion' and pairs:
            keys = sorted(pairs)
            values = [context(self,self.owner[n],d,max(1,distances(self.owner[n])[d])) for n,d in keys]
            predicted = dict(zip(keys,self.risk.predict_proba(np.array(values,dtype='float32'))[:,1]))
        for person in waiting:
            node = self.people[person]
            dest = directions[node]
            obs = self.views[self.owner[node]].get(dest)
            if dest in self.closed and (obs is None or not obs.closed):
                self.missed_exit[person] += 1
            if dest.startswith('E') and dest not in self.closed and person not in self.transit:
                self.evidence[person]['capacity'] += 1
            if dest in self.history[person][-3:-1] and person in self.transit:
                self.evidence[person]['loop'] += 1
            if dest!=node:
                self.actions.append((self.time,person,node,dest,self.pace[person],person in self.transit,predicted.get((node,dest))))
        return result

    def diagnose(self):
        # Evaluate alternatives offline. Only other first hops, no return through origin.
        last = len(self.timeline)
        for _ in range(35):
            self.time += 1
            self.fire()
        @lru_cache(None)
        def feasible(t,node,dest,pace):
            heap = [(t+round(sec*pace),n) for n,sec in self.graph[node].items() if n!=dest]
            heapq.heapify(heap)
            visited = {node}
            while heap:
                arrival,n = heapq.heappop(heap)
                if arrival>300 or n in visited or n in self.actual[arrival] or n in self.closure[arrival]:
                    continue
                if n.startswith('E'):
                    return True
                visited.add(n)
                for nxt,sec in self.graph[n].items():
                    if nxt not in visited:
                        heapq.heappush(heap,(arrival+round(sec*pace),nxt))
            return False
        numbers = Counter()
        prev = {}
        for t,i,n,d,pace,moved,prob in self.actions:
            unsafe = d in self.actual[t+round(self.graph[n][d]*pace)]
            alternative = feasible(t,n,d,pace)
            repeated = prev.get(i)==(t-1,n,d)
            prev[i] = t,n,d
            if prob is not None and prob<.5 and unsafe:
                self.evidence[i]['false_negative'] += 1
            numbers['decisions'] += 1
            numbers['unsafe'] += unsafe
            numbers['unsafe_repeat'] += unsafe and repeated
            numbers['repeat'] += repeated
            numbers['unsafe_no_alternative'] += unsafe and not alternative
            numbers['with_alternative'] += alternative
            numbers['unsafe_with_alternative'] += unsafe and alternative
            numbers['already_unsafe'] += n in self.actual[t]
            numbers['escape'] += n in self.actual[t] and not unsafe
            numbers['moves'] += moved
            numbers['unsafe_moves'] += moved and unsafe
            numbers['unsafe_blocked'] += unsafe and d in self.closure[t]
        feasible.cache_clear()
        reasons = []
        for i,n in self.people.items():
            flags = self.evidence[i]
            reasons.append(dict(seed=self.seed,person=i,node=n,closed_unknown=self.missed_exit[i],
                                loop=flags['loop'],capacity=flags['capacity'],false_negative=flags['false_negative'],
                                no_safe_exit=all(e in self.closed or e in self.actual[last] for e in ['E0','E1','E2','E3'])))
        return numbers,reasons


def main():
    raw = pd.read_csv(DEST/'raw_results.csv')
    diagnostics,reason_rows,timing,checks = [],[],[],[]
    for seed in range(50001,50031):
        for name,method,cfg in [('Extreme','Fusion',CONFIG['Extreme']),('Delay30','M3',dict(delay=30))]:
            sim = Inspect(method,seed,cfg)
            row = sim.execute()
            ref = raw[(raw.seed==seed)&(raw.experiment_id==('E12' if name=='Extreme' else 'E02'))&
                      (raw.scenario_id==('Extreme' if name=='Extreme' else '30'))&(raw.model==method)].iloc[0]
            for key in ['unsafe_routing','pet','ecr','delivered_messages']:
                assert abs(ref[key]-row[key])<1e-8
            timing.append(dict(seed=seed,condition=name,model=method,fire=0,evacuation=1,network=0,
                               closure=0 if name=='Extreme' else None,first=sim.first_message,
                               t50=next((t for t,(n,_) in enumerate(row['timeline'],1) if n>=sim.total*.5),None),
                               t90=next((t for t,(n,_) in enumerate(row['timeline'],1) if n>=sim.total*.9),None),
                               decisions_per_agent=row['steps'],messages_per_agent=sim.received/12,
                               before_first=row['timeline'][sim.first_message-2][0]/sim.total if sim.first_message else row['ecr'],
                               **sim.total_remote))
            if name=='Extreme':
                numbers,reasons = sim.diagnose()
                assert abs(numbers['unsafe']/numbers['decisions']-row['unsafe_routing'])<1e-8
                diagnostics.append(dict(seed=seed,**numbers,unresolved=sim.stats['unresolved']))
                reason_rows.extend(reasons)
        for scenario in ['Normal','Moderate','Severe','Extreme']:
            a,b = [Inspect(method,seed,CONFIG[scenario]) for method in ['B0','B1']]
            r,s = a.execute(),b.execute()
            checks.append(dict(scenario=scenario,seed=seed,same_arrivals=r['timeline']==s['timeline'],
                               changed_histories=sum(a.history[i]!=b.history[i] for i in a.history),
                               blocked=len(a.closed),loops_static=r['loops'],loops_shortest=s['loops']))
    for fname,rows in [('timing',timing),('urr',diagnostics),('incomplete',reason_rows),('B0_B1',checks)]:
        pd.DataFrame(rows).to_csv(OUT/f'{fname}.csv',index=False)


if __name__=='__main__':
    main()
