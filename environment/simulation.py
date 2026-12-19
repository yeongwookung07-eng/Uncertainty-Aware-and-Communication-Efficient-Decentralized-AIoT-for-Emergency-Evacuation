"""AEGIS Part 1. One tick is one second. All hazard units are synthetic."""
import heapq
import random
from collections import Counter, defaultdict
from dataclasses import dataclass


def building():
    graph = defaultdict(dict)

    def link(a, b, seconds):
        graph[a][b] = graph[b][a] = seconds

    for i in range(12):
        link(f'R{i}', f'J{i}', 2)
        if i % 4 < 3:
            link(f'J{i}', f'J{i+1}', 3)
        if i < 8:
            link(f'J{i}', f'C{i}', 2)
            link(f'C{i}', f'J{i+4}', 2)
    for i, corner in enumerate((0, 3, 8, 11)):
        link(f'J{corner}', f'E{i}', 2)
    return dict(graph)


@dataclass(frozen=True)
class Reading:
    time: int
    temperature: float
    smoke: float
    crowd: int
    closed: bool
    slope: float
    temperature_delta: float = 0.
    smoke_delta: float = 0.

    @property
    def risk(self):
        return (self.smoke + (self.temperature - 20) / 80) / 2


def route(graph, start, observations, now, policy):
    queue = [(0, 0, start, start)]
    visited = set()
    while queue:
        cost, eta, node, first = heapq.heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        if node.startswith('E'):
            return first
        for dest, duration in graph[node].items():
            reading = observations.get(dest)
            penalty = 0
            if reading:
                if reading.closed:
                    continue
                risk = reading.risk
                if policy == 'B5':
                    risk += reading.slope * (now - reading.time + eta + duration)
                penalty = 12 * min(1, max(0, risk)) + .12 * reading.crowd
            heapq.heappush(queue, (cost + duration + penalty, eta + duration,
                                   dest, dest if node == start else first))
    return start


class Simulation:
    def __init__(self, policy='B3', seed=1, people=150, loss=.3, delay=3,
                 budget=1., failure=.1, server_down=False, fires=1, outage=None):
        if policy not in {f'B{i}' for i in range(6)}:
            raise ValueError('Unknown baseline')
        if not all(0 <= x <= 1 for x in (loss, budget, failure)) or delay < 0 or people < 1 or not 1 <= fires <= 3:
            raise ValueError('Invalid scenario parameters')
        self.graph = building()
        self.policy, self.loss, self.delay = policy, loss, delay
        self.budget, self.server_down, self.outage = budget, server_down, outage
        self.nodes = list(self.graph)
        rng = random.Random(seed)
        self.noise = random.Random(seed + 1)
        self.radio = random.Random(seed + 2)
        self.sources = rng.sample([f'C{i}' for i in range(8)], fires)
        self.heat = dict.fromkeys(self.nodes, 0.)
        self.smoke = self.heat.copy()
        for n in self.sources:
            self.heat[n] = .7
        self.people = {i: f'R{rng.randrange(12)}' for i in range(people)}
        self.pace = [rng.choice((1., 1., 1.5)) for _ in self.people]
        self.transit = {}
        self.sensors = [n for n in self.nodes if n[0] != 'R'] + [f'R{i}' for i in range(6)]
        self.failed = set(rng.sample(self.sensors, round(failure * len(self.sensors))))
        self.owner = {n: n if n[0]=='J' else next(iter(self.graph[n])) for n in self.nodes}
        self.views = defaultdict(dict)
        self.previous = {}
        self.last_measurement = {}
        self.last_sent = {}
        self.pending = defaultdict(list)
        self.closed = set()
        self.static = {n: route(self.graph, n, {}, 0, 'B0') for n in self.nodes}
        self.time = self.sent = self.received = self.exposure = self.evacuated = 0

    def fire(self):
        old = self.heat.copy()
        smoke = self.smoke.copy()
        for n, neighbors in self.graph.items():
            self.heat[n] = min(1., old[n] + .008*(n in self.sources)
                               + .035*max(0., max(old[v] for v in neighbors)-old[n]))
            self.smoke[n] = min(1., smoke[n] + .02*old[n]
                                + .08*max(0., max(smoke[v] for v in neighbors)-smoke[n]))

    def sense_and_send(self):
        crowd = Counter(self.people.values())
        packets = []
        central = self.policy == 'B2'
        for n in self.sensors:
            if n in self.failed:
                continue
            temp = max(20., 20 + 80*self.heat[n] + self.noise.gauss(0, 1))
            smoke = min(1., max(0., self.smoke[n] + self.noise.gauss(0, .015)))
            risk = (smoke + (temp-20)/80)/2
            change = risk - self.previous.get(n, risk)
            self.previous[n] = risk
            old_temp, old_smoke = self.last_measurement.get(n, (temp, smoke))
            self.last_measurement[n] = temp, smoke
            obs = Reading(self.time, temp, smoke, crowd[n], n in self.closed, change,
                          temp-old_temp, smoke-old_smoke)
            owner = self.owner[n]
            self.views[owner][n] = obs
            index = int(owner[1:])
            recipients = ['server'] if central else [
                f'J{i}' for i in range(12)
                if abs(i//4-index//4)+abs(i%4-index%4)==1]
            for dest in recipients:
                priority = (obs.closed, risk > .6, abs(change), crowd[n])
                packets.append((priority, self.radio.random(), dest, n, obs))
        if self.policy in ('B0','B1') or (central and self.server_down):
            return
        packets = self.order_packets(packets)
        self.deliver(packets)

    def order_packets(self, packets):
        packets.sort(key=lambda p: (p[0], p[1]) if self.policy=='B4' else p[1], reverse=True)
        return packets

    def deliver(self, packets):
        for _, _, dest, n, obs in packets[:int(len(packets)*self.budget)]:
            self.sent += 1
            self.last_sent[dest,n] = self.time
            if self.radio.random() >= self.loss and not (
                    self.outage and self.outage[0] <= self.time < self.outage[1]):
                self.pending[self.time+self.delay].append((dest,n,obs))
        for dest,n,obs in self.pending.pop(self.time, []):
            if self.outage and self.outage[0] <= self.time < self.outage[1]:
                continue
            self.views[dest][n] = obs
            self.received += 1

    def step(self):
        self.time += 1
        self.fire()
        self.sense_and_send()
        return self.move(self.guidance())

    def guidance(self):
        return {}

    def move(self, directions):
        usage = Counter()
        for person, node in list(self.people.items()):
            self.exposure += (self.heat[node]+self.smoke[node])/2 >= .6
            if person in self.transit:
                arrival, dest = self.transit[person]
                if arrival <= self.time:
                    del self.transit[person]
                    if dest not in self.closed:
                        self.people[person] = dest
                        if dest.startswith('E'):
                            del self.people[person]
                            self.evacuated += 1
                continue
            if node not in directions:
                view = self.views['server' if self.policy=='B2' else self.owner[node]]
                if self.policy=='B0':
                    directions[node] = self.static[node]
                else:
                    if self.policy=='B1':
                        view = {v: Reading(self.time,20,0,0,True,0)
                                for v in self.graph[node] if v in self.closed}
                    directions[node] = route(self.graph,node,view,self.time,self.policy)
            dest = directions[node]
            edge = tuple(sorted((node,dest)))
            capacity = 2 if dest.startswith('E') else 4
            if dest != node and dest not in self.closed and usage[edge] < capacity:
                usage[edge] += 1
                self.transit[person] = (self.time + round(self.graph[node][dest]*self.pace[person]), dest)
        return dict(second=self.time, evacuated=self.evacuated, remaining=len(self.people),
                    exposure_person_seconds=self.exposure, sent=self.sent, delivered=self.received)
