from collections import defaultdict
from functools import lru_cache
import heapq
import joblib
import numpy as np
from environment.simulation import Simulation, Reading, building, route
from experiment.risk import MODEL, features, predict, tabm_risk


def blocked_edges(layout):
    return {'A': [], 'B': [('J1','J2'),('J9','J10')],
            'C': [('J4','J5'),('J6','J7')]}[layout]


@lru_cache(None)
def distances(start, layout="A"):
    graph = building()
    for a,b in blocked_edges(layout):
        del graph[a][b]
        del graph[b][a]
    queue = [(0, start)]
    result = {}
    while queue:
        cost, node = heapq.heappop(queue)
        if node in result:
            continue
        result[node] = cost
        for neighbor, duration in graph[node].items():
            heapq.heappush(queue, (cost+duration, neighbor))
    return result


def vector(sim, dest, node, obs):
    eta = max(1, distances(dest, getattr(sim, "layout", "A"))[node])
    if obs is None:
        return [np.nan, np.nan, np.nan, np.nan, sim.loss, np.nan, eta]
    return [obs.temperature, obs.smoke, obs.slope, sim.time-obs.time,
            sim.loss, obs.crowd, eta]


def message(sim, dest, node, obs, probability, uncertainty):
    return [probability, uncertainty, obs.risk, obs.slope, obs.crowd, int(obs.closed),
            distances(dest, getattr(sim, "layout", "A"))[node], int(node.startswith('E')), sim.loss, sim.delay]


def forecast(obs, probability, uncertainty):
    # Convert the predicted cost back to the interface consumed by Dijkstra.
    score = min(1., probability + uncertainty)
    return Reading(0, 20+80*score, score, obs.crowd if obs else 0,
                   bool(obs and obs.closed), 0)


class Agents(Simulation):
    layout = "A"

    def __init__(self, predictor='risk', value_predictor='boosting', **scenario):
        super().__init__(policy='B3', **scenario)
        if value_predictor == 'tabm':
            from experiment.train_tabm_value import TabMValue
            self.value = TabMValue()
        else:
            self.value = joblib.load(MODEL / 'value.joblib')
        self.predictor = predictor
        if predictor == 'tabm':
            import torch
            from experiment.risk import tabular
            state, self.mean, self.scale = torch.load(MODEL / 'tabm.pt', weights_only=True)
            self.net = tabular()
            self.net.load_state_dict(state)
            self.net.eval()
        else:
            self.models = joblib.load(MODEL / 'risk.joblib')
        self.signs = {}

    def predict_tabm(self, rows):
        import torch
        with torch.no_grad():
            inputs = (torch.from_numpy(features(rows))-self.mean)/self.scale
            votes = self.net(inputs).sigmoid().squeeze(-1).numpy()
        return tabm_risk(votes)

    def estimate(self, rows):
        if self.predictor == 'tabm':
            result = self.predict_tabm(rows)
            # The routing cost and trained message regressor use probability units.
            return result.mean_risk, np.sqrt(result.prediction_variance)
        return predict(self.models, features(rows))

    def order_packets(self, packets):
        if not packets:
            return []
        candidates = [p[2:] for p in packets]
        probs, std = self.estimate([
            [obs.temperature, obs.smoke, obs.slope, self.delay, self.loss,
             obs.crowd, max(1, distances(dest, self.layout)[node])]
            for dest,node,obs in candidates
        ])
        scores = self.value.predict([message(self,*args,p,u)
                                     for args,p,u in zip(candidates,probs,std)])
        def priority(i):
            obs = candidates[i][-1]
            return (obs.closed, obs.risk >= .6, scores[i], packets[i][1])
        return [packets[i] for i in sorted(range(len(scores)), key=priority, reverse=True)]

    def guidance(self):
        pairs = [(f'J{i}', n) for i in range(12) for n in self.sensors]
        rows = [vector(self,d,n,self.views[d].get(n)) for d,n in pairs]
        probs, std = self.estimate(rows)
        estimates = defaultdict(dict)
        for (dest,node),p,u in zip(pairs,probs,std):
            estimates[dest][node] = forecast(self.views[dest].get(node),p,u)
        self.signs = {d: route(self.graph,d,view,self.time,'B3') for d,view in estimates.items()}
        directions = self.signs.copy()
        for n in self.nodes:
            if n.startswith('C'):
                directions[n] = route(self.graph,n,estimates[self.owner[n]],self.time,'B3')
        return directions
