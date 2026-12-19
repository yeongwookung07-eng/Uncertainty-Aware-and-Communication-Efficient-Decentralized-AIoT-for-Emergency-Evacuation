import joblib
import numpy as np
from environment.simulation import route
from experiment.agents import distances, forecast
from experiment.distributed_data import MODELS, context
from experiment.paired_messages import LocalSimulation, message_inputs
from experiment.train_distributed import TabPredictor


class Cooperative(LocalSimulation):
    def __init__(self, **scenario):
        super().__init__(**scenario)
        self.risk = joblib.load(MODELS/'risk.joblib')
        self.tab = TabPredictor(8)
        self.value = joblib.load(MODELS/'value.joblib')
        self.ranker = joblib.load(MODELS/'ranker.joblib')
        self.signs = {}

    def order_packets(self,packets):
        if not packets:
            return []
        x = message_inputs(self,[p[2:] for p in packets],self.tab)
        values = self.value.predict(x)
        differences = x[:,None,:]-x[None,:,:]
        wins = self.ranker.predict_proba(differences.reshape(-1,x.shape[1]))[:,1]
        priority = wins.reshape(len(x),len(x)).mean(1)
        def key(i):
            obs = packets[i][4]
            return obs.closed, obs.risk>=.6, priority[i], values[i], packets[i][1]
        return [packets[i] for i in sorted(range(len(x)),key=key,reverse=True)]

    def guidance(self):
        pairs = [(f'J{i}',n) for i in range(12) for n in self.sensors]
        x = np.array([context(self,d,n,max(1,distances(d)[n])) for d,n in pairs],dtype='float32')
        risk = self.risk.predict_proba(x)[:,1]
        deviation = self.tab.votes(x).std(1)
        views = {f'J{i}':{} for i in range(12)}
        for (d,n),p,u in zip(pairs,risk,deviation):
            views[d][n] = forecast(self.views[d].get(n),p,u)
        directions = {n:route(self.graph,n,views[self.owner[n]],self.time,'B3')
                      for n in self.nodes if n[0] in 'JC'}
        self.signs = {n:v for n,v in directions.items() if n.startswith('J')}
        return directions
