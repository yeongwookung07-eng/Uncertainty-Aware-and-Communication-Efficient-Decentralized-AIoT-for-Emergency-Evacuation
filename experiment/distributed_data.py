from pathlib import Path
import random
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from environment.simulation import Simulation
from experiment.agents import distances, blocked_edges

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/generated/v2'
OUT = ROOT/'experiment/result/v2'
MODELS = ROOT/'model/v2'
INPUT = 'temperature smoke dtemp dsmoke age eta neighbor_temp neighbor_smoke available loss hazard_distance missing time max_temp max_smoke coverage observed_count'.split()
SPLITS = [('train',10000,1000),('validation',15000,200),('test',17000,300)]
CONDITIONS = ['normal','delayed','failure','rapid','no_fire','combined']


def context(sim, agent, node, eta):
    view = sim.views[agent]
    obs = view.get(node)
    dist = distances(node, sim.layout)
    nearby = [v for n,v in view.items() if n!=node and dist[n]<=6]
    hazard = [dist[n] for n,v in view.items() if v.risk>=.6]
    age = sim.time-obs.time if obs else -1
    local = sim.owner[node]==agent
    available = int(obs is not None and age <= (0 if local else sim.delay+2))
    return [obs.temperature if obs else -1, obs.smoke if obs else -1,
            obs.temperature_delta if obs else 0, obs.smoke_delta if obs else 0,
            age,eta,sum(v.temperature for v in nearby)/len(nearby) if nearby else -1,
            sum(v.smoke for v in nearby)/len(nearby) if nearby else -1,
            available,sim.loss,min(hazard,default=-1),int(obs is None),sim.time,
            max((v.temperature for v in view.values()),default=-1),
            max((v.smoke for v in view.values()),default=-1),len(nearby),len(view)]


def scenario(seed):
    rng = random.Random(seed)
    case = CONDITIONS[seed%6]
    layout = 'A'
    if seed>=17000 and seed%5==0:
        case, layout = 'unseen', rng.choice(['B','C'])
    delay = rng.choice([3,5,10,20,30]) if case in ('delayed','combined','unseen') else 0
    failure = rng.choice([.1,.3,.5]) if case in ('failure','combined','unseen') else 0
    loss = rng.choice([0,.3,.5,.7,.9,1]) if case in ('combined','unseen','delayed') else 0
    sim = Simulation(seed=seed,people=rng.randint(100,300),fires=rng.randint(1,3),
                     loss=loss,delay=delay,failure=failure,budget=rng.choice([.1,.25,1]) if loss else 1)
    sim.layout = layout
    for a,b in blocked_edges(layout):
        del sim.graph[a][b]
        del sim.graph[b][a]
    if case=='no_fire':
        sim.sources = []
        sim.heat = dict.fromkeys(sim.nodes,0.)
    if case=='unseen':
        sim.sources = ['J5','J6']
        sim.heat = {n:float(n in sim.sources) for n in sim.nodes}
    for _ in range(rng.randint(0,50)):
        sim.fire()
    history = {}
    records = []
    for second in range(1,91):
        sim.time = second
        if case=='rapid' and second==12:
            sim.heat['J5'] = sim.smoke['J5'] = 1.
        sim.fire()
        if case in ('rapid','unseen'):
            sim.fire()
        history[second] = {n:int(sim.heat[n]+sim.smoke[n]>=1.2) for n in sim.sensors}
        if second>60:
            continue
        sim.sense_and_send()
        for i in range(2):
            agent = f'J{rng.randrange(12)}'
            view = sim.views[agent]
            node = rng.choice(list(view) if i and view else sim.sensors)
            eta = rng.choice([1,3,5,10,15,20,30]) if i else max(1,distances(agent,layout)[node])
            records.append([seed,case,second,agent,node,view[node].slope if node in view else 0,
                            view[node].crowd if node in view else -1,*context(sim,agent,node,eta)])
        sim.move({})
    for row in records:
        eta = row[7+INPUT.index("eta")]
        row.append(history[row[2]+eta][row[4]])
    return records


if __name__=='__main__':
    DATA.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(6) as pool:
        for split,start,count in SPLITS:
            groups = pool.map(scenario,range(start,start+count),chunksize=10)
            frame = pd.DataFrame([r for group in groups for r in group],
                columns=['seed','case','second','agent','node','slope','crowd',*INPUT,'target'])
            frame.to_csv(DATA/f'{split}.csv.gz',index=False)
            print(split,len(frame),frame.target.mean(),flush=True)
