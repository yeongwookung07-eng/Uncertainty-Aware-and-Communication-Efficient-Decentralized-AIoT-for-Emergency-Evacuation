from experiment.protocol import DEST, tasks, design
from experiment.distributed_data import MODELS
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp


def load(stage):
    mapping = tasks(stage)
    outputs,agents,events = [],[],[]
    observed = set()
    with (DEST/f'{stage}.jsonl').open() as f:
        for line in f:
            key,result = json.loads(line)
            key = tuple(key)
            assert key not in observed and key in mapping
            observed.add(key)
            method,seed,config = key
            cfg = json.loads(config)
            trace = result.pop('timeline')
            downtime = result.pop('agents')
            assert result['evacuated']+result['incomplete']==cfg.get('people',200)
            assert result['delivered_messages']<=result['sent_messages']
            if cfg.get('loss')==1:
                assert result['delivered_messages']==0
            for exp,name in mapping[key]:
                ids = dict(experiment_id=exp,scenario_id=name,model=method,seed=seed)
                outputs.append(dict(**ids,map=cfg.get('layout','A'),num_people=cfg.get('people',200),
                    num_sensors=30,num_agents=12,packet_loss=cfg.get('loss',0),delay=cfg.get('delay',0),
                    budget=cfg.get('budget',1),sensor_failure=cfg.get('failure',0),fire_sources=cfg.get('fires',1),
                    blocked_exits=cfg.get('blocked',0),server_failure_time=cfg.get('down'),**result))
                if stage=='final':
                    agents.extend([(*ids.values(),i,1-n/len(trace)) for i,n in enumerate(downtime)])
                    events.extend([(*ids.values(),i,*point) for i,point in enumerate(trace,1)])
    assert observed==set(mapping)
    df = pd.DataFrame(outputs).sort_values(['experiment_id','scenario_id','model','seed'])
    if stage=='final':
        keys = ['experiment_id','scenario_id','model','seed']
        pd.DataFrame(agents,columns=keys+['agent','availability']).to_csv(DEST/'agent_metrics.csv',index=False)
        pd.DataFrame(events,columns=keys+['second','evacuated','sent']).to_csv(DEST/'event_logs.csv.gz',index=False)
    return df


def aggregate(frame):
    keys = ['experiment_id','scenario_id','model']
    assert frame.groupby(keys).size().eq(30).all()
    metrics = list(frame.columns[frame.columns.get_loc('evacuated'):])
    stats = frame.melt(id_vars=keys+['seed'],value_vars=metrics).groupby(keys+['variable']).value.agg(['count','mean','std'])
    stats.to_csv(DEST/'summary.csv')
    margin = t.ppf(.975,stats['count']-1)*stats['std']/np.sqrt(stats['count'])
    stats.assign(lower=stats['mean']-margin,upper=stats['mean']+margin).to_csv(DEST/'confidence_intervals.csv')
    for file,columns in [('communication_metrics','sent_messages delivered_messages transmitted_bytes overhead delivery critical saving aoi aoi95 selection_ms'),
                         ('runtime_metrics','runtime memory_mb inference_ms p95_ms deadline_miss_rate'),
                         ('prediction_metrics','prediction_error ece fnr missing_accuracy uncertainty')]:
        frame[keys+['seed']+columns.split()].to_csv(DEST/f'{file}.csv',index=False)
    rng = np.random.default_rng(92)
    results = []
    for (exp,name),part in frame.groupby(keys[:2]):
        methods = set(part.model)
        ref = next(n for n in ['B3','RR','StaticFallback','NoVar','M3U'] if n in methods)
        pairs = [(n,ref) for n in sorted(methods-{ref})]
        if exp=='E09':
            pairs.extend([('M3','M1'),('M1C','M1'),('M3C','M3'),('M3U','M3'),('FULL','M3C'),('FULL','M3U')])
        for metric in ['ecr','pet','hazard_exposure','unsafe_routing','transmitted_bytes','availability','critical','prediction_error']:
            table = part.pivot(index='seed',columns='model',values=metric)
            for name1,name2 in pairs:
                diff = (table[name1]-table[name2]).dropna().to_numpy()
                if len(diff)<2:
                    continue
                low,high = np.quantile(rng.choice(diff,(3000,len(diff))).mean(1),[.025,.975])
                sd = diff.std(ddof=1)
                prob = ttest_1samp(diff,0).pvalue if sd else (1 if diff.mean()==0 else 0)
                results.append(dict(experiment_id=exp,scenario_id=name,metric=metric,model=name1,
                                    baseline=name2,n=len(diff),delta=diff.mean(),lower=low,upper=high,
                                    effect=diff.mean()/sd if sd else None,p=prob))
    comp = pd.DataFrame(results)
    for _,g in comp.groupby(['experiment_id','metric']):
        ordered = g.sort_values('p')
        comp.loc[ordered.index,'holm'] = np.minimum(1,np.maximum.accumulate(ordered.p.values*np.arange(len(g),0,-1)))
    comp.to_csv(DEST/'paired.csv',index=False)


if __name__=='__main__':
    pilot = load('pilot')
    pilot.to_csv(DEST/'pilot.csv',index=False)
    final = load('final')
    final.to_csv(DEST/'raw_results.csv',index=False)
    final[['seed']].drop_duplicates().to_csv(DEST/'seeds.csv',index=False)
    aggregate(final)
    configs = dict(limit=300,sensor_period=1,decision_period=1,default_people=200,default_fires=1,
                   data_bytes=32,ack_bytes=8,design=list(design()))
    (DEST/'experiment_config.yaml').write_text(json.dumps(configs,indent=2))
    weights = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in MODELS.iterdir() if p.is_file()}
    (DEST/'model_config.yaml').write_text(json.dumps(dict(sha256=weights,tabm_k=8,blocks=2,width=32,
              risk_trees=100,rank_trees=50,regression_trees=2,uncertainty_weight=1),indent=2))
    print(len(final),len(pilot))
