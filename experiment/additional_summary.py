from experiment.additional import OUT, METHODS
from experiment.protocol import DEST
import json
import pandas as pd
import numpy as np
from scipy.stats import ttest_1samp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = ['ecr','pet','hazard_exposure','unsafe_routing','transmitted_bytes']
PAIRS = [('M1','B3'),('M1C','M1'),('M1U','M1'),('Fusion','M1C'),('Fusion','M1U'),
         ('Fusion','M1'),('Fusion','FULL'),('Fusion','B3'),('Fusion4','Fusion'),('Fusion16','Fusion')]
rng = np.random.default_rng(121)
rows = []


def paired(group,data,pairs,metrics):
    for metric in metrics:
        table = data.pivot(index='seed',columns='model',values=metric)
        for a,b in pairs:
            delta = table[a]-table[b]
            assert delta.notna().all()
            bounds = np.quantile(rng.choice(delta.values,(5000,len(delta))).mean(1),[.025,.975])
            rows.append(dict(group=group,metric=metric,a=a,b=b,n=len(delta),delta=delta.mean(),
                             low=bounds[0],high=bounds[1],p=ttest_1samp(delta,0).pvalue if delta.std()>0 else 1))


def average(df,keys,metrics,path):
    table = df.groupby(keys)[metrics].agg(['mean','std'])
    table.columns = ['_'.join(c) for c in table.columns]
    table.to_csv(OUT/path)
    return table


def plot(data,cols,name,labels):
    fig,axes = plt.subplots(1,len(cols),figsize=(12,5),layout='constrained')
    for ax,col,title in zip(axes,cols,labels):
        values = data[col]
        colors = ['#008575' if i in ('Fusion','TwoStage','Listwise') else '#436280' for i in values.index]
        ax.barh(values.index,values.values,color=colors)
        ax.invert_yaxis()
        ax.set_title(title,fontsize=11)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/f'{name}.png',dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(OUT/'E13_final.csv.gz',keep_default_na=False)
    assert len(df)==158400 and df.groupby(['people','loss','budget','delay','policy']).seed.nunique().eq(100).all()
    df.policy = df.policy.replace({'None':'NoComm'})
    metrics = ['ecr','pet','het','detour','sent']
    average(df,['people','loss','budget','delay','policy'],metrics,'E13_conditions.csv')
    grouped = df.groupby(['seed','policy'])[metrics].mean().reset_index().rename(columns={'policy':'model'})
    summary = average(grouped,['model'],metrics,'E13_summary.csv')
    plot(summary.sort_values('ecr_mean',ascending=False),['ecr_mean','pet_mean','het_mean'],'E13',
         ['Completion rate','Capped time (s)','Exposure (s)'])
    paired('E13',grouped,[(a,b) for a in ['TwoStage','Listwise'] for b in ['Random','Event','Regression','Ranking','Full','NoComm']],
           ['ecr','pet','het'])
    for split in ['validation','test']:
        records = []
        with (OUT/f'ablation_{split}.jsonl').open() as stream:
            for line in stream:
                (condition,seed,model),results = json.loads(line)
                records.append(dict(condition=condition,seed=seed,model=model,**results))
        ab = pd.DataFrame(records)
        assert len(ab)==(60 if split=='validation' else 2400)
        assert not ab.duplicated(['condition','model','seed']).any()
        ab.to_csv(OUT/f'E14_{split}.csv',index=False)
        table = average(ab,['condition','model'],METRICS,f'E14_{split}_summary.csv')
        if split=='validation':
            print('Validation PET',ab.groupby('model').pet.mean())
            continue
        for name,part in ab.groupby('condition'):
            paired(name,part,PAIRS,METRICS)
            plot(table.loc[name].sort_values('ecr_mean',ascending=False),
                 ['ecr_mean','pet_mean','hazard_exposure_mean'],name,
                 ['Completion rate','Capped time (s)','Exposure (s)'])
    previous = pd.read_csv(DEST/'raw_results.csv')
    for name in ['Severe','Extreme']:
        paired('original_'+name,previous.query('experiment_id=="E12" and scenario_id==@name'),[('Fusion','M1')],METRICS)
    stats = pd.DataFrame(rows)
    for _,g in stats.groupby(['group','metric']):
        ranked = g.sort_values('p')
        stats.loc[ranked.index,'holm'] = np.minimum(1,np.maximum.accumulate(ranked.p.to_numpy()*np.arange(len(g),0,-1)))
    stats.to_csv(OUT/'paired.csv',index=False)
    print(table.loc['Extreme'].round(4).to_string())


if __name__=='__main__':
    main()
