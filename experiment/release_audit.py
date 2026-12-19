from experiment.check_final import D,OUT,frame,Counter,json,pd
import numpy as np
from scipy.stats import t,ttest_1samp
from pathlib import Path
P=OUT.parent/'protocol'
def main():
    d=frame('E23')
    assert len(d)==4000 and d.groupby(['env','model']).seed.nunique().eq(100).all()
    assert set(d.seed)==set(range(150001,150101))
    assert (d.transmitted_bytes==32*d.sent_messages+8*d.delivered_messages).all()
    seeds=set(d.seed)
    splits={}
    for path in Path('data/generated/v2').glob('*.csv.gz'):
        ids=set(pd.read_csv(path,usecols=['seed']).seed)
        assert not seeds&ids
        splits[path.name]=ids
    for i,ids in splits.items():
        for j,other in splits.items():
            if i!=j:assert not ids&other
    for path in [P/'raw_results.csv',OUT/'E21_E13.csv.gz',OUT.parent/'additional/E13_final.csv.gz']:
        assert not seeds&set(pd.read_csv(path,usecols=['seed']).seed)
    for path in OUT.glob('E*.jsonl'):
        if path.stem!='E23':assert not seeds&set(frame(path.stem).seed)
    d.loc[d.model=='D','model']='V3'
    stats=pd.read_csv(OUT/'E23_stats.csv')
    pairs=pd.read_csv(OUT/'E23_paired.csv')
    metrics=list(stats.metric.unique())
    a=pd.concat([d,d.groupby(['seed','model'])[metrics].mean().reset_index().assign(env='Average')])
    data={(env,key):g.pivot(index='seed',columns='model',values=key) for env,g in a.groupby('env') for key in metrics}
    ps=[]
    for table in [stats,pairs]:
        for row in table.itertuples():
            y=data[row.env,row.metric]
            x=y[row.model]
            if table is pairs:
                x=y.V3-x
                ps.append(ttest_1samp(x,0).pvalue if x.std() else float(x.mean()==0))
            v=x.mean()
            s=x.std()
            ci=t.ppf(.975,99)*s/10
            assert np.allclose([v,s,v-ci,v+ci],[row.mean,row.sd,row.lower,row.upper])
    assert np.allclose(ps,pairs.p) and np.allclose(np.minimum(1,np.maximum.accumulate(np.array(ps)*np.arange(len(ps),0,-1))),pairs.holm)
    ext=d.query("env=='Extreme' and model in ['Fusion','V3']").copy()
    ext['bytes_per_step']=ext.transmitted_bytes/ext.steps
    ext['per_agent']=ext.transmitted_bytes/12
    ext['per_evac']=ext.transmitted_bytes/ext.evacuated.replace(0,np.nan)
    # Fixed failed sensors and quota, no deliveries before the 20-second delay.
    assert ext.steps.min()>=20 and (ext.sent_messages%ext.steps==0).all()
    q=(ext.sent_messages/ext.steps)
    assert q.groupby(ext.seed).nunique().eq(1).all()
    ext['first20_B']=q*32*20
    print(ext.groupby('model').first20_B.mean())
    ext[['first20_B','seed','model','steps','transmitted_bytes','bytes_per_step','per_agent','per_evac']].to_csv(D/'bytes.csv',index=False)
    print(ext.groupby('model')[['steps','bytes_per_step','per_agent','per_evac']].mean())
    common=[]
    for f in D.glob('*_D.json'):
        logs=[json.loads(p.read_text())['log'] for p in (D/f'{f.name[:6]}_B3.json',f)]
        k=min(map(len,logs))
        common.append([f.name[:6],k,*[l[k-1]['sent']*32+l[k-1]['rx']*8 for l in logs]])
    c=pd.DataFrame(common,columns=['seed','seconds','B3','V3'])
    c.to_csv(D/'common.csv',index=False)
    print(c[['seconds','B3','V3']].mean())
    failures=[]
    for seed in [150037,150057,150050]:
        f=json.loads((D/f'{seed}_D.json').read_text())
        hot=f['danger']
        src,closed,failed=f['init'][:3]
        trapped=Counter(h[-1] for h in f['stuck'].values())
        paths={}
        for start in trapped:
            queue=[[start]]
            seen=set()
            while queue:
                path=queue.pop(0)
                n=path[-1]
                if n in seen or n in closed:continue
                seen.add(n)
                if n.startswith('E'):
                    paths[start]=path
                    break
                queue.extend(path+[v] for v in f['graph'][n])
        repeated=sum(len(set(h))<len(h) for h in f['stuck'].values())
        item=dict(seed=seed,fire=src,closed=closed,failed=failed,stuck=trapped,revisited=repeated,paths=paths,
                  safe_exits_at_end=[n for n in f['graph'] if n.startswith('E') and n not in closed and hot.get(n,301)>300],
                  partition='J0/1/4/5/8/9 | J2/3/6/7/10/11')
        failures.append(item)
        print(seed,src,closed,trapped,repeated,item['safe_exits_at_end'])
    (D/'failures.json').write_text(json.dumps(failures,indent=2))
    print('verified',len(stats),len(pairs),{k:len(v) for k,v in splits.items()})
if __name__=='__main__':main()
