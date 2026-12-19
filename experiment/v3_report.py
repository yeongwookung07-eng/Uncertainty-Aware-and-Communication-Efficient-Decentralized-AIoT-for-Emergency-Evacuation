from experiment.v3_suite import OUT, frame, BASE, POLICIES
from scipy.stats import t,ttest_rel
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

METRICS='ecr pet hazard_exposure avoidable transmitted_bytes inference_ms missing loop_people'.split()
def summarize():
    groups={'E17_pilot':['ep'],'E17_test':['ep'],'E17_sweep':['ep'],'E17_restore':['ep'],
            'E18_raw':['model'],'E18':['model'],'E19':['u','weight','policy'],'E20':['rule'],'E20_control':['model','ep','rule'],'E21':['policy']}
    for name,cols in groups.items():
        d=frame(name)
        assert d.decisions_logged.gt(0).all()
        d['policy']=d.policy.fillna('list')
        d['unreached']=1-d.cdr
        if name=='E17_test':
            # Early EP1+ runs counted candidates twice in metadata. These fields
            # are unrelated to actual send counts or deduplicated coverage.
            d=d.drop(columns=['saving','critical'])
        if name=='E19':
            ref=d[d.u==0].query("policy=='list'")
            d=pd.concat([d]+[ref.assign(u=i) for i in range(1,6)]+[ref.assign(weight=w) for w in [.1,.25,.5,1]])
        keys=['env',*cols]
        g=d.groupby(keys)
        a=g.mean(numeric_only=True)
        a['n']=g.size()
        a['max_delay']=g.maximum.max()
        a.to_csv(OUT/f'{name}.csv')
    e=pd.read_csv(OUT/'E21_E13.csv.gz').groupby('policy').mean(numeric_only=True)
    e.to_csv(OUT/'E21_E13_mean.csv')
    f=frame('E21').query("env=='Extreme'").groupby('policy').mean(numeric_only=True)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,table,title,h,b in zip(axs,[e,f],['E13 · 300 people','Extreme'],['het','hazard_exposure'],['bytes_payload','transmitted_bytes']):
        for j,name in enumerate(POLICIES):
            r=table.loc[name]
            ax.scatter(r[h],100*r.ecr,s=10000*np.sqrt(r[b]/1e6),color=plt.cm.tab10(j),label=name,alpha=.65,edgecolors='white')
        ax.set(xlabel='Hazard exposure (s/person)',ylabel='Completion (%)',title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('E21   |   Marker area scales with square root of bytes')
    fig.savefig(OUT/'E21.png',dpi=180)
    plt.close()

def independent():
    d=frame('E23')
    assert d.decisions_logged.gt(0).all()
    d.loc[~d.model.isin(BASE),'model']='V3'
    assert d.groupby(['env','seed']).model.nunique().eq(8).all() and len(d)==4000
    pooled=d.groupby(['seed','model'])[METRICS].mean().reset_index().assign(env='Average')
    stats=[]
    tests=[]
    for env,g in pd.concat([d,pooled]).groupby('env'):
        for metric in METRICS:
            a=g.pivot(index='seed',columns='model',values=metric)
            assert a.shape==(100,8) and not a.isna().any().any()
            def info(x):
                ci=t.ppf(.975,99)*x.std()/10
                return [x.mean(),x.std(),x.mean()-ci,x.mean()+ci]
            for m in [*BASE,'V3']:
                stats.append([env,m,metric,*info(a[m])])
                if m=='V3': continue
                delta=a.V3-a[m]
                p=ttest_rel(a.V3,a[m]).pvalue if delta.std() else float(delta.mean()==0)
                tests.append([env,m,metric,*info(delta),p])
    keys='env model metric mean sd lower upper'.split()
    s=pd.DataFrame(stats,columns=keys)
    s.to_csv(OUT/'E23_stats.csv',index=False)
    s.pivot(index=['env','model'],columns='metric',values='mean').to_csv(OUT/'E23_means.csv')
    p=pd.DataFrame(tests,columns=keys+['p']).sort_values('p')
    p['holm']=(p.p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    p.to_csv(OUT/'E23_paired.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,m,title in zip(axs,['ecr','pet','hazard_exposure'],['Completion (%)','Penalized time (s)','Exposure (s)']):
        sub=s[(s.env=='Extreme')&(s.metric==m)].set_index('model').loc[[*BASE,'V3']]
        scale=100 if m=='ecr' else 1
        ax.barh(sub.index,scale*sub['mean'],color=['#607995']*7+['#048879'],
                xerr=scale*(sub.upper-sub['mean']),capsize=3)
        ax.set_title(title)
        ax.invert_yaxis()
    fig.suptitle('E23   |   Extreme   ·   100 paired seeds   ·   95% CI')
    fig.savefig(OUT/'E23.png',dpi=180)
    plt.close()

if __name__=='__main__':
    summarize()
    independent()
