from experiment.release_audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from cycler import cycler
cols=['#135079','#059783','#DE714C','#8274C0']
plt.rcParams.update({'axes.prop_cycle':cycler(color=cols),'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'text.color':'#133653'})
def begin(title,caption,y,x=''):
    global ax,fig
    fig,ax=plt.subplots(figsize=(9,4.1))
    fig.subplots_adjust(top=.76,bottom=.18,left=.12,right=.95)
    fig.text(.05,.90,title,fontsize=17,weight='bold')
    fig.text(.05,.815,caption,fontsize=10,color='#49687c')
    ax.set(ylabel=y,xlabel=x)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
def save(i):
    ax.legend(fontsize=9,frameon=False,loc='best',ncols=2)
    fig.savefig(D/f'{i:02}.png',dpi=170)
    plt.close(fig)
def bar(labels,x,name,ci=None):
    a=ax.bar(labels,x,.62,label=name,yerr=ci,capsize=3,color=cols[0])
    ax.bar_label(a,fmt='%.2f',padding=4,fontsize=9)
    ax.set_ylim(0,max(x)*1.27)
def curve(sub,key,metric,label):
    g=sub.groupby(key)[metric]
    v=g.mean()*100
    ax.errorbar(v.index,v,yerr=t.ppf(.975,g.count()-1)*g.sem()*100,marker='o',capsize=3,label=label)
def make():
    global ax,fig
    read=lambda n:pd.read_csv(P/(n+'.csv'))
    z=read('E01').query("scenario=='All' and model in ['Last','Linear','RF','M1','M3']")
    begin('Risk prediction','E01   /   300 test seeds   /   36,000 observations','F1 (%)')
    bar(z.model,z.f1*100,'F1 score')
    save(1)
    z=read('E02C').query("eta==10 and model in ['Last','M1','M3']")
    begin('Information age and prediction error','E02C   /   10 s horizon   /   300 test seeds   /   ticks show age and sample count','Brier score','Observation age (s)')
    for m,g in z.groupby('model'):ax.plot(g.age,g.brier,'o-',label=m)
    ax.set_xticks(g.age,[f'{x} (n={y})' for x,y in zip(g.age,g.n)])
    save(2)
    z=read('E05').query('horizon==30')
    begin('Message ranking','E05   /   30 s horizon   /   1,000 groups of 30 messages','NDCG (0–1)','Top k')
    for m,g in z.groupby('policy'):ax.plot(g.k,g.ndcg,'o-',label=m)
    save(3)
    raw=read('raw_results')
    for i,ex,title,key,methods in [(4,'E04','Communication budget','budget',['RR','Learned','Highest']),(6,'E06','Random sensor failure','sensor_failure',['B3','M1','FULL'])]:
        z=raw[raw.experiment_id==ex].copy()
        if i==6:z=z[z.scenario_id.str.startswith('random')]
        z[key]*=100
        begin(title,ex+'   /   Map A   /   30 seeds per point   /   95% t CI','Completion (%)',title+' (%)')
        for m in methods:curve(z[z.model==m],key,'ecr',m)
        save(i)
    z=read('E08').query('k==8')
    begin('TabM variance and prediction errors','E08   /   k = 8   /   300 test seeds   /   7,200 observations per quintile','Error (%)','Variance quintile   ·   low to high')
    bar(z.group,z.error*100,'Error rate')
    save(5)
    begin('Closure awareness','E17   /   100 seeds per condition   /   95% t CI','Sign–exit pairs reached (%)','Protection stage')
    for m,g in frame('E17_test').groupby('env'):curve(g,'ep','cdr',m)
    save(7)
    begin('Route controls','E20   /   Extreme   /   V3-D + EP6   /   10 screening seeds   /   95% t CI','Completion (%)','Route rule')
    curve(frame('E20').query("env=='Extreme'"),'rule','ecr','R0 to R5')
    save(8)
    z=pd.read_csv(OUT/'E23_stats.csv').query("env=='Extreme' and metric=='ecr'")
    begin('Independent comparison','E23   /   Extreme   /   100 paired seeds   /   95% t CI','Completion (%)')
    bar(z.model,z['mean']*100,'Completion',(z.upper-z['mean'])*100)
    save(9)
    begin('Cumulative evacuation','Extreme   /   10 replay seeds including 3 failure cases   /   descriptive means','Evacuated (%)','Simulation time (s)')
    for m in ['B3','D']:
        ys=[]
        for path in D.glob(f'*_{m}.json'):
            y=[0]+[(300-x['left'])/3 for x in json.loads(path.read_text())['log']]
            ys.append(y+[y[-1]]*(301-len(y)))
        assert len(ys)==10
        ax.plot(np.mean(ys,axis=0),label='V3' if m=='D' else m)
    save(10)
    for i,title,rows in [(11,'System architecture',[['IoT sensors','Local views','TabM risk'],['EP6 relay','Listwise priority','Risk features'],['R5 memory','Route planning','Smart signs']]),(12,'AI training pipeline',[['Synthetic episodes','Local observations','Future labels'],['Frozen risk model','TabM training','Train / validation'],['Paired rollouts','Listwise learning','Held-out E23']])]:
        fig,ax=plt.subplots(figsize=(9,4))
        ax.axis('off')
        ax.set_title(title,weight='bold',fontsize=18,loc='left')
        points=[]
        for j,row in enumerate(rows):
            line=[]
            for k,label in enumerate(row):
                x,y=.165+k*.333,.81-j*.32
                ax.add_patch(FancyBboxPatch((x-.123,y-.066),.246,.132,boxstyle='round,pad=.02',facecolor=cols[j],edgecolor='none'))
                ax.text(x,y,label,ha='center',va='center',color='white',fontsize=11)
                line.append((x,y))
            points+=line[::-1] if j==1 else line
        for (x,y),(a,b) in zip(points,points[1:]):
            dx=.144*np.sign(a-x);dy=.088*np.sign(b-y)
            ax.annotate('',(a-dx,b-dy),(x+dx,y+dy),arrowprops=dict(arrowstyle='->',color='#224766',lw=2))
        fig.savefig(D/f'{i}.png',dpi=180)
        plt.close(fig)
if __name__=='__main__':make()
