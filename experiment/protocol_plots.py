from experiment.protocol import DEST
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve

plt.rcParams.update({'figure.figsize':(8,4.4),'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,
                     'axes.prop_cycle':plt.cycler(color=['#125c80','#f17e52','#37987c','#604795',
                        '#c5486a','#847238','#6b798b','#0c998e','#b776b0'])})
FIG = DEST/'figures'
FIG.mkdir(exist_ok=True)


def save(name,x,y):
    plt.xlabel(x)
    plt.ylabel(y)
    if plt.gca().get_legend_handles_labels()[0]:
        plt.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    plt.tight_layout()
    plt.savefig(FIG/f'{name}.png',dpi=155)
    plt.close()


def heat(name,table,label):
    plt.grid(False)
    plt.imshow(table,aspect='auto',cmap='viridis')
    plt.colorbar(label=label)
    plt.xticks(range(len(table.columns)),table.columns)
    plt.yticks(range(len(table.index)),table.index)
    save(name,table.columns.name,table.index.name)


def main():
    data = pd.read_csv(DEST/'raw_results.csv')
    def group(exp):
        return data[data.experiment_id==exp].copy()
    def lines(df,x,y,name):
        for method,part in df.groupby('model'):
            v = part.groupby(x)[y].mean()
            plt.plot(v.index,v,'o-',label=method)
        save(name,x,y)
    for exp,x,ys in [('E02','delay',['unsafe_routing','hazard_exposure','prediction_error']),
                     ('E03','packet_loss',['ecr','hazard_exposure','aoi']),
                     ('E04','budget',['ecr','hazard_exposure','critical']),
                     ('E08C','delta',['hazard_exposure','pet'])]:
        part = group(exp)
        if x=='delta':
            part[x] = part.scenario_id.astype(float)
        for y in ys:
            lines(part,x,y,exp+'_'+y)
    for metric in ['hazard_exposure','ecr']:
        part = group('E04C')
        heat('budget_loss_'+metric,part[part.model=='Learned'].pivot_table(index='budget',columns='packet_loss',values=metric),metric)
    part = group('E04').groupby(['model','budget']).mean(numeric_only=True).reset_index()
    for y in ['hazard_exposure','ecr']:
        for model,g in part.groupby('model'):
            plt.plot(g.transmitted_bytes,g[y],'o-',label=model)
        save('cost_'+y,'Bytes including ACK',y)
    part = group('E06')
    part['fault'] = part.scenario_id.str.split('-').str[0]
    for y in ['ecr','fnr','hazard_exposure']:
        lines(part[part.fault=='random'],'sensor_failure',y,'E06_'+y)
    part[part.model=='FULL'].pivot_table(index='sensor_failure',columns='fault',values='hazard_exposure').plot(marker='o')
    save('faults','Failure fraction','Exposure (s/person)')
    for exp in ['E09','E10','E12']:
        for y in ['ecr','hazard_exposure','pet']:
            group(exp).pivot_table(index='scenario_id',columns='model',values=y).plot.bar(rot=20)
            save(exp+'_'+y,'Scenario',y)
    traces = pd.read_csv(DEST/'event_logs.csv.gz')
    for exp,case,second in [('E07','10',10),('E12','Timeline',10)]:
        part = traces[(traces.experiment_id==exp)&(traces.scenario_id==case)]
        for metric in ['evacuated','sent']:
            for name,g in part.groupby('model'):
                table = g.pivot(index='seed',columns='second',values=metric).reindex(columns=range(1,301))
                table = table.ffill(axis=1) if metric=='evacuated' else table.fillna(0)
                plt.plot(table.columns,table.mean(),label=name)
            plt.axvline(second,color='k',ls='--')
            save(exp+'_'+metric,'Simulation time (s)',metric)
    table = pd.read_csv(DEST/'E01.csv')
    table = table[~table.model.str.startswith('K')]
    table[table.scenario=='All'].set_index('model')[['recall','f1','pr_auc']].plot.bar(rot=0)
    save('classification','Risk model','Score')
    table[table.scenario!='All'].pivot(index='scenario',columns='model',values='recall').plot.bar(rot=15)
    save('scenarios','Scenario','Recall')
    pred = np.load(DEST/'E01_predictions.npz')
    y = pred['truth']
    for kind in ['pr','calibration']:
        for name in ['Last','Linear','M1','M3','RF','MLP']:
            if kind=='pr':
                b,a,_ = precision_recall_curve(y,pred[name])
            else:
                b,a = calibration_curve(y,pred[name],strategy='uniform',n_bins=10)
            plt.plot(a,b,label=name)
        save(kind,*(['Recall','Precision'] if kind=='pr' else ['Predicted','Observed']))
    for name in ['M1','M3']:
        ConfusionMatrixDisplay.from_predictions(y,pred[name]>=.5,values_format='d',cmap='Blues')
        save(name+'_matrix','Prediction','Actual')
    grid = pd.read_csv(DEST/'E02C.csv')
    for name in ['M1','M3']:
        heat(name+'_age',grid[grid.model==name].pivot(index='age',columns='eta',values='brier'),'Brier')
    for name,g in grid[grid.model.isin(['Last','Linear','M1','M3'])].groupby('model'):
        plt.plot(g.groupby('age').brier.mean(),marker='o',label=name)
    save('age_error','Age of information (s)','Mean Brier across ETA bins')
    bins = pd.read_csv(DEST/'E08.csv')
    for k,g in bins.groupby('k'):
        plt.plot(g.group,g.error,'o-',label=f'K={k}')
    save('uncertainty','Variance quintile (low to high)','Classification error')
    for key in ['probability','variance']:
        heat('E12_'+key,pd.read_csv(DEST/'heat.csv').pivot(index='node',columns='second',values=key),key)
    msg = pd.read_csv(DEST/'E05_messages.csv.gz')
    plt.scatter(msg.y30,msg.prediction,alpha=.35,s=4)
    save('value','Actual value at 30 s','Estimated value')
    plt.hist(msg.y30,bins=40,log=True)
    save('distribution','Message value','Frequency (log)')
    results = pd.read_csv(DEST/'E05.csv')
    for y in ['precision','ndcg','regret']:
        lines(results[results.horizon==30].rename(columns={'policy':'model'}),'k',y,'E05_'+y)


if __name__=='__main__':
    main()
