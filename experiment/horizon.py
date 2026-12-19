from experiment.additional import OUT
from experiment.protocol import models
from experiment.protocol_values import costs
from experiment.paired_messages import intervention, FIELDS, COLUMNS
from experiment.distributed_data import ROOT
import pandas as pd
import numpy as np
import joblib

if __name__=='__main__':
    net = models()
    old = joblib.load(ROOT/'model/risk.joblib')
    horizons = [5,10,20,30,60]
    def evaluate(base,signs):
        return costs(base,signs,horizons)
    rows = []
    for seed in range(97001,98001):
        for r in intervention(seed,net.tab,old,net.risk,evaluate=evaluate,candidate_count=30):
            rows.append([*r[:3+len(FIELDS)],*r[-1]])
    pd.DataFrame(rows,columns=['seed','agent','sensor',*FIELDS,*[f'y{i}' for i in horizons]]).to_csv(
        OUT/'horizon.csv.gz',index=False)
