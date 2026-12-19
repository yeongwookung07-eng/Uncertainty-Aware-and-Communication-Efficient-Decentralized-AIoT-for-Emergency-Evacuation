"""Post-selection attribution check on separate scenarios, with no retuning."""
from experiment.v3_suite import OUT,run_jobs,trial,frame
import json
if __name__=='__main__':
    cfg=json.loads((OUT/'freeze.json').read_text())['config']
    assert cfg[:3]==['D',6,5]
    jobs=[('Extreme',seed,m,ep,r,None,.25,None) for seed in range(161001,161051)
          for m in ('B3','M3C','D') for ep,r in [(0,0),(0,5),(6,5)]]
    run_jobs(jobs,OUT/'E20_control.jsonl',trial)
    d=frame('E20_control')
    assert len(d)==450
    d.groupby(['model','ep','rule']).mean(numeric_only=True).to_csv(OUT/'E20_control.csv')
