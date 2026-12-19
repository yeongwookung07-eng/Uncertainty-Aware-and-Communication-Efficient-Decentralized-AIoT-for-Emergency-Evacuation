from functools import lru_cache
from experiment.protocol import Run, design, DEST, run_jobs
from experiment.train_distributed import TabPredictor

OUT = DEST.parent/'additional'
CONFIG = {name:cfg for exp,name,cfg,_ in design() if exp=='E12'}
METHODS = 'B3 M1 M2 M3 M1C M1U M3C M3U FULL Fusion Fusion4 Fusion16'.split()


@lru_cache(None)
def predictor(k):
    return TabPredictor(k)


class Ablation(Run):
    def __init__(self,method,seed,cfg):
        super().__init__('Fusion' if method.startswith('Fusion') else method,seed,cfg)
        if method=='M1U':
            self.scale = 1
        if method in ('Fusion4','Fusion16'):
            self.tab = predictor(int(method[6:]))

    def guidance(self):
        if self.method!='M1U':
            return super().guidance()
        # Leave the scheduler on round robin and use the Fusion routing cost.
        self.method = 'Fusion'
        try:
            return super().guidance()
        finally:
            self.method = 'M1U'


def evaluate(key):
    name,seed,method = key
    sim = Ablation(method,seed,CONFIG[name])
    row = sim.execute()
    row.pop('timeline')
    row.pop('agents')
    return key,row


if __name__=='__main__':
    for split,seeds,methods in [('validation',range(80001,80011),['Fusion4','Fusion','Fusion16']),
                                ('test',range(81001,81101),METHODS)]:
        jobs = [(name,seed,m) for name in ['Severe','Extreme'] for seed in seeds for m in methods]
        run_jobs(jobs,OUT/f'ablation_{split}.jsonl',evaluate)
