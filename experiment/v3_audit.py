"""Reconstruct decision logs without changing the frozen simulator or policy."""
from experiment.v3 import OUT, Trial, SCENES, run_jobs
import json,hashlib
import pandas as pd

class Logged(Trial):
    def move(self,directions):
        waiting=set(self.people).difference(self.transit)
        result=super().move(directions)
        for i in waiting:
            n=self.people[i]
            d=directions[n]
            if d!=n:
                self.actions[self.time,n,d,self.pace[i],self.prev.get(i)==(self.time-1,n,d)] += 1
            self.prev[i]=self.time,n,d
        return result

    def execute(self):
        self.prev={}
        r=super().execute()
        assert self.actions
        r['decisions_logged']=sum(self.actions.values())
        return r

def replay(k):
    env,seed,m,e,r,u,w,p=k
    row=Logged(m,seed,SCENES[env],e,r,u,w,p).execute()
    return k,{key:row[key] for key in ['repeat','avoidable','avoidable_repeat','decisions_logged','ecr',
                'pet','hazard_exposure','transmitted_bytes','loop_people','missing','unsafe_routing']}

def main():
    lock=json.loads((OUT/'freeze.json').read_text())
    for path,digest in lock['hashes'].items():
        assert hashlib.sha256((OUT.parents[2]/path).read_bytes()).hexdigest()==digest
    audit=OUT/'audit'
    audit.mkdir(exist_ok=True)
    for name in 'E23 E18 E18_raw E19 E20 E21 E20_control E17_restore E17_sweep E17_test E17_pilot'.split():
        with (OUT/f'{name}.jsonl').open() as f:
            rows={tuple(k):v for k,v in map(json.loads,f)}
        path=audit/f'{name}.jsonl'
        run_jobs(list(rows),path,replay)
        with path.open() as f:
            corrected={tuple(k):v for k,v in map(json.loads,f)}
        assert rows.keys()==corrected.keys()
        for k,row in rows.items():
            for key in ['ecr','pet','hazard_exposure','transmitted_bytes','loop_people','missing','unsafe_routing']:
                assert row[key]==corrected[k][key],(k,key,row[key],corrected[k][key])
            row.update(corrected[k])
        tmp=audit/f'{name}.tmp'
        with tmp.open('w') as f:
            for k,row in rows.items():
                print(json.dumps([k,row]),file=f)
        tmp.replace(OUT/f'{name}.jsonl')
        print(name,'verified',len(rows),flush=True)
if __name__=='__main__':
    main()
