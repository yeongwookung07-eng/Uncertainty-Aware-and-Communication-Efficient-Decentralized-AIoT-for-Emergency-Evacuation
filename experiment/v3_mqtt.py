"""Loopback-only Mosquitto fault injection. Never controls an existing broker."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import json, multiprocessing as mp, socket, subprocess, statistics
from pathlib import Path
from time import monotonic as now,sleep
from queue import Empty
import paho.mqtt.client as mqtt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiment/result/v3'
TOPIC='aegis/local/sensor'

def client(port):
    c=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.reconnect_delay_set(1,1)
    c.connect('127.0.0.1',port)
    return c

def sensor(port,phase,out):
    c=client(port)
    c.loop_start()
    i=0
    while True:
        i+=1
        k=phase.value
        msg=json.dumps(dict(i=i,k=k,t=now(),temperature=25+i%55,smoke=i%20/20,closed=i%12<6))
        if k==4:
            sleep(.15)
        info=c.publish(TOPIC,msg,qos=0,retain=True)
        out.put((k,'send',i,len(msg),now(),int(info.rc)))
        sleep(.1)

def agent(port,phase,out,name):
    import joblib
    risk=joblib.load(ROOT/'model/v2/risk.joblib')
    c=client(port)
    inbox=[]
    def connect(c,*args):
        c.subscribe(TOPIC)
    def receive(c,userdata,msg):
        inbox.append(json.loads(msg.payload))
    c.on_connect=connect
    c.on_message=receive
    c.loop_start()
    obs=None
    last=0
    while True:
        fresh=bool(inbox)
        if fresh:
            obs=inbox.pop(0)
        t=now()
        if obs and (fresh or t-last>.2):
            last=t
            a,b=obs['temperature'],obs['smoke']
            age=t-obs['t']
            x=[[a,b,0,0,age,5,-1,-1,int(age<.5),0,-1,0,obs['i']/10,a,b,0,1]]
            p=float(risk.predict_proba(x)[0,1])
            sign='avoid' if obs['closed'] or p>=.5 else 'open'
            if name=='server':
                if fresh:
                    out.put((obs['k'],name,obs['i'],t,sign))
            else:
                out.put((obs['k'] if fresh else phase.value,name,obs['i'],t,fresh,age*1000,
                         (now()-t)*1000,p,sign,c.is_connected()))
        sleep(.005)

def broker(port):
    b=subprocess.Popen(['mosquitto','-p',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for _ in range(100):
        if b.poll() is not None:
            raise RuntimeError('mosquitto startup failed')
        try:
            with socket.create_connection(('127.0.0.1',port),.1):
                return b
        except OSError:
            sleep(.03)
    b.terminate()
    raise TimeoutError()

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    phase=mp.Value('i',0)
    q=mp.Queue()
    procs={}
    events=[]
    signs={}
    def start(n):
        p=mp.Process(target=sensor if n=='sensor' else agent,
                     args=(port,phase,q) if n=='sensor' else (port,phase,q,n))
        p.start()
        procs[n]=p
    def stop(n):
        p=procs.pop(n)
        p.terminate()
        p.join()
    def collect(seconds):
        end=now()+seconds
        while now()<end:
            try:
                e=q.get(timeout=.05)
            except Empty:
                continue
            events.append(e)
            if len(e)==10:
                signs[e[1]]=dict(seq=e[2],online=e[-1],risk=e[-3],sign=e[-2],age_ms=e[5])
                tmp=OUT/'live.tmp'
                tmp.write_text(json.dumps(dict(phase=phase.value,agents=signs,running=list(procs))))
                tmp.replace(OUT/'live.json')
    b=broker(port)
    try:
        names=['A','B','C']
        for n in [*names,'server','sensor']:
            start(n)
        collect(6)
        assert len(signs)==3
        for k in [1,2,3,4,6,5,7]:
            if k==2: stop('sensor')
            if k==3: stop('C')
            if k==6: stop('server')
            if k==5:
                b.terminate()
                b.wait()
            phase.value=k
            if k==7:
                recovery=now()
                b=broker(port)
            collect(4 if k==7 else 2)
            phase.value=0
            if k==2: start('sensor')
            if k==3: start('C')
            if k==6: start('server')
            collect(4 if k in (3,6) else .6)
            assert all(p.is_alive() for p in procs.values())
        (OUT/'E22_events.json').write_text(json.dumps(events))
        rows=[]
        for k in range(1,8):
            group=[e for e in events if e[0]==k]
            tx=[e for e in group if e[1]=='send']
            decisions=[e for e in group if len(e)==10]
            rx=[e for e in decisions if e[4]]
            mean=lambda a:statistics.mean(a) if a else None
            rows.append(dict(test=k,attempts=len(tx),payload_bytes=sum(e[3] for e in tx if not e[-1]),
                      received=len(rx),delivery=len(rx)/(3*len(tx)) if tx else None,
                      latency_ms=mean([e[5]+e[6] for e in rx]),decision_ms=mean([e[6] for e in decisions]),
                      cached=sum(not e[4] for e in decisions),server=sum(e[1]=='server' for e in group),
                      recovery_s=max(min(e[3] for e in rx if e[1]==n) for n in names)-recovery if k==7 else None))
        (OUT/'E22.json').write_text(json.dumps(rows,indent=2))
        assert rows[4]['cached'] and not rows[4]['received'] and rows[5]['received'] and rows[6]['received']
    finally:
        for n in list(procs): stop(n)
        b.terminate()
        b.wait()

if __name__=='__main__':
    main()
