"""Side-by-side replay of the paired timeline closest to the median PET difference."""
from experiment.protocol import DEST, Run
import subprocess
import math
from functools import lru_cache
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT = '/System/Library/Fonts/AppleSDGothicNeo.ttc'
@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT,size)


def label(draw,xy,value,size=18,color='#173351',anchor='lm'):
    draw.text(xy,str(value),font=font(size),fill=color,anchor=anchor)


def position(n,offset):
    i = int(n[1:])
    x = offset+100+i%4*134
    y = 245+i//4*122
    if n.startswith('E'):
        return offset+(41 if i%2==0 else 561),245+i//2*244
    if n.startswith('R'):
        return x+35,y-39
    return x,y+(61 if n.startswith('C') else 0)


def panel(draw,sim,t,offset,title,color):
    idx = min(t,len(sim.trace))-1
    people,transit,dirs,failed,closed,risk,var,hazard,exposure,sent,down = sim.trace[idx]
    draw.rounded_rectangle((offset,115,offset+602,625),18,fill='white')
    label(draw,(offset+26,147),title,24,color)
    label(draw,(offset+577,147),f'{200-len(people)} / 200명 대피',22,color,'rm')
    for n,adj in sim.graph.items():
        for v in adj:
            if n<v:
                draw.line([position(n,offset),position(v,offset)],fill='#d7e1ec',width=12)
    for n,unsafe in hazard.items():
        x,y = position(n,offset)
        if n.startswith('R'):
            draw.rounded_rectangle((x-17,y-13,x+17,y+13),4,fill='#e6edf6')
        if unsafe:
            draw.ellipse((x-18,y-18,x+18,y+18),fill='#f28670')
        if n.startswith('E'):
            draw.rounded_rectangle((x-23,y-15,x+23,y+15),4,fill='#bf3547' if n in closed else '#087b69')
            label(draw,(x,y),'폐쇄' if n in closed else n,15,'white','mm')
        if n.startswith('J'):
            draw.ellipse((x-9,y-9,x+9,y+9),fill='#6557a6')
            if n in dirs and dirs[n]!=n and people:
                a,b = position(dirs[n],offset)
                length = math.hypot(a-x,b-y)
                ux,uy = (a-x)/length,(b-y)/length
                tip = (x+ux*28,y+uy*28)
                draw.line([(x,y),tip],width=4,fill=color)
                draw.polygon([tip,(x+18*ux-6*uy,y+18*uy+6*ux),(x+18*ux+6*uy,y+18*uy-6*ux)],fill=color)
        if n in failed:
            draw.rectangle((x-15,y-16,x-7,y-8),fill='#101923')
    for i,n in people.items():
        x,y = position(n,offset)
        if i in transit:
            end,dest = transit[i]
            a,b = position(dest,offset)
            fraction = 1-(end-idx-1)/round(sim.graph[n][dest]*sim.pace[i])
            x,y = x+(a-x)*fraction,y+(b-y)*fraction
        x,y = x+i*7%23-11,y+i*13%19-9
        draw.ellipse((x-3,y-3,x+3,y+3),fill='#1675da',outline='#ffffff')
    for j,(name,value) in enumerate([('남은 인원',f'{len(people)}명'),('1인당 위험 노출',f'{exposure/200:.2f}초'),('누적 송신',f'{sent:,}건')]):
        x = offset+95+202*j
        label(draw,(x,555),name,16,'#587087','mm')
        label(draw,(x,588),value,24,color,'mm')


def main():
    raw = pd.read_csv(DEST/'raw_results.csv')
    timeline = raw[(raw.experiment_id=='E12')&(raw.scenario_id=='Timeline')]
    table = timeline.pivot(index='seed',columns='model',values='pet')
    diff = table.FULL-table.B3
    seed = int((diff-diff.median()).abs().idxmin())
    sims = [Run(m,seed,dict(timeline=True,down=10,partition=24),True) for m in ['B3','FULL']]
    for sim in sims:
        stats = sim.execute()
        assert abs(stats['pet']-table.loc[seed,sim.method])<1e-6
    events = {1:'대피 시작',2:'화재 발생',4:'연기 확산',6:'인접 센서 9개 고장',8:'패킷 손실률 50%',
              10:'중앙 서버 중단',12:'출구 1개 폐쇄',14:'통신 예산 25%',18:'추가 위험 발생',24:'네트워크 분리'}
    changed = next((i+1 for i in range(12,len(sims[1].trace)) if any(
        sims[1].trace[i][2][f'J{j}']!=sims[1].trace[i-1][2][f'J{j}'] for j in range(12))),None)
    frames = {2:'fire',6:'sensor',10:'server',300:'end'}
    if changed:
        frames[changed] = 'route'
    command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
               '-r','5','-i','-','-c:v','mpeg4','-q:v','2','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(DEST/'E12.mp4')]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for t in range(1,301):
            frame = Image.new('RGB',(1280,720),'#eef3f8')
            draw = ImageDraw.Draw(frame)
            label(draw,(30,40),'AEGIS   /   복합 재난 시뮬레이션',30)
            label(draw,(30,83),f'시드 {seed}    ·    5배속    ·    1초 간격    ·    동일한 초기 조건',18,'#45627e')
            event = max(k for k in events if k<=t)
            label(draw,(1245,40),f'{t:03d} / 300초',29,'#006f66','rm')
            label(draw,(1245,81),f'{event}초   {events[event]}',19,'#a63a30','rm')
            panel(draw,sims[0],t,28,'B3   마지막 관측', '#344d75')
            panel(draw,sims[1],t,650,'FULL   TabM + 선택적 통신','#00695e')
            for i,(color,meaning) in enumerate([('#1675da','대피자'),('#6557a6','안내판'),('#f28670','위험 구역'),('#101923','고장 센서'),('#087b69','출구'),('#bf3547','폐쇄')]):
                x = 117+191*i
                draw.ellipse((x,665,x+13,678),fill=color)
                label(draw,(x+22,672),meaning)
            if t in frames:
                frame.save(DEST/f'E12_{frames[t]}.png')
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    rows = [(seed,i+1,n,p,trace[6][n]) for i,trace in enumerate(sims[1].trace) for n,p in trace[5].items()]
    pd.DataFrame(rows,columns=['seed','second','node','probability','variance']).to_csv(DEST/'heat.csv',index=False)
    print(seed,changed)


if __name__=='__main__':
    main()
