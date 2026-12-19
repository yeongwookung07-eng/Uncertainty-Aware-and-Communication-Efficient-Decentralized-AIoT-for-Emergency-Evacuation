from PIL import Image,ImageDraw
from experiment.protocol_replay import font,position
from pathlib import Path
from collections import Counter
import subprocess,math,json
D=Path(__file__).parent/'result/v3/release'
def read(seed,m):
    return json.loads((D/f'{seed}_{m}.json').read_text())
def txt(g,x,y,v,s=18,c='#163353',a='lm'):
    g.text((x,y),str(v),font=font(s),fill=c,anchor=a)
def panel(g,d,x,t,name,color):
    logs=d['log']
    f=logs[min(len(logs),max(t,1))-1]
    normal=t==0
    src,closed,failed,people=d['init'][:4]
    if normal: closed,failed=[],[]
    n=Counter(people.values()) if normal else f['n']
    left=300 if normal else f['left']
    g.rounded_rectangle((x,125,x+602,610),18,'white')
    txt(g,x+20,151,name,23,color)
    txt(g,x+580,151,f"{(300-left)/3:.1f}%   ·   {left}명 남음",21,color,'rm')
    pos=lambda v:position(v,x)
    for a,adj in d['graph'].items():
        for b in adj:
            if a<b:g.line([pos(a),pos(b)],'#dae4ed',12)
    g.line((x+301,175,x+301,514),'#b33155' if t else '#e3edf3',2)
    if t and t<=len(logs):
        for dst,node in f['links']:
            g.line([pos(d['owners'][node]),pos(dst)],'#7a59d4',4)
    for v in d['graph']:
        a,b=pos(v)
        hot=t and f['heat'][v]>=.6
        g.ellipse((a-14,b-14,a+14,b+14),'#ffbea0' if hot else '#e6eef4',outline='#ff6648' if hot else '#bbcede')
        if v in failed:g.line((a-14,b-14,a+14,b+14),'#d24a35',3)
        if v.startswith('E'):
            g.rounded_rectangle((a-23,b-15,a+23,b+15),5,'#be324d' if v in closed else '#018176')
            txt(g,a,b,v+' ×' if v in closed else v,15,'white','mm')
        elif n.get(v):
            g.ellipse((a-12,b-12,a+12,b+12),color)
            txt(g,a,b,n[v],14,'white','mm')
        else: txt(g,a,b,v,12,'#456383','mm')
        if t and t<=len(logs) and v.startswith('J') and left:
            target=f['routes'].get(v,v)
            if v!=target:
                u,w=pos(target)
                z=math.atan2(w-b,u-a)
                g.polygon([(a+r*math.cos(z+i),b+r*math.sin(z+i)) for r,i in [(30,0),(18,.32),(18,-.32)]],color)
    for i,(key,value) in enumerate([('평균 노출',f"{f['exposure'] if t else 0:.2f}초"),('누적 수신',f"{f['rx'] if t else 0:,}건"),('통신량',f"{32*f['sent']+8*f['rx'] if t else 0:,} B")]):
        a=x+101+i*200
        txt(g,a,548,key,16,'#516981','mm')
        txt(g,a,580,value,22,color,'mm')
def draw(sec,pair):
    im=Image.new('RGB',(1280,720),'#eef3f7')
    g=ImageDraw.Draw(im)
    g.rectangle((0,0,1280,107),'#102d46')
    t=0 if sec<20 else min(300,1+int((sec-20)*6))
    title=['AEGIS    /    분산형 AIoT 화재 대피','건물 구조와 정상 센서 배치  ·  설명용 초기 화면','화재 3곳과 대피 시작','센서 15개 고장 및 네트워크 분리','중앙 서버 중단과 출구 E1 · E2 폐쇄','경로 선택에 따른 대피 과정','경로 선택에 따른 대피 과정','시드 150007   /   300초 후 대피 결과','Extreme 100개 시드 평균   /   B3 64.02%     V3 98.76%'][int(sec//10)]
    txt(g,30,33,title,28,'white')
    txt(g,30,77,'Extreme    /    300명    /    시드 150007    /    통신 손실 70%    /    지연 20초    /    예산 10%',18,'#cce2ed')
    txt(g,1240,70,f'{t:03d} s',30,'#59e3c0','rm')
    for j,d in enumerate(pair):panel(g,d,25+627*j,t,['B3   기존 분산형','AEGIS V3'][j],['#28569a','#007368'][j])
    txt(g,30,645,'원 안 숫자  구역별 인원(이동 중 포함)      ▲  안내 방향      주황  위험      사선  센서 고장      보라  송신 시도      빨간 세로선  망 분리',17)
    txt(g,30,686,'화재와 장애는 재생 시작부터 동시 적용됩니다. 상단은 설명 순서이며, 두 화면은 같은 시드의 기록입니다.',18)
    g.rectangle((0,713,int(sec/90*1280),720),'#059788')
    return im
if __name__=='__main__':
    pair=[read(150007,m) for m in ['B3','D']]
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','10','-i','-','-c:v','libopenh264','-b:v','4500k','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(D/'AEGIS.mp4')],stdin=subprocess.PIPE)
    for i in range(900):
        im=draw(i/10,pair)
        if i==345:im.save(D/'preview.png')
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait()==0
    im=Image.new('RGB',(1280,720),'#eef3f7')
    g=ImageDraw.Draw(im)
    txt(g,25,52,'Extreme   /   300초 시점의 미완료 인원 분포',30)
    for j,s in enumerate([150037,150057]):panel(g,read(s,'D'),25+627*j,300,f'V3   ·   {s}','#195277')
    txt(g,25,665,'주황  위험 구역     /     빨강  폐쇄 출구 및 망 분리     /     숫자  이동 중인 사람을 포함한 구역별 인원',19)
    im.save(D/'failure.png')
