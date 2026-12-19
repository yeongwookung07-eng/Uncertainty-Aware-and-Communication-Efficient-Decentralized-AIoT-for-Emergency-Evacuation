from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
import json
import pandas as pd
import os
D=Path(__file__).parent/'result/v3/release'
pm.registerFont(TTFont('KR',os.getenv('AEGIS_FONT','/System/Library/Fonts/Supplemental/AppleGothic.ttf')))
c=Canvas(str(D/'AEGIS.pdf'),pagesize=(595,842))
c.setTitle('AEGIS | 분산형 AIoT 화재 대피 시스템')
c.setAuthor('궁영우 · 김준호')
navy='#112E49';green='#047565';slate='#38546C'
def box(x,y,w,h,color):
    c.setFillColor(color);c.rect(x,842-y-h,w,h,fill=1,stroke=0)
def text(x,y,s,n=11,color=navy,font='KR'):
    assert x+pm.stringWidth(s,font,n)<589,s
    c.setFont(font,n);c.setFillColor(color);c.drawString(x,842-y,s)
def pic(f):
    global y
    im=ImageReader(str(D/(f'{f:02}.png' if isinstance(f,int) else f)))
    w,h=im.getSize();height=514*h/w
    c.drawImage(im,40,842-y-height,width=514,height=height)
    y+=height+14
def para(s,n=11):
    global y
    line=''
    for word in s.split():
        if pm.stringWidth(line+' '+word,'KR',n)>501:
            text(45,y,line,n,slate);y+=n*1.64;line=''
        line=(line+' '+word).strip()
    text(45,y,line,n,slate);y+=n*1.64+11
    assert y<805,(c.getPageNumber(),y)
def title(s):
    global y
    y+=5;text(45,y,s,14,green);y+=26
def page(tag,s):
    global y
    c.showPage()
    box(0,0,595,6,green)
    text(43,43,'AEGIS     /     '+tag,10,green,'Helvetica-Bold')
    text(506,43,'%02d   /   14'%c.getPageNumber(),10,slate,'Helvetica')
    text(42,89,s,23)
    box(43,109,509,1,'#C8D9E5')
    y=131
def table(rows,widths):
    global y
    for j,row in enumerate(rows):
        box(43,y,509,24,navy if not j else ['#F2F6F8','#E7F2F2'][j%2])
        x=50
        for s,w in zip(row,widths):
            assert pm.stringWidth(s,'KR',9.4)<w,(s,w)
            text(x,y+16,s,9.4,'white' if not j else navy);x+=w
        y+=24
    y+=24
box(0,0,595,842,navy)
text(43,63,'2026    /    AIoT 활용 사례 공모전',13,'#85EAD8')
text(39,181,'AEGIS',85,'white','Helvetica-Bold')
text(44,231,'통신 장애 환경에서 정보 신뢰도와',25,'white')
text(44,269,'선택적 통신을 활용한 분산형 화재 대피 시스템',23,'white')
y=326;pic('preview.png')
text(44,667,'300명 극한 장애 시뮬레이션  |  100개 시드 평균',13,'#85EAD8')
text(44,705,'기존 Fusion 73.24%에서 AEGIS V3 98.76%로',20,'white')
text(44,774,'컴퓨터공학부     팀장 궁영우    /    팀원 김준호',13,'white')
page('01   SYSTEM','관측이 끊겨도 안내를 계속하려면')
pic(11)
title('연구 질문')
para('화재로 센서와 중앙 서버가 중단되면 안내판은 일부 구역의 오래된 관측만 갖는다. 제한된 통신 예산에서 어떤 메시지를 먼저 보내고, 폐쇄된 출구로 돌아가는 안내를 어떻게 줄일 수 있을까?')
title('분산형 안내의 작동 방식')
para('12개 안내판이 주변 온도와 연기, 혼잡도와 관측 경과 시간을 기록한다. TabM이 도착 시점의 위험을 추정하고 Listwise 모델이 보낼 관측의 우선순위를 매긴다. EP6는 긴급 메시지를 중계하며 연결 복구 시 상태를 동기화한다.')
para('R5는 최근 방문과 출구 진입 거절을 기억하고 순환을 감지한다. 같은 위치의 대기자에게 공통 방향을 제시하고 잦은 변경을 억제한다. 최종 구성은 V3-D, EP6, R5다.')
page('02   DATA','모델이 볼 수 있는 정보와 정답을 분리했다')
pic(12)
title('학습 자료의 범위')
para('초기 단계에서 NIST Room Data의 FFoam 실험 15개를 발화 시간 패턴에 적용하고 Jülich 병목 보행 자료 180명의 상대 이동 시간을 추출했다. 최종 v2 위험 모델과 V3의 경로 평가는 합성 환경을 사용했다. 실제 건물에서 관측한 대피 성공률로 해석할 수 없다.')
title('데이터 누출 점검')
para('위험 모델의 학습·검증·시험은 각각 1,000·200·300개 시드다. 메시지 학습도 같은 수의 서로 다른 시드를 쓴다. 여섯 분할과 E23의 시드는 겹치지 않는다. 메시지 입력은 다른 시나리오에서 학습한 위험 모델의 예측값을 쓴다.')
para('실제 미래 열과 연기는 위험 정답에, 전달 여부에 따른 대피 결과 차이는 메시지 가치 정답에만 사용한다. 관측 불가 시에는 저장값과 경과 시간 또는 결측 표시를 사용한다. 입력 코드와 저장된 분할을 대조한 결과다.')
page('03   PREDICTION','관측 경과 시간과 미래 위험 예측')
pic(1);pic(2)
para('M1의 F1은 92.61%, TabM 기반 M3는 91.76%였다. 아래 그래프는 10초 뒤 위험에 대한 확률 오차를 나타낸다. 경과 시간별 표본 수 차이가 크므로 오래될수록 항상 오차가 커진다고 단정할 수 없다.')
page('04   DECISIONS','메시지 순위와 예측 불확실성')
pic(3);pic(5)
para('E05는 전달 효과가 큰 메시지를 상위에 놓는 능력을 NDCG로 평가했다. E08에서는 TabM 분산 상위 20%의 오류율이 29.61%였다. E19의 극한 조건에서 경로에 불확실성 가중치를 더해도 완료율이 높아지지 않아 최종 경로 비용에서 제외했다.')
page('05   CONDITIONS','통신 예산과 센서 고장률에 따른 변화')
pic(4);pic(6)
para('단일 장애 실험에서는 세 비교 방식 모두 완료율 100%여서 선이 겹친다. 이 조건에서는 모델 간 차이를 구분할 수 없다. 따라서 복합 장애에서 완료율과 함께 대피 시간, 위험 노출, 통신량을 비교했다.')
page('06   ABLATION','정보 도달과 실제 대피 성과를 구분했다')
pic(7);pic(8)
para('EP0에서 EP6로 바꾸자 Extreme의 출구 폐쇄 인지율은 12.12%에서 20.96%로 상승했지만 완료율은 거의 같았다. E20에서는 폐쇄 기억 R2의 완료율이 89.40%, 통합 R5가 100%였다. 아래 결과는 선별용 10개 시드다.')
page('07   ATTRIBUTION','가장 큰 차이를 만든 경로 규칙')
table([['Extreme · 50개 시드','기본','R5만 적용','R5 + EP6'],['B3','62.99%','91.05%','93.26%'],['M3C','72.47%','95.56%','99.15%'],['V3-D','72.36%','97.73%','99.07%']],[175,100,108,120])
title('같은 경로 규칙을 적용한 450회 대조')
para('기존 M3C에 R5만 적용해도 완료율은 23.09%p 올랐다. R5와 EP6를 함께 사용하면 M3C와 V3-D는 0.08%p 차이에 그쳤다. 최종 결과는 폐쇄 기억, 경로 순환 방지, 메시지 보호와 예측을 결합한 시스템의 성과다.')
title('메시지 가치를 어떻게 정의할 것인가')
para('기존 E13의 300명 조건에서 완료 중심 정책은 78.69%와 노출 43.49초, 노출 중심 정책은 77.97%와 42.43초를 기록했다. 100개 시드와 60개 통신 조합에서 완료율을 높이는 선택이 노출도 줄인다고 볼 수는 없었다.')
title('비교의 범위')
para('대조 실험은 모델을 고정한 뒤 시드 161001부터 161050까지 사용했다. 독립 평가와 합산하지 않았다. 동일한 센서 고장과 통신 예산을 적용했지만 경로에 따라 혼잡도와 실제 수신 이력은 달라질 수 있다.')
para('중앙 서버가 중단되면 B2는 고정 경로로 전환한다. V3는 안내판별 관측을 쓰지만 시뮬레이터가 송신 후보를 한곳에서 정렬한다. 실제 분산 기기의 완전한 예산 조정까지 검증한 것은 아니다.')
page('08   BENCHMARK','독립 평가 4,000회')
pic(9)
table([['환경','인원','손실','지연','고장','예산','V3 완료율'],['Normal','100','0%','0초','0%','100%','100%'],['Moderate','150','20%','3초','10%','75%','100%'],['Severe','200','50%','10초','30%','25%','100%'],['Extreme','300','70%','20초','50%','10%','98.76%'],['Long','300','50%','15초','0%','10%','100%']],[105,59,60,60,60,65,90])
para('8개 방식에 각 환경당 같은 100개 시드를 적용했다. Extreme은 화재 3곳, 출구 폐쇄 2곳, 중앙 서버 중단과 망 분리가 겹친다. Long은 Map A의 이동 시간을 3배로 늘린 조건으로 기존 E13의 출발·대기열 구조와 다르다.')
para('Extreme에서 V3와 Fusion의 완료율 차이는 +25.52%p이며 대응 차이의 95% 신뢰구간은 +21.70~+29.34%p다. 336개 양측 대응 t 검정에 Holm 보정을 적용한 뒤에도 p<0.001이었다.')
page('09   COMMUNICATION','통신량은 왜 줄었나')
table([['Extreme · 시드 평균','Fusion','V3'],['총통신량','32,622 B','14,769 B'],['시뮬레이션 실행 시간','254.90초','115.69초'],['실행 초당 통신량','126.91 B/s','127.07 B/s'],['안내판당 통신량','2,718.52 B','1,230.73 B'],['완료 인원당 통신량','169.13 B','52.12 B'],['공통 첫 20초','2,400 B','2,400 B'],['미완료 벌점 포함 대피 시간 PET','108.62초','52.57초'],['1인당 위험 노출','71.92초','12.91초']],[262,122,118])
title('총량과 전송 속도')
para('총통신량은 54.7% 줄었지만 실행 초당 전송량은 거의 같았다. 에피소드가 빨리 끝난 효과가 크다. 시드별로 실제 실행 초, 안내판 12개, 완료 인원으로 나눈 뒤 평균했다. PET는 미완료자에게 300초를 적용한 개인별 평균이다.')
title('재전송과 확인 응답 비용')
para('송신 시도마다 32 B, 수신마다 ACK 8 B로 계산했으며 재전송과 중계도 송신에 포함했다. ACK의 별도 손실·지연은 모델링하지 않았다. 고정 센서 고장과 매초 동일한 송신량, 20초 지연으로 첫 20초 동안은 ACK가 없으므로 로그의 송신 건수로 공통 구간을 계산했다.')
para('공통 구간은 수신이 시작되기 전의 제한된 비교다. MQTT 실측 JSON 크기와 시뮬레이션 바이트 가정은 서로 다르다.')
page('10   REPLAY','같은 시드에서 대피 과정을 재생했다')
pic(10)
title('재현 테스트 200회')
para('Normal, Moderate, Severe, Extreme, Long에서 B3, M3C, Fusion, V3를 각 10개 시드로 재생했다. 발화 위치, 초기 인원 배치, 이동 속도, 센서 고장과 네트워크 설정이 일치했다. 실행 시간과 메모리 등을 제외한 저장 결과 200건이 일치했다.')
para('재생 시드는 150001~150007과 150037, 150050, 150057이다. 실패 사례를 의도적으로 포함해 위 그래프는 전체 모집단 추정용이 아니다. 시연은 완료율 차이가 중앙값에 가장 가까운 150007을 골랐다.')
title('실시간 MQTT 시연 점검')
para('맥 한 대에서 Mosquitto와 독립 프로세스를 실행했다. 정상 수신은 60/60건, Agent 하나 중단 시 38/57건, 중앙 판단 프로세스 중단 시 57/57건이었다. 브로커 중단 중 새 수신 없이 캐시 판단 30회를 기록했고 재시작 후 약 0.43초 만에 세 Agent가 다시 수신했다.')
para('한 번의 시연 확인 결과다. 실제 센서나 물리적 안내판에서 전체 경로 시스템을 시험한 결과는 아니다.')
page('11   FAILURES','대피가 끝나지 않은 세 사례')
pic('failure.png')
table([['시드','발화','폐쇄','남은 구역과 인원','재방문 인원'],['150037','C7 C2 C4','E1 E3','J11 119명 · C7 19명','91명'],['150057','C5 C6 C0','E0 E2','J4 90명 · C4 40명','19명'],['150050','C1 C6 C2','E0 E1','J3 55명 · C3 40명','14명']],[81,87,69,169,92])
para('100개 중 6개 시드에서 미완료자가 발생했다. 위 세 사례는 발화한 연결 통로와 인접 교차점에 인원이 집중됐다. 재방문은 미완료자의 전체 이동 이력에서 같은 노드가 다시 나타난 경우다.')
para('망은 건물 좌우 두 열 사이에서 분리됐다. 세 사례 모두 열린 출구로 연결되는 물리적 경로는 있었으나 300초 시점에 위험 임계값 미만인 열린 출구는 없었다. 더 이른 시점의 대안까지 없었다고 단정할 수 없다.')
page('12   LIMITS','연구 한계와 결과 해석')
title('평균과 최악의 시나리오')
para('Extreme 평균 완료율은 98.76%지만 최저는 54%였다. 현장 진입 거절을 즉시 감지한다고 가정했으며 망이 완전히 분리되면 다른 구역의 폐쇄 상태를 전달할 수 없다. 시뮬레이션 결과는 실제 화재 대피 안전을 보증하지 않는다.')
title('달성하지 못한 목표')
para('경로 순환 인원은 42.60명에서 28.57명으로 32.9% 줄어 목표 50%에 못 미쳤다. 대체 가능한 안전 경로가 있는 결정 중 위험 방향을 선택한 비율은 1.75%에서 2.78%로 증가했다. 해당 차이는 Holm 보정 p=1로 유의하지 않았다.')
title('감사 과정에서 복구한 지표')
para('최초 이동 기록 누락으로 회피 가능 위험 경로율이 모델 선별에 반영되지 않았다. 구성 고정 후 재생으로 복구했고 기존 대피 지표 7개의 일치를 확인했다. 복구값으로 모델을 다시 선택하지 않았다.')
title('재현성의 경계')
para('저장된 가중치 및 주요 실행 파일의 해시와 설정을 확인하고 평균·표준편차·신뢰구간 384행, 대응 비교 336행을 검산했다. 동일 맥의 재현 결과이며 기기와 라이브러리가 달라지면 판단 시간은 달라질 수 있다.')
title('향후 연구')
para('센서 오판과 폐쇄 감지 지연을 포함한 실제 기기 검증, 고립 구간에서의 안내 신뢰성 평가가 남는다. 동일한 경로 규칙에서 M3C 대비 신규 AI의 독립적 우수성은 확인하지 못했다.')
page('13   REFERENCES','자료 출처와 검증 기록')
for title_,desc,url in [
('01   NIST Room Data','초기 발화 패턴에 사용한 실내 화재 실험 자료','https://www.nist.gov/el/fire/engineered-fire-safety/data-smoke-alarm-performance'),
('02   Forschungszentrum Jülich','초기 보행 속도 보정에 사용한 병목 통과 궤적','https://www.fz-juelich.de/en/jsc/downloads/trajectories-bottleneck-pedestrian-dyn'),
('03   TabM','Gorishniy 외, TabM · Advancing Tabular Deep Learning with Parameter-Efficient Ensembling','https://arxiv.org/abs/2410.24210'),
('04   NIST Technical Note 1455-1','주택 화재 경보기 연구 참고 자료. 초기 학습용 데이터와 구분했다.','https://doi.org/10.6028/NIST.tn.1455-1r2007'),
('05   AEGIS 프로젝트','기존 프로젝트 저장소. 제출용 검산 파일과 영상은 별첨으로 제공한다.','https://github.com/yeongwookung07-eng/--')]:
    title(title_);para(desc,10);text(45,y,url,9,slate,'Helvetica');c.linkURL(url,(45,840-y,550,855-y));y+=33
title('결과 파일 찾기')
para('experiment/result/v3 아래에 실험 구성 freeze.json, 전체 통계 E23_stats.csv, 대응 검정 E23_paired.csv와 추가 대조 E20_control.csv를 보관했다. release 폴더에는 재현 기록 verification.csv, 통신량 bytes.csv, 사례별 고장 위치와 대체 경로 failures.json, 시연 영상 AEGIS.mp4가 있다.')
assert c.getPageNumber()==14
c.save()
