from pathlib import Path
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

root = Path(__file__).parent/'result/protocol'
from io import BytesIO
from subprocess import check_output
for key in ['regular','bold']:
    url = f'https://raw.githubusercontent.com/google/fonts/main/ofl/nanumgothic/NanumGothic-{key.title()}.ttf'
    font = check_output(['curl','-fsSL',url])
    pdfmetrics.registerFont(TTFont(key,BytesIO(font)))
c = canvas.Canvas(str(root/'AEGIS.pdf'),pagesize=(595,842))
c.setTitle('AEGIS | E01-E12 모델 비교 실험')
navy,teal,gray = '#142e48','#007973','#52687d'
raw = pd.read_csv(root/'raw_results.csv')
means = raw.groupby(['experiment_id','scenario_id','model']).mean(numeric_only=True)
page = 0


def text(x,y,s,size=11,color=navy,weight='regular',align=False):
    size = min(size,size*(510 if not align else 160)/max(1,pdfmetrics.stringWidth(s,weight,size)))
    c.setFont(weight,size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if align else c.drawString)(x,842-y,s)


def box(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,842-y-h,w,h,fill=1,stroke=0)


def start(tag,title,sub):
    global page
    if page:
        c.showPage()
    page += 1
    box(0,0,595,7,teal)
    text(42,41,'AEGIS    /    AIoT    +    EVACUATION',11,teal,'bold')
    text(553,41,tag,11,teal,'bold',True)
    text(42,91,title,25,navy,'bold')
    text(42,120,sub,12,gray)
    box(42,791,511,1,'#cbdbe5')
    text(42,812,'분산형 화재 대피 시스템     /     합성 시뮬레이션 평가',9,gray)
    text(553,812,f'{page:02d}   /   15',10,gray,'bold',True)


def table(headers,rows,y=151):
    widths = [151]+[360/(len(headers)-1)]*(len(headers)-1)
    for i,row in enumerate([headers]+rows):
        box(42,y,511,22,navy if not i else '#edf4f6' if i%2 else '#f7fafc')
        x = 42
        for j,(v,w) in enumerate(zip(row,widths)):
            text(x+w-10 if j else x+10,y+15,str(v),10,'#ffffff' if not i else navy,'bold' if not i else 'regular',bool(j))
            x+=w
        y+=22
    return y


def image(filename,y,h):
    img = ImageReader(str(root/filename))
    w0,h0 = img.getSize()
    w = min(510,h*w0/h0)
    c.drawImage(img,(595-w)/2,842-y-w*h0/w0,width=w,height=w*h0/w0)


def notes(*lines):
    box(42,655,511,111,'#e9f5f3')
    text(55,679,'결과 해석',11,teal,'bold')
    for i,line in enumerate(lines):
        text(55,701+18*i,line,10.3)


def systems(exp,case,methods,title,sub,figure,lines):
    start(exp,title,sub)
    rows = []
    for m in methods.split():
        a = means.loc[exp,case,m]
        rows.append([m,f'{100*a.ecr:.2f}',f'{a.pet:.2f}',f'{a.hazard_exposure:.3f}',
                     f'{100*a.unsafe_routing:.2f}',f'{a.transmitted_bytes/1000:.1f}'])
    y = table(['방법','완료 %','PET 초','노출 초','위험 %','kB'],rows)
    image('figures/'+figure+'.png',y+15,625-y)
    notes(*lines)


start('EXPERIMENTS   /   V2','통신 장애 속 화재 대피, 무엇이 달라졌나','12개 실험에서 위험 예측, 메시지 선택, 분산 안내의 효과를 비교했다.')
image('E12_route.png',147,284)
text(42,468,'극한 장애에서 Fusion의 대피 완료율은 68.57%였다.',18,navy,'bold')
text(42,496,'기존 분산형 B3보다 6.92%p 높았다. 같은 조건에서 31.43%는 300초 안에 대피하지 못했다.')
text(42,526,'30개 공통 시드   /   13,320회 고유 실행   /   동일 설정 재사용 포함 15,000행',12,teal,'bold')
text(42,557,'실험 단위는 한 건물의 대피 에피소드다. 위험 예측은 별도 테스트 36,000건으로 평가했다.')
text(42,580,'대표 영상은 시간 순서대로 장애가 발생하는 시나리오의 대응 PET 차이가 중앙값에 가까운 사례다.')
notes('B3는 마지막 수신값, M1은 부스팅, M3는 TabM 평균을 사용한다.',
      'FULL은 TabM과 학습 전송 정책 및 예측 편차를 사용한다. Fusion은 경로의 위험 확률에 M1을 쓴다.',
      '실제 건물이나 화재 안전 인증으로 일반화할 수 없는 가상 환경의 결과다.')
start('E01','위험 예측은 부스팅의 재현율이 가장 높았다','미수신 시 기존 예측기는 학습 분할의 위험 비율을 사용했다. 분류 기준은 0.5다.')
d = pd.read_csv(root/'E01.csv')
d = d[(d.scenario=='All')&~d.model.str.startswith('K')]
table(['모델','재현율','F1','PR-AUC','Brier','ECE'],[[r.model,*[f'{v:.3f}' for v in (r.recall,r.f1,r.pr_auc,r.brier,r.ece)]] for r in d.itertuples()])
image('figures/pr.png',348,280)
notes('M1은 마지막 관측 대비 재현율이 40.2%p 높았다. M1과 M3 모두 내부 목표 95%에는 미달했다.',
      '부스팅과 TabM은 저장된 검증 체크포인트를 사용했다. 로지스틱 회귀, RF, MLP는 학습 분할로 적합했다.',
      'MLP는 설정한 40회 반복에서 수렴 경고가 발생했다. 모델 간 차이는 이 설정에 한정된다.')
systems('E02','30','B3 B4 M1 M3 M3U Oracle','30초 지연에서 M1의 PET가 가장 짧았다',
        '200명, 손실 및 고장 0%, 예산 100%. 그래프의 위험 안내율은 0~1 비율이다.','E02_unsafe_routing',
        ['위험 안내는 다음 구역의 예상 진입 시간에 발생한 실제 위험을 사후 판정했다.',
         'B4는 변화율을 연장한다. Oracle은 미래를 제외한 현재 상태를 모두 알고 경로를 결정한다.',
         '모든 방법이 완료율 100%였다. 짧은 대피 시간과 적은 노출 때문에 차이의 절대 크기가 작다.'])
systems('E03','1','B0 B2 B3 M1 M3 FULL Oracle','패킷을 모두 잃어도 지역 판단은 계속됐다',
        '손실률 100% 조건에서 전달 성공 건수는 0이다. 지연 0초, 센서 정상, 출구 4개다.','E03_ecr',
        ['FULL은 지역 센서와 건물 구조를 이용했다. 이 조건에서는 선택적 통신의 효과를 분리할 수 없다.',
         'B0는 고정 안내, B2는 중앙집중형이다. B2가 수신에 실패하면 건물 구조에 따른 최단 경로를 쓴다.',
         '독립 손실과 5초 단위 연속 손실을 구분했다. 시도한 패킷은 손실돼도 통신량에 포함했다.'])
systems('E04','0.25','Random RR Periodic Highest Event Age Learned','예산 25%에서 전송 정책별 성능은 비슷했다',
        'TabM 위험 예측을 고정하고, 같은 시간대의 후보 수에 예산 비율을 곱해 내림했다.','cost_hazard_exposure',
        ['학습 정책의 평균 통신량은 예산 100%에서 115.2 kB, 25%에서 28.5 kB로 75.2% 줄었다.',
         '예산 25%에서 모든 방법이 전원 대피했다. 평균 PET는 주기 전송 18.62초, 학습 정책 18.72초였다.',
         '여기서 통신 절감 효과와 학습 정책 고유의 이득은 구별해야 한다.'])
start('E05','순위 모델은 유용한 메시지를 더 자주 골랐다','독립 상태 1,000개에서 30건씩 평가했다. 아래는 30초 동안 안내를 고정한 결과다.')
msg = pd.read_csv(root/'E05.csv')
table(['방법','P@3','NDCG@3','Spearman','Regret'],[[r.policy,*[f'{v:.4f}' for v in (r.precision,r.ndcg,r.spearman,r.regret)]] for r in msg[(msg.horizon==30)&(msg.k==3)].itertuples()])
image('figures/E05_ndcg.png',295,290)
notes('score는 쌍별 순위 모델, prediction은 회귀기다. NDCG와 Precision은 양의 가치가 있는 391개 그룹 기준이다.',
      '각 시점의 실제 전달 전후 비용 차이를 정답으로 썼다. Regret은 개별 가치 합을 기준으로 계산했다.',
      '회귀 R²는 0.008이다. 절대 가치 예측력은 낮고, 상위 3개 선택의 후회 비용은 회귀기가 더 낮았다.')
systems('E06','spatial-0.5','B3 B4 M1 M3 FULL','화재 주변 센서 절반이 고장 난 조건',
        '무작위, 화재 인접, 값 고정, 잡음, 간헐 고장을 0~50% 범위에서 비교했다.','faults',
        ['센서 고장은 정보가 생성되는 단계에서 적용했다. 값 고정은 최초 관측을 새 시각으로 반복 송신한다.',
         '간헐 고장은 5초마다 상태가 전환된다. 잡음은 지정 센서의 열과 연기 지수에 추가한다.',
         '전원 대피한 경우에도 위험 노출과 미탐률은 달라질 수 있다.'])
systems('E07','10','StaticFallback LastRoute B5 M1 FULL','서버 중단과 대피 완료는 다른 지표다',
        '시작 10초 후 서버 중단. 점선은 장애 시각이며 그래프는 누적 대피 인원 평균이다.','E07_evacuated',
        ['중앙 경로 갱신 가용률은 고정 안내 전환 24.2%, 마지막 안내 유지 23.7%였다. 분산 방식은 100%였다.',
         '중앙 경로 갱신이 멈춰도 대체 안내로 대피를 계속했다. 이 조건에서 완료율 차이는 없었다.',
         '60초 및 120초 중단은 대피가 이미 끝난 실행이 있으므로 조기 중단과 구별해야 한다.'])
start('E08','TabM 분산은 오분류와 함께 증가했다','검증 기준으로 저장한 K별 체크포인트를 같은 테스트 행에 적용했다.')
size = pd.read_csv(root/'E11.csv').set_index('model')
allmodels = pd.read_csv(root/'E01.csv').query('scenario=="All"').set_index('model')
table(['예측기 수','F1','Brier','ECE','평균 ms'],[[str(k),*[f'{v:.4f}' for v in [*allmodels.loc['M3' if k==8 else f'K{k}', ['f1','brier','ece']],size.loc[f'TabM-{k}','mean_ms']]]] for k in [1,4,8,16,32]])
image('figures/uncertainty.png',309,295)
notes('K=8에서 분산 상위 20%의 오류율은 29.6%, 하위 20%는 0%였다. 오류 탐지 AUROC는 0.867이다.',
      '불확실성 가중치를 0에서 1로 바꾸자 평균 PET가 18.77초에서 18.82초로 늘었다.',
      '오류 식별 성능만으로 경로 비용에 편차를 더하는 전략의 이득을 결론낼 수 없다.')
systems('E09','Severe','B3 M1 M2 M3 M1C M3C M3U FULL Fusion','구성 요소별 기여도는 조건에 따라 달랐다',
        '손실 70%, 지연 15초, 고장 30%, 예산 25%. C는 학습 전송, U는 불확실성 비용이다.','E09_pet',
        ['M1의 PET는 18.88초였다. M3와 M3C 모두 19.06초로 이 조건에서는 선택적 통신의 추가 이득이 작았다.',
         'M2는 마지막 관측과 학습 전송을 사용했다. M2와 M1C는 전송 입력의 위험값을 교체하고 분산을 0으로 뒀다.',
         '예산이 100%이면 모든 패킷을 보내므로 메시지 선택 정책의 차이가 생기지 않는다.'])
systems('E10','two_exits','B3 M1 FULL','출구 2개 폐쇄가 일반화 실험의 약점이었다',
        '기본 지도 대비 연결 변경, 인원 증가, 출구 폐쇄, 연속 손실과 센서 장애를 비교했다.','E10_ecr',
        ['FULL은 기본 조건 100%에서 두 출구 폐쇄 시 85.53%로 떨어졌다. B3는 같은 조건에서 82.50%였다.',
         '지도 B와 C는 서로 다른 복도 연결 두 개를 제거했다. 낮은 순응률에서는 절반 확률로 고정 안내를 쓴다.',
         '300명과 복수 화재는 학습에도 포함된 조건이므로 강건성 평가로 해석한다.'])
start('E11','통합 판단 시간과 모델 단독 추론을 구분했다','CPU 단일 스레드, 준비 100회 후 1,000회 측정. 시간 단위는 밀리초다.')
table(['방법','평균','P50','P95','P99'],[[n,*[f'{v:.4f}' for v in size.loc[n,['mean_ms','p50','p95','p99']]]] for n in ['M1','M2','Rank','MLP','RF','TabM-8','FULL']])
text(42,380,'센서와 안내판 수에 따른 위험 예측 일괄 처리',16,navy,'bold')
rows = [[n,*[f'{v:.3f}' for v in size.loc[n,['mean_ms','p95','p99']]]] for n in size.index if n.startswith('risk_batch')]
table(['안내판 x 센서','평균','P95','P99'],rows,403)
notes('FULL은 안내판 12개와 센서 30개, 예산 25%에서 관측부터 경로 갱신까지 측정했다. 50ms 초과는 0회다.',
      '확장 실험은 TabM 입력 행 수를 늘린 추론 부하 측정이다. 실제 건물 확장과 기기별 통신 지연은 포함하지 않았다.',
      '메모리는 프로세스 누적 최대치다. 이 기기에서 측정한 결과를 실물 IoT 기기 성능으로 해석할 수 없다.')
systems('E12','Severe','B0 B1 B2 B3 B5 M1 M3 FULL Fusion','심각 단계에서는 FULL의 평균 완료율이 가장 높았다',
        '200명, 손실 50%, 지연 10초, 고장 30%, 예산 25%, 발화점 2개, 출구 1개 폐쇄, 서버 중단.','E12_ecr',
        ['FULL과 B3의 완료율 차이는 +0.83%p다. 대응 부트스트랩 95% 구간은 -0.92~+2.67%p로 0을 포함한다.',
         'B1은 인접 출구의 폐쇄 상태를 반영하는 최단 경로다. B5는 규칙으로 전송 순서를 정한다.',
         '정상 단계에서는 전 모델의 완료율이 100%였다. 비교 그래프는 장애 수준과 시간 순서형 시연을 함께 표시한다.'])
systems('E12','Extreme','B0 B1 B2 B3 B5 M1 M3 FULL Fusion','극한 단계에서는 Fusion의 평균 노출이 가장 낮았다',
        '300명, 손실 70%, 지연 20초, 고장 50%, 예산 10%, 출구 2개 폐쇄, 서버 중단 및 망 분리.','E12_hazard_exposure',
        ['Fusion과 B3의 완료율 차이는 +6.92%p, 대응 95% 구간은 +3.26~+10.56%p였다. Holm 보정 p=0.027.',
         '노출 시간은 1인당 18.79초 줄었다. 대응 95% 구간은 -28.09~-9.74초, 보정 p=0.014다.',
         '이는 B3와의 비교다. Fusion과 FULL 사이의 순위를 통계적으로 확정하지 않는다.'])
start('METHODS','해석 기준과 재현 방법','표의 대피 결과는 동일한 30개 시드에 대한 평균이다. PET와 위험 노출은 1인당 초 단위다.')
for i,(head,lines) in enumerate([
    ('실험 설계',['단층 건물에 센서 30개, 안내판 12개, 출구 4개를 배치했다. 1초마다 갱신하고 최대 300초까지 관찰했다.',
              '3개 시드의 기본 검사, 10개 시드의 예비 실험, 50001~50030 시드 본 실험 순으로 진행했다.']),
    ('성과와 한계',['PET는 미완료자에게 300초를 적용한다. 노출은 이동 중 출발 구역에 귀속한다. 위험 판정은 열과 연기 평균 0.6이다.',
               '폐쇄 출구 지시와 출구 앞 반복 이동은 대피 지연을 키운다. 안내판이 방향을 내지 않은 경우는 별도로 기록한다.']),
    ('통계와 비용',['대응 차이는 동일 시드 간 차이의 평균이다. 부트스트랩 3,000회와 양측 대응 t 검정, 실험·지표별 Holm 보정을 썼다.',
               '통신량은 데이터 32바이트와 수신 확인 8바이트를 가정한다. 동기화와 재전송은 구현하지 않았다.']),
    ('시연과 자료',['영상은 B3와 FULL의 PET 차이가 중앙값에 가까운 시드 50012다. 300초를 5배속으로 재생한다.',
               '2~24초에 발화, 센서 고장, 서버 중단, 출구 폐쇄, 예산 축소, 추가 위험, 망 분리를 순차 적용했다.']),
    ('결과 위치',['raw_results.csv에 실행별 측정값, summary.csv에 평균과 표준편차, paired.csv에 대응 차이와 검정을 저장했다.',
               'E01, E05, E08, E11 표는 개별 모델과 메시지 검증 자료다. E12.mp4와 figures 폴더에서 시연과 그래프를 확인할 수 있다.'])]):
    y = 168+i*95
    text(42,y,head,15,teal,'bold')
    for j,line in enumerate(lines):
        text(42,y+23+18*j,line,10.5)
notes('실행 모듈은 experiment.protocol, protocol_models, protocol_values, protocol_summary, protocol_replay, protocol_plots다.',
      '모델 식별 해시와 설정은 model_config.yaml, experiment_config.yaml에 있다.',
      '실측 화재 인증용 기준과 분리된 가상 실험이며 실제 이동 행동, 공간별 연기 물리, 장치 전력은 검증 범위 밖이다.')
c.save()
