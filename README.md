# AEGIS

**통신 장애 환경에서 정보 신뢰도와 선택적 통신을 활용한 분산형 AIoT 화재 대피 시스템**

*Uncertainty-Aware and Communication-Efficient Decentralized AIoT for Emergency Evacuation*

화재로 센서와 통신망이 손상될 때, 스마트 안내판은 어떤 정보를 믿고 어떤 메시지를 먼저 보내야 할까? AEGIS는 이 질문을 가상 대학 건물에서 실험하는 AIoT 프로젝트다. 센서는 온도·연기·인원·출구 상태를 측정하고, 각 안내판은 자신이 확보한 정보로 다음 대피 방향을 정한다.

## 공모전 최종본

팀장 궁영우 · 팀원 김준호

[최종 보고서 10쪽](doc/AEGIS_최종보고서.pdf) · [90초 비교 영상](experiment/result/v3/release/AEGIS.mp4) · [결과표](experiment/result/v3/E23_means.csv) · [재현 검증 200건](experiment/result/v3/release/verification.csv) · [실패 사례](experiment/result/v3/release/failures.json)

![시드 150007 대피 화면](experiment/result/v3/release/preview.png)

V3는 TabM과 Listwise 메시지 선택에 EP6 긴급 중계와 R5 경로 규칙을 결합한다. E23의 Extreme 100개 시드에서 Fusion 완료율은 73.24%, V3는 98.76%였다. 추가 대조에서 기존 M3C에 경로 규칙만 적용해도 완료율이 72.47%에서 95.56%로 올랐고, 신규 시드 100개(E25)에서 같은 보호와 경로 규칙을 적용하면 M3C 99.00%, V3 98.45%로 유의한 차이가 없었다. 신규 모델만의 우위는 확인되지 않았다. 합성 환경의 연구용 결과이며 실제 대피 안내에 사용할 수 없다.

### 시연

검증 환경은 macOS, Python 3.14다. Mosquitto가 PATH에 있어야 한다. 아래 두 번째 명령으로 대시보드를 열고 별도 터미널에서 세 번째 명령을 실행한다. MQTT는 로컬 임시 포트에서 시작해 자동 종료한다. 영상은 저장한 재생 기록이며 실시간 탭만 실제 MQTT를 사용한다.

```sh
python3 -m pip install -r experiment/requirements.txt
python3 -m streamlit run experiment/final_dashboard.py
nice -n 12 python3 -B -m experiment.demo_mqtt
```

### 저장된 결과 검산과 재현

```sh
python3 -B -m experiment.release_audit
nice -n 12 python3 -B -m experiment.check_final
python3 -B -m experiment.release_graphs
python3 -B -m experiment.demo_video
python3 -B -m experiment.release_pdf
```

첫 명령은 기존 통계와 분할을 대조한다. 두 번째 명령은 매 실행마다 E23의 선별된 200건을 재생한다. 시드 150001~150007, 150037, 150050, 150057을 사용한다. 저장된 freeze.json과 가중치 및 데이터가 필요하다. 영상 재생성은 FFmpeg의 libopenh264 인코더와 맥의 Apple SD Gothic Neo, PDF는 AppleGothic.ttf가 필요하다. PDF용 한글 글꼴은 AEGIS_FONT로 지정할 수 있다.

[실험별 결과와 한계](experiment/result/v3/RESULTS.md) · [통신량 분해](experiment/result/v3/release/bytes.csv) · [450회 대조 실험](experiment/result/v3/E20_control.csv) · [검증 기록](experiment/result/v3/release/README.md)

기존 E01~E23을 새로 돌릴 필요가 없다. 아래에는 초기 설계와 학습 과정을 보존했다.

## 해결하려는 문제

| AIoT 환경의 문제 | AEGIS의 접근 |
|---|---|
| 중앙 서버에 연결할 수 없으면 동적 안내가 중단된다. | 12개 안내판이 지역 관측값과 이웃에게 받은 메시지를 각각 보관하고 경로를 계산한다. |
| 마지막으로 받은 정상 신호가 오래됐을 수 있다. | 정보 경과 시간(AoI)과 예상 이동 시간(ETA)을 함께 이용해 도착 시점의 위험을 예측한다. |
| 센서가 응답하지 않으면 해당 구역의 위험을 판단하기 어렵다. | 미수신 여부, 주변 온도와 연기, 관측된 위험 지점까지의 거리를 사용한다. |
| 전송 용량이 줄면 모든 센서 정보를 보낼 수 없다. | 출구 폐쇄와 위험 경보에 우선권을 주고, 대피 결과를 개선할 가능성이 큰 메시지를 먼저 보낸다. |
| 가장 짧은 경로에도 화재와 병목이 생긴다. | 이동 시간, 위험 확률, 예측 편차, 혼잡도를 반영해 매초 Dijkstra 경로를 다시 계산한다. |

예를 들어 지금이 100초이고 센서의 마지막 측정 시각이 80초라면 정보는 이미 20초 전의 것이다. 그 구역까지 15초가 걸리는 사람에게 필요한 판단은 **115초에 그곳이 위험할 확률**이다.

## 세 모델이 함께 작동하는 방식 (초기 v2 설계)

> 아래 표는 v2 설계다. 최종 V3는 위험 예측에 TabM, 메시지 선택에 Listwise 순위 모델을 쓰고, 분산에 경로 벌점을 주는 방식은 완료율을 높이지 못해 제외했다. 최종 구성은 [최종 보고서](doc/AEGIS_최종보고서.pdf) 3장을 따른다.

| 역할 | 학습 방법과 출력 | 안내판에서의 사용 |
|---|---|---|
| Model 1 · Risk Prediction | 히스토그램 기반 그래디언트 부스팅 분류기가 도착 시 위험 확률을 추정한다. | 경로별 위험 비용의 기초가 된다. |
| Model 2 · Communication Value | 부스팅 회귀기가 전송 가치를 추정하고, 쌍별 분류기가 같은 시점의 두 후보 중 어느 쪽이 더 유용한지 학습한다. | 경보 우선순위 다음으로 쌍별 승률을 사용하고 동률이면 회귀값을 사용한다. |
| Model 3 · TabM | 동일한 위험 정답으로 학습한 8개 출력의 확률 평균과 분산을 구한다. | 평균과 분산을 Model 2에 제공하고, 표준편차를 Model 1의 확률에 더해 경로 비용을 조정한다. |

각 초에 지역 관측 → 전송 후보 평가 → 예산 범위 내 전송 → 수신 정보 갱신 → 안내 방향 갱신 → 보행자 이동 순으로 진행한다. 통신이 완전히 끊기면 마지막 수신 정보와 지역 관측에 의존한다. 안내 방향은 각 안내판이 계산하고, 네트워크 예산은 시뮬레이터가 전체 링크에 공동 적용한다.

## 실행

Python 3.14에서 검증했다. 프로젝트 루트에서 다음 명령을 실행한다.

```bash
python3 -m pip install -r experiment/requirements.txt
python3 -m experiment.run_environment --policy AEGIS-v2 --people 150 --loss 0.5 --delay 3 --budget 0.25 --failure 0.3 --server-down
```

[실행 결과](experiment/result/environment_latest.csv)는 실행할 때마다 갱신된다. J0~J11은 각 안내판이 지시하는 다음 구역이다. 시뮬레이션은 전원 대피 또는 300초 경과 시 종료한다.

- B0~B5는 고정 안내, 최단 거리, 중앙집중형, 분산형, 규칙 기반 전송, 선형 예측이다.
- AEGIS, AEGIS-TabM, AEGIS-DualTabM은 초기 모델 조합이다. AEGIS-v2는 위 세 역할을 동시에 실행한다.

## 가상 건물과 데이터

단층 대학 건물에 강의실 12개, 복도 8개, 교차로 12개, 출구 4개, 센서 30개와 안내판 12개를 배치했다. 특정 건물의 실제 도면과 물리 화재 시험을 대체할 수 없는 연구용 시뮬레이션이다.

초기 학습에는 NIST 실내 화재 실험과 Jülich 병목 보행 궤적을 가공해 사용했다. v2는 분산 실행 환경과 학습 환경의 차이를 줄이기 위해 시뮬레이터의 합성 화재 확산과 안내판별 관측을 사용한다. [초기 데이터 설명](data/README.md) · [NIST](https://www.nist.gov/el/fire/engineered-fire-safety/data-smoke-alarm-performance) · [Jülich](https://www.fz-juelich.de/en/jsc/downloads/trajectories-bottleneck-pedestrian-dyn) · [TabM 논문](https://arxiv.org/abs/2410.24210)

| v2 데이터 | 학습 | 검증 | 테스트 |
|---|---:|---:|---:|
| 위험 예측 | 120,000행 | 24,000행 | 36,000행 |
| 메시지 비교 | 12,000건 | 2,400건 | 3,600건 |

위험 정답은 도착 시 가상 열과 연기 지수의 평균이 0.6 이상인지로 정한다. 학습에는 무화재, 정상 통신, 지연, 고장, 급격한 확산, 복합 장애가 포함된다. 테스트에는 건물 연결과 발화 위치, 확산 속도가 함께 달라지는 조건도 포함한다.

Model 2는 독립 시나리오에서 동일 시점의 후보 12건을 평가한다. 한 메시지의 전달 여부만 바꾸고 안내 방향을 18초간 유지해 비교한다. 비용은 초기 잔류 인원 N에 대해 J = (5 × 미완료 인원 + (3 × 위험 노출 인초 + 잔류 인초) / 18) / N으로 고정한다. 정답은 미전달 비용에서 전달 비용을 뺀 값이다. 양수일수록 전달 이익이 크다. 여러 메시지를 동시에 보낼 때의 상호작용은 이 정답에 포함되지 않는다.

## 학습 재현과 누출 점검

가중치와 입력 데이터가 제공된 경우 아래 마지막 명령으로 검증할 수 있다. 전체 재학습은 위에서부터 순서대로 실행한다. 초기 비교용 가중치는 model 폴더에서 읽는다.

```bash
python3 -m experiment.distributed_data
python3 -m experiment.train_distributed
python3 -m experiment.paired_messages
python3 -m experiment.train_priority
python3 -m experiment.evaluate_distributed
python3 -m experiment.audit_v2
```

- 위험 예측의 학습·검증·테스트 시드는 각각 10000, 15000, 17000에서 시작하며 메시지 데이터는 20000, 23000, 26000에서 시작한다. 각 분할은 1000, 200, 300개 시나리오다. 시드, 구역 ID, 지도 이름과 미래 정답은 입력에서 제외한다.
- TabM은 학습 분할의 평균·표준편차만 사용한다. 각 출력의 BCE 평균을 최적화하고 검증 세트의 결합 확률 로그 손실로 체크포인트를 선택한다. K=1, 4, 8, 16, 32를 각각 학습했다. 분산 계산에는 사전 지정한 K=8을 사용한다.
- 메시지 입력에는 독립 시나리오의 TabM 예측을 사용한다. 수신 정보 경과 시간은 즉시 수신 확인을 가정한다. 센서 가용성은 최근 수신 여부로 추정한다. 경로 사용량은 해당 구역의 누적 안내 요청, 대체 경로 수는 인접한 통행 후보 수로 근사한다.
- [검사 코드](experiment/audit_v2.py)는 데이터 분할, 정규화, 전달 비용 차이, 저장된 예측과 재추론 결과를 대조한다. 관측을 고정하고 숨겨진 온도·연기·인원·고장·폐쇄 상태를 바꿔 입력 불변성도 확인한다.

## v2 검증 결과

동일한 분산 테스트 36,000행에서 위험 확률 0.5를 분류 기준으로 사용했다.

| 모델 | ROC-AUC | 재현율 | F1 | 미수신 시 재현율 | Brier |
|---|---:|---:|---:|---:|---:|
| 초기 부스팅 | 0.840 | 59.0% | 0.720 | 0.0% | 0.227 |
| Model 1 | 0.980 | 90.3% | 0.926 | 81.6% | 0.059 |
| Model 3 · K=8 | 0.976 | 89.1% | 0.918 | 79.1% | 0.065 |

Model 1의 학습·검증·테스트 정확도는 93.4%, 92.7%, 91.8%다. 테스트에서 항상 정상으로 판단하면 43.0%다. 전체 재현율은 내부 목표 95%에 미달했고, 미학습 환경에서 Model 1의 ECE는 0.132로 높아졌다. TabM 분산의 오류 탐지 AUROC는 0.867이다. 분산은 예측기 간 불일치를 나타내며 실제 오류 확률과 다르다.

메시지 테스트 300개 그룹 중 전달 이익이 양수인 후보가 있는 75개에서 NDCG@3은 온도순 0.160, 기존 모델 0.311, 쌍별 순위 모델 0.361이다(v2 기준. 최종 V3의 Listwise 결과는 최종 보고서 6장 참고). Precision@3은 선택한 세 건 중 이익이 양수인 비율이다. Spearman은 정답과 예측이 모두 변하는 그룹에서 계산한다. Regret은 동일한 패킷 수에서 최적 후보들의 가치 합과 선택한 후보들의 가치 합의 차이다.

메시지 회귀의 검증 MSE가 2회차에 가장 낮아 해당 모델을 저장했다. 테스트 3,600건 중 154건만 대피 비용이 달라졌다. 회귀 R²는 0.006이고 MAE는 0.00730으로, 항상 0을 예측할 때의 0.00595보다 높다. 메시지 가치의 절대 크기는 여전히 예측하기 어렵다.

[분류 지표](experiment/result/v2/classification.csv) · [학습 검사](experiment/result/v2/audit.csv) · [메시지 순위](experiment/result/v2/ranking.csv) · [메시지 회귀](experiment/result/v2/regression.csv) · [불확실성](experiment/result/v2/uncertainty.csv) · [학습 그래프와 예측값](experiment/result/v2/)

## 폴더 구성과 실험 범위

| 폴더 | 내용 |
|---|---|
| [data](data/) | 원본과 생성 데이터 |
| [doc](doc/) | 참고 자료와 초기 모델 설명 |
| [environment](environment/) | 화재, 센서, 통신, 보행자 시뮬레이션 |
| [experiment](experiment/) | 학습, 모델 통합, 평가 코드와 결과 |
| [model](model/) | 초기 가중치와 v2 체크포인트 |

기존 E1~E7은 정보 지연, 손실, 예산, 고장, 구성 요소별 기여도, 복합 재난, 일반화를 조건별 30회씩 총 5,370회 비교한 초기 버전 실험이다. v2에는 별도의 학습 검증과 통합 동작 검사를 실시했다. [초기 실험 조건](experiment/result/protocol.md) · [기존 결과](experiment/result/summary.csv)

## 추가 검증

[정확도·신뢰성 및 E24~E26 결과](experiment/result/v3/trust/README.md)에는 E23과 분리한 지연 시험, 동등 조건 비교, 위험 누락과 확률 보정 평가를 정리했다.
