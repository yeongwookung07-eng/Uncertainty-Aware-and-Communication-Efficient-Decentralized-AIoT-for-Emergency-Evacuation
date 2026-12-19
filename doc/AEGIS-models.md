# AEGIS 모델 학습과 실행

프로젝트 루트에서 실행한다. 학습 시 model의 가중치와 experiment/result의 평가표를 갱신한다.

```sh
python3 -m pip install -r experiment/requirements.txt
python3 -m experiment.risk
python3 -m experiment.value
python3 -m experiment.run_environment --policy AEGIS --budget .25 --server-down
python3 -m experiment.run_environment --policy AEGIS-TabM --budget .25 --server-down
```

## 도착 시점 위험 예측

온도, 연기, 위험 변화율, 관측 경과 시간, 손실률, 인원, 도착 예상 시간과 미수신 표시를 입력한다. 모델 1은 시나리오 단위 복원추출로 학습한 히스토그램 부스팅 분류기 5개의 평균을 사용한다. TabM은 공유 가중치로 만든 8개 출력의 평균을 쓴다. 검증 Brier 점수가 가장 낮은 TabM 체크포인트를 저장한다. 각 모델의 출력 표준편차는 예측 간 불일치 지표다. 경로 비용에는 평균에 표준편차를 더해 1로 제한한 값을 반영한다. 미수신 시 비교 알고리즘은 학습 위험 비율을 사용한다. 마지막 관측과 선형 추정의 점수는 보정되지 않은 연속 위험 지수다.

## 메시지 가치

새 시드 2001~3500을 학습 1000, 검증 200, 시험 300개로 분리했다. 기본 환경에서 화재를 5~64초 먼저 진행하고 각 상태에서 12건을 표본 추출한다. 동일한 지연 이후 한 건이 성공적으로 전달됐을 때와 누락됐을 때 수신 안내판의 경로를 계산한다. 이후 추가 통신 없이 18초 동안 안내 방향을 유지하고 이동과 화재를 진행한다. 방향이 같으면 동일한 결과를 재사용한다.

비용은 (5 × 미완료 인원 + (3 × 노출 인초 + 잔류 인초) / 18) / 시작 잔류 인원이다. 부스팅 회귀기는 미전달 비용에서 전달 비용을 뺀 값을 학습한다. 입력에는 기본 위험 모델의 예측과 편차가 포함된다. TabM 실행도 같은 회귀기를 공유한다. NDCG@3은 양의 가치가 있는 그룹만 대상으로 음수를 0으로 처리한다. top3_mean은 전체 그룹에서 선택한 3건의 개별 가치를 평균한다. 여러 건 동시 전달의 효과는 별도 측정이 필요하다.

## 통합

각 안내판은 자체 관측과 이웃의 수신 메시지로 매초 경로를 재계산한다. 전송 예산은 시뮬레이터에서 전체 링크에 공동 적용하며 폐쇄와 위험 경보를 먼저 처리한다. 서버 중단 시에도 분산 계산은 계속된다. 결과 CSV의 J0~J11은 다음 이동 노드다. 중앙 수집 데이터로 학습한 모델을 지역 관측에 적용하므로 risk.csv는 분산 대피 성능과 구별해 해석한다.

## 참고 논문

- [NIST 건물 화재 합성 센서 데이터 연구](https://www.nist.gov/publications/generating-synthetic-sensor-data-facilitate-machine-learning-paradigm-prediction-0)
- [Gorishniy et al., TabM, ICLR 2025](https://arxiv.org/abs/2410.24210)
