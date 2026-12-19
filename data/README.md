# AEGIS Part 2

프로젝트 루트에서 `python3 -B -m experiment.build_dataset`으로 generated를 재생성한다.

- [NIST TN 1947 Room Data](https://www.nist.gov/el/fire/engineered-fire-safety/data-smoke-alarm-performance) room.zip의 FFoam 15개 실험에서 T probe와 Obsc를 정규화하고 30~90초로 압축해 발화점에 적용했다. [Home Smoke Alarm 연구](https://doi.org/10.6028/NIST.tn.1455-1r2007)는 doc/TN1455.pdf에 보관했다.
- [Forschungszentrum Jülich 병목 궤적](https://www.fz-juelich.de/en/jsc/downloads/trajectories-bottleneck-pedestrian-dyn) bottleneck.txt의 180개 ID에서 연속 프레임 평균 이동량을 구해 분할별 중앙값 대비 상대 이동 시간을 산출했다.
- train, validation, test 순으로 NIST G1~3, G4, G5를 배정했다. 보행자 ID도 (ID-1) % 5 + 1 기준으로 같은 그룹에 배정했다. 시나리오 번호는 난수 시드다.

각 csv.gz는 B2 서버에서 1~40초 동안 센서 30개를 매초 조회한 합성 기록이다. 행 순서는 정답 시점 기준이다. 시계열 처리 시 scenario, sensor, second로 정렬한다. temperature는 모의 온도, smoke는 연기 지수, risk_delta는 센서의 직전 1초 위험도 변화, crowd는 인원, age는 마지막 수신 정보의 생성 후 경과 초다. 미수신은 빈칸이며 이전 수신값은 유지한다. delay(초), loss(손실 확률), budget(전송 허용 비율), outage(현재 단절)는 설정 정보다.

future_unsafe는 second + eta 초에 해당 위치의 실제 시뮬레이터 열·연기 평균이 0.6 이상이면 1이다. eta는 1, 3, 5, 10, 20초 중 표본 추출한 예측 간격이다. 41~60초는 정답 계산용으로 화재만 진행한다. 임계값은 모의 실험용이다. *_scenarios.csv는 고장 센서, 발화 위치 등 평가용 설정이므로 모델 입력에서 제외한다.
