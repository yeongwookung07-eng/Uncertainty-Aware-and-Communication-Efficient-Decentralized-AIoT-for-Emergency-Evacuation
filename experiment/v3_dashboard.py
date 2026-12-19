"""streamlit run experiment/v3_dashboard.py"""
import json
from pathlib import Path
import streamlit as st

st.title('AEGIS · MQTT 통신 실험')
path=Path(__file__).parent/'result/v3/live.json'

@st.fragment(run_every=.5)
def monitor():
    if not path.exists():
        st.info('센서 프로세스를 기다리는 중입니다.')
        return
    data=json.loads(path.read_text())
    st.caption(f"MQTT-{data['phase']:02d} · 00은 준비 또는 실험 사이의 대기 구간입니다.")
    for col,(name,row) in zip(st.columns(3),sorted(data['agents'].items())):
        with col:
            st.metric(f'Agent {name} 위험 확률',f"{row['risk']:.1%}")
            if name not in data['running']:
                st.error('프로세스 정지')
            elif not row['online'] or row['age_ms']>500:
                st.warning('캐시 기반 판단')
            else:
                st.success('데이터 수신 중')
            st.write(f"신호 {row['sign']} · 관측 경과 {row['age_ms']:.0f} ms")
    st.caption('가상 데이터로 생성한 실험용 신호입니다. 종료 후에는 마지막 상태를 보여 줍니다.')
monitor()
