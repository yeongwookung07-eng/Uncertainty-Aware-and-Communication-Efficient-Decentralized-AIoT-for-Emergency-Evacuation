"""streamlit run experiment/final_dashboard.py"""
from pathlib import Path
import streamlit as st
import pandas as pd
import json,time
root=Path(__file__).parent/'result/v3'
d=root/'release'
st.set_page_config(page_title='AEGIS | 대피 비교',layout='wide')
st.title('AEGIS   /   분산형 AIoT 화재 대피')
demo,live,results=st.tabs(['대피 과정 재생','실시간 MQTT','독립 평가'])
with demo:
    st.caption('Extreme · 시드 150007 · 동일한 초기 조건의 재현 기록 · 장애는 시작 시점부터 적용')
    st.video((d/'AEGIS.mp4').read_bytes())
with live:
    st.caption('로컬 센서 1개와 Agent 3개 · 실험용 신호 · 새 점검은 python3 -B -m experiment.demo_mqtt')
    @st.fragment(run_every=.5)
    def display():
        path=d/'mqtt/live.json'
        if not path.exists() or time.time()-path.stat().st_mtime>2:
            st.info('실시간 송신이 종료됐거나 연결을 기다리는 중입니다.')
            if (d/'mqtt/E22.json').exists():
                st.caption('마지막 시연 점검 기록')
                st.dataframe(json.loads((d/'mqtt/E22.json').read_text()))
            return
        v=json.loads(path.read_text())
        st.write('현재 단계',v['phase'],'중앙 서버','실행' if 'server' in v['running'] else '정지')
        for c,n in zip(st.columns(3),'ABC'):
            with c:
                r=v['agents'].get(n)
                st.subheader('Agent '+n)
                if n not in v['running']:st.error('프로세스 중단')
                elif not r:st.info('수신 대기')
                else:
                    if not r['online'] or r['age_ms']>500 or 'sensor' not in v['running']:st.warning('미수신 · 저장값 사용')
                    else:st.success('수신 중')
                    st.metric('위험 확률',f"{r['risk']:.1%}")
                    st.write(r['sign'],f"관측 경과 {r['age_ms']:.0f} ms")
    display()
with results:
    z=pd.read_csv(root/'E23_means.csv')
    env=st.selectbox('환경',['Extreme','Severe','Long','Moderate','Normal','Average'])
    st.dataframe(z[z.env==env].set_index('model').drop(columns='env').round(4))
    st.caption('ecr 및 avoidable은 0~1 비율 · pet 및 hazard_exposure는 초 · inference_ms는 밀리초')
    st.image(str(d/'failure.png'))
