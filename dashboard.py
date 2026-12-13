from pathlib import Path
import streamlit as st
from ui.report_loader import discover_runs, live_review
from ui.overview import overview, metric_page
from ui.evaluation import evaluation_page
from ui.details import details_page, export_page
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='TelCo-QA',layout='wide')
st.sidebar.title('TelCo-QA')
st.sidebar.caption('Telugu–English Dataset Quality Lab')
PAGES=['New Evaluation','Overview','M01 — Language & Script','M02 — Transliteration','M03 — Naturalness','M04 — Annotations','M05 — Domain Representativeness','Run History','Export Reports']
page=st.sidebar.radio('Navigation',PAGES)
if st.sidebar.button('Refresh reports'): st.rerun()
if page=='New Evaluation':
    evaluation_page(ROOT)
    st.stop()
runs,errors=discover_runs(ROOT/'outputs'/'runs')
for error in errors: st.sidebar.warning(error)
if not runs:
    st.info('No evaluation reports yet. Open New Evaluation to upload a dataset.')
    st.stop()
ids=list(runs)
latest=st.session_state.get('latest_run')
selected=st.sidebar.selectbox('Evaluation run',ids,index=ids.index(latest) if latest in ids else 0,format_func=lambda k:f"{runs[k]['dataset'].get('name','Dataset')} · {k[:8]}")
manifest=runs[selected]
folder=ROOT/'outputs'/'runs'/selected
if page in ('Overview', 'M02 — Transliteration'):
    try:
        manifest = live_review(manifest, folder)
        if manifest.get('live_revision'):
            st.caption(f"Live M02 revision {manifest['live_revision']} · original run files and frozen assessments unchanged")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        st.warning(f'Cannot load live review. Showing saved results. {exc}')
if page=='Overview': overview(manifest)
elif page.startswith('M0'):
    metric_page(manifest,page[:3]); details_page(manifest,page[:3],folder)
elif page=='Export Reports':
    export_page(folder)
    from ui.scoring import download_score
    score = st.session_state.get(f"mqs:{manifest.get('run_id', selected)}:assessment", manifest.get('master_score'))
    if score:
        st.caption(f"MQS · {score.get('mode', 'unknown')} · {score['state']}")
        download_score(score, selected, 'export-mqs')
    else:
        st.info('Open Overview to configure a scoring assessment for this run.')
else:
    st.title('Run history')
    st.dataframe([{'Run':k,'Dataset':v['dataset'].get('name'),'Rows':v['dataset'].get('rows'),'Status':v.get('status'),'Started':v.get('started')} for k,v in runs.items()],hide_index=True,use_container_width=True)
