from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd
import streamlit as st
import plotly.express as px


def details_page(manifest,code,folder):
    result=manifest['results'].get(code)
    if not result: return
    details=result.get('details',{})
    coverage=result.get('coverage',{})
    if code=='M05' and details.get('distribution'):
        table=pd.DataFrame(details['distribution'])
        st.subheader('Domain distribution')
        numeric=[c for c in table.select_dtypes('number').columns]
        if 'domain' in table and numeric:
            y=next((c for c in ['count','share_pct','percentage','share'] if c in numeric),numeric[0])
            st.plotly_chart(px.bar(table,x='domain',y=y),use_container_width=True)
        st.dataframe(table,hide_index=True)
        if details.get('domains'):
            from src.metrics.yama_indic import score_target
            target=st.selectbox('Explore another target (no inference)',details['domains'])
            try: st.write(score_target(details['distribution'],target))
            except Exception as exc: st.warning(str(exc))
    elif code=='M02' and result.get('version')=='V2-6G' and details.get('review_id'):
        from ui.family_review import family_review
        family_review(folder, result)
    elif code=='M02' and details.get('decisions'):
        st.subheader('Review decisions')
        st.bar_chart(pd.Series(details['decisions'],name='Pairs'))
    elif code=='M03':
        scores=details.get('component_scores',{})
        if scores: st.bar_chart(pd.Series(scores,name='Score (%)'))
    elif code=='M01':
        st.subheader('Prediction coverage')
        counts=details.get('counts',{})
        if counts: st.dataframe([{'Measure':k,'Count':v} for k,v in counts.items()],hide_index=True)
    st.subheader('Diagnostic reports')
    for relative in result.get('reports',[]):
        path=(folder/relative).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file(): continue
        with st.expander(path.name):
            if path.suffix=='.csv':
                try:
                    preview=pd.read_csv(path,nrows=100)
                    st.dataframe(preview,use_container_width=True,hide_index=True)
                    if code=='M04' and path.name=='columns.csv':
                        numeric=list(preview.select_dtypes('number').columns)
                        if numeric and len(preview.columns):
                            st.plotly_chart(px.bar(preview,x=preview.columns[0],y=numeric[0]),use_container_width=True)
                    st.caption('Preview: first 100 rows. Download for the complete report.')
                except Exception as exc: st.warning(str(exc))
            st.download_button('Download '+path.name,path.read_bytes(),file_name=path.name,key=f'{code}-{relative}')


def export_page(folder):
    st.title('Export reports')
    buffer=BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as archive:
        for path in folder.rglob('*'):
            if path.is_file() and path.resolve().is_relative_to(folder.resolve()) and path.suffix in {'.csv','.json'}:
                archive.write(path,path.relative_to(folder))
    st.download_button('Download complete run (ZIP)',buffer.getvalue(),file_name=folder.name+'.zip',mime='application/zip')
