import streamlit as st
from ui.scoring import score_panel

NAMES = {'M01':'Language & script', 'M02':'Transliteration consistency', 'M03':'Code-mix naturalness', 'M04':'Annotation availability', 'M05':'Domain representativeness'}
PRIMARY = {'M01': ['model_segment_prediction_coverage_pct'], 'M02':['consistency', 'conditional_agreement'], 'M03':['naturalness'], 'M04':['availability'], 'M05':['ndds','ndds_pct']}


def format_measure(m):
    value = m.get('value')
    if value is None:
        return 'N/A'
    if isinstance(value, (int, float)):
        return f'{value:,.2f}' + ('%' if m.get('unit') == 'percent' else '')
    return str(value)


def scope(result, total):
    c = result.get('coverage', {})
    sample = c.get('sample_rows')
    if isinstance(sample, int) and isinstance(total, int) and sample < total:
        return f'Sampled: {sample:,} / {total:,} rows · {c.get("sampling", "method unspecified")}'
    evaluated = c.get('evaluated_rows')
    if evaluated is not None:
        return f'Evaluated rows: {evaluated:,} / {total:,}' if isinstance(total, int) else f'Evaluated rows: {evaluated}'
    return 'See metric-specific coverage; full evaluation not inferred.'


def measurements(result):
    # Historical manifests may include agreement experiments; hide these in standard M05 reporting.
    return {k:v for k,v in result.get('measurements', {}).items() if isinstance(v, dict) and not (result.get('metric') == 'M05' and 'agreement' in k.lower())}


def overview(manifest):
    st.title('Dataset quality overview')
    dataset = manifest['dataset']
    total = dataset.get('rows')
    st.caption(str(dataset.get('name', 'Unknown dataset')))
    results = manifest['results']
    a,b,c = st.columns(3)
    a.metric('Dataset records', f'{total:,}' if isinstance(total,int) else 'Unknown')
    b.metric('Metrics reported', f'{len(results)} / 5')
    c.metric('Execution status', str(manifest.get('status','unknown')).replace('_',' ').title())
    st.caption('Execution completion does not imply full-corpus coverage or verified scientific accuracy.')
    score_panel(manifest, NAMES)
    profile = dataset.get('profile') or {}
    st.subheader('Dataset health')
    if profile:
        cols = st.columns(4)
        for col,(label,key) in zip(cols,[('Valid texts','valid_text_count'),('Empty texts','empty_text_count'),('Unique texts','unique_nonblank_text_count'),('Repeated occurrences','duplicate_text_count')]):
            col.metric(label, profile.get(key,'N/A'))
        rate = profile.get('duplicate_rate')
        if isinstance(rate,(int,float)):
            st.caption(f'Duplicate rate among nonblank texts: {rate:.2%}')
    else:
        st.info('Dataset profile unavailable in this historical report.')
    st.caption('Columns: ' + ', '.join(map(str,dataset.get('columns',[]))))
    st.subheader('Quality dimensions')
    cols = st.columns(2)
    for i,(code,name) in enumerate(NAMES.items()):
        with cols[i%2]:
            with st.container(border=True):
                st.markdown(f'**{code} — {name}**')
                r = results.get(code)
                if r is None:
                    st.caption('Not reported')
                    continue
                status = r.get('status','unknown')
                st.caption(status.replace('_',' ').title())
                ms = measurements(r)
                key = next((k for k in PRIMARY[code] if k in ms),None)
                if key and status == 'evaluated':
                    if code == 'M02':
                        st.caption(r.get('method', 'Reviewed pairs'))
                    label = {'M01':'Model prediction coverage (not a quality score)','M05':'Normalized domain diversity'}.get(code,key.replace('_',' ').title())
                    st.metric(label,format_measure(ms[key]))
                elif status == 'pending_review':
                    st.caption('Consistency withheld pending candidate review.')
                else:
                    st.caption('No headline measurement available. See metric page.')
                st.caption(scope(r,total))
                if code == "M02" and r.get("version") == "auto-7":
                    c = r["coverage"]
                    if "selected_types" in c:
                        st.caption(f'{c["predicted_types"]} / {c["selected_types"]} selected types with predictions · '
                                   f'{c["eligible_occurrences"]} / {c["roman_occurrences"]} Roman occurrences supported · '
                                   f'{c["unresolved_relationships"]} unresolved links')
                for warning in r.get('warnings',[]):
                    st.warning(str(warning))


def metric_page(manifest, code):
    st.title(f'{code} — {NAMES[code]}')
    r = manifest['results'].get(code)
    if not r:
        st.info('This metric is not present in the selected report.')
        return
    st.caption(f"Method: {r.get('method','Unknown')} · Version: {r.get('version','Unknown')}")
    st.write('Status:',r.get('status','unknown'))
    st.caption(scope(r,manifest['dataset'].get('rows')))
    if r.get('status') == 'pending_review' and r.get('version') != 'V2-6G':
        st.warning('Measurements are provisional until candidate review is complete.')
    for warning in r.get('warnings',[]):
        st.warning(str(warning))
    rows = [{'Measurement':k.replace('_',' '),'Value':format_measure(v),'Unit':v.get('unit'),'Denominator':v.get('denominator'),'Population':v.get('population')} for k,v in measurements(r).items()]
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info('No measurements available.')
    with st.expander('Coverage details'):
        st.json(r.get('coverage',{}))
