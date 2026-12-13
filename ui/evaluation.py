import hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from src.data_loader import read_source, DatasetValidationError
from src.engine import evaluate, Options
from src.metrics.yama_indic import available_domains, clean_labels
from ui.overview import NAMES
from ui.scoring import research_profile


def evaluation_page(root):
    st.title('New evaluation')
    upload = st.file_uploader('Upload a Telugu–English dataset', type=['csv','xlsx','xls'])
    if upload is None:
        st.info('Upload a dataset to configure the evaluation.')
        return
    raw = upload.getvalue()
    if not raw:
        st.error('The uploaded file is empty.')
        return
    folder = root / 'outputs' / 'uploads' / hashlib.sha256(raw).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(upload.name).name
    path.write_bytes(raw)
    try:
        sheet = 0
        if path.suffix.lower() != '.csv':
            with pd.ExcelFile(path) as book:
                sheet = st.selectbox('Worksheet', book.sheet_names)
            header = pd.read_excel(path, sheet_name=sheet, nrows=0)
        else:
            header = pd.read_csv(path, encoding='utf-8-sig', nrows=0)
        columns = list(map(str, header.columns))
        if not columns:
            st.error('No columns found.'); return
        suggested = None
        try:
            suggested = read_source(path, sheet).profile['text_column']
        except DatasetValidationError as exc:
            hints = exc.suggestions.get('text', [])
            if len(hints) == 1: suggested = hints[0]
        text = st.selectbox('Text column (required)', columns, index=columns.index(suggested) if suggested in columns else None)
        if text is None: return
        data = read_source(path, sheet, text_column=text)
    except Exception as exc:
        st.error(f'Cannot read dataset: {exc}'); return
    p = data.profile
    cols = st.columns(4)
    for col, label, key in zip(cols,['Records','Valid texts','Empty texts','Duplicates'],['total_records','valid_text_count','empty_text_count','duplicate_text_count']):
        col.metric(label,p[key])
    st.caption(f"Duplicate rate: {p['duplicate_rate']:.2%}")
    st.dataframe(data.frame.head(20), use_container_width=True)
    metrics = st.multiselect('Metrics',list(NAMES),default=list(NAMES),format_func=lambda x:f'{x} — {NAMES[x]}')
    others = [c for c in columns if c != text]
    hints = p['suggestions']
    def optional(label, role):
        options = [None]+others
        matches = [c for c in hints.get(role,[]) if c in others]
        return st.selectbox(label,options,index=options.index(matches[0]) if len(matches)==1 else 0,format_func=lambda x:x or 'None')
    source_id = optional('Source ID column (optional)','source_id')
    script = optional('Declared script column (optional)','script') if 'M01' in metrics else None
    annotations = None
    if 'M04' in metrics:
        annotations = tuple(st.multiselect('Annotation columns',others,default=[c for c in hints['annotations'] if c in others]))
        if not annotations: st.info('M04 will be omitted unless annotation columns are selected.')
    mode = domain = target = None
    categories = []
    if 'M05' in metrics:
        labelled = st.radio('Does the dataset contain domain labels?',['Yes','No'],index=0 if hints['domain'] else 1)
        mode = st.radio('Domain label source',['existing','yama'],format_func=lambda x:'Existing labels' if x=='existing' else 'Yama-generated labels',horizontal=True) if labelled=='Yes' else 'yama'
        if mode=='existing':
            domain = optional('Domain column','domain')
            categories = available_domains(clean_labels(data.frame[domain])) if domain else []
        else:
            categories = available_domains()
        target = st.selectbox('Target domain (optional)',[None]+list(categories),format_func=lambda x:x if x is not None else 'General evaluation')
    model_limit = len(data.frame)
    if 'M01' in metrics or ('M05' in metrics and mode=='yama'):
        scope = st.radio('Model inference scope',['Full dataset','Sample (first N rows)'])
        if scope.startswith('Sample'):
            model_limit = int(st.number_input('Sample rows',min_value=1,max_value=len(data.frame),value=min(32,len(data.frame))))
        else: st.warning('Full model inference may take substantial time on CPU.')
    review_path = None
    if 'M02' in metrics:
        review = st.file_uploader('Completed M02 review CSV (optional)',type=['csv'],key='review')
        if review:
            review_path = folder / ('review-'+hashlib.sha256(review.getvalue()).hexdigest()+'.csv')
            review_path.write_bytes(review.getvalue())
    selected = [m for m in metrics if m!='M04' or annotations]
    scope_id = hashlib.sha256(repr((folder.name, sheet, text, mode, domain, annotations)).encode()).hexdigest()
    with st.expander('Research scoring · optional'):
        sampling = (f'First {model_limit} rows for model inference' if model_limit < len(data.frame)
                    else 'All rows')
        frozen, invalid_profile = research_profile(
            f'plan:{scope_id}:', categories, mode, sampling,
            dict(dataset_sha256=folder.name, sheet=sheet, text=text, domain=domain,
                 annotations=list(annotations or ()), selected=selected, script=script, source_id=source_id),
            allow_na=not annotations)
    invalid = not selected or ('M05' in selected and mode=='existing' and not domain)
    if st.button('Run evaluation',type='primary',disabled=invalid or invalid_profile):
        try:
            with st.spinner('Evaluating dataset. Model inference may take time.'):
                result = evaluate(path,metrics=selected,sheet=sheet,output=root/'outputs'/'runs',
                                  scoring=frozen, options=Options(text=text,source_id=source_id,script=script,annotations=annotations,domain=domain,domain_mode=mode,target=target,model_limit=model_limit,review=str(review_path) if review_path else None))
            st.session_state['latest_run'] = result['run_id']
            st.session_state['completed_evaluation'] = (scope_id, result)
        except Exception as exc:
            st.exception(exc)
    completed = st.session_state.get('completed_evaluation')
    if completed and completed[0] == scope_id:
        from ui.overview import overview
        st.success(f"Last completed evaluation · {completed[1]['run_id']}")
        overview(completed[1])
