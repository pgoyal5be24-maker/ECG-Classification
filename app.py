import streamlit as st
import numpy as np
import pandas as pd
from inference import ROOT,THRESHOLD,load_models,predict,fusion
st.set_page_config(page_title='ECG Fusion | Research Demo',page_icon='🫀',layout='wide')
st.title('ECG Fusion Classification')
st.caption('BiGRU + ResNet34 + gradient boosting | EchoNext course project')
st.warning('Academic research prototype only. Not validated for clinical use or medical decisions.')
@st.cache_resource
def resources():return load_models(),dict(np.load(ROOT/'demo.npz',allow_pickle=False))
models,d=resources()
mode=st.radio('Input mode',['Saved test features (demo)','New EchoNext record'],horizontal=True)
if mode.startswith('Saved'):
    st.info('This mode uses actual saved test-set features and branch scores, not raw ECG inference.')
    i=st.number_input('Test record',0,len(d['labels'])-1,0)
    if st.button('Analyse record',type='primary'):
        bp=float(d['bigru_probs'][i]);rp=float(d['resnet_probs'][i]);score,gp=fusion(models[2],d,d['bigru_features'][i],d['resnet_features'][i],bp,rp)
        st.session_state.result=(score,bp,rp,gp,int(d['labels'][i]),mode)
else:
    st.write('Upload an already dataset-normalized EchoNext waveform (12 leads, 2500 samples, 250 Hz) and its corresponding seven tabular features in original EchoNext order and scale. Both files must be NumPy .npy arrays for one record.')
    w=st.file_uploader('Waveform',type='npy');t=st.file_uploader('Tabular features',type='npy')
    if w and t:
        try:
            wave=np.load(w,allow_pickle=False);tab=np.load(t,allow_pickle=False);a=wave.squeeze()
            if a.shape==(12,2500):a=a.T
            if a.shape==(2500,12):st.line_chart(pd.DataFrame(a[:,:3],index=np.arange(2500)/250,columns=['Lead 0','Lead 1','Lead 2']))
            if st.button('Analyse ECG',type='primary'):
                with st.spinner('Running both neural networks…'):st.session_state.result=(*predict(models,d,wave,tab),None,mode)
        except Exception as e:st.error(str(e))
if 'result' in st.session_state and st.session_state.result[-1]==mode:
    score,bp,rp,gp,label,_=st.session_state.result
    st.subheader('Model output')
    for c,n,v in zip(st.columns(4),['Fusion score','BiGRU','ResNet34','Gradient boosting'],[score,bp,rp,gp]):c.metric(n,f'{v:.2%}')
    st.write('Predicted class:', '1 — LVEF ≤ 45% flag' if score>=THRESHOLD else '0 — LVEF ≤ 45% flag not predicted')
    st.caption(f'Original validation-selected threshold: {THRESHOLD:.3f}. Scores are model outputs, not clinical risk estimates.')
    if label is not None:st.write('Saved reference label:',label)
with st.expander('Original notebook evaluation metrics'):
    st.dataframe(pd.read_csv(ROOT/'fusion_final_metrics.csv'),hide_index=True)
    st.caption('Reported by the original Kaggle run; not a new clinical validation.')
