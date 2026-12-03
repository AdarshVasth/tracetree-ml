import json
import pandas as pd
import streamlit as st
from model import setup,evaluate,FEATURES

st.set_page_config(page_title='TraceTree ML',page_icon='🌳',layout='wide')
st.title('TraceTree ML')
st.caption('A global surrogate-tree lab · fictional print jobs · local CPU')
st.info('A boosted regressor learns synthetic durations. A small tree then learns its predictions on separate unlabeled rows. The readable rules explain the small tree; they are not an exact explanation of the teacher.')
depth=st.selectbox('Student maximum depth',[2,3,4],index=1)

@st.cache_resource(max_entries=3)
def trained(d):
    return setup(d)

exp=trained(depth)
left,right=st.columns([1,2])
with left:
    st.subheader('Inspect a fictional print job')
    pages=st.slider('Pages',1,1000,100)
    images=st.slider('Images',0,50,10)
    duplex=st.checkbox('Duplex',False)
    quality=st.selectbox('Quality',[0,1,2],index=1,format_func=lambda q:['Fast (0)','Standard (1)','High (2)'][q])
    profile=pd.DataFrame([[pages,images,int(duplex),quality]],columns=FEATURES)
    predictions=exp.predict(profile).iloc[0]
    st.metric('Teacher estimate',f'{predictions.teacher_minutes:.2f} min')
    st.metric('Student estimate',f'{predictions.student_minutes:.2f} min')
    st.metric('Absolute local gap',f'{abs(predictions.student_minutes-predictions.teacher_minutes):.2f} min')
with right:
    st.subheader('Exact path through the student tree')
    path,leaf,value=exp.trace(profile)
    st.dataframe(path)
    st.write(f'Leaf {leaf}: student predicts {value:.6f} minutes.')
    st.caption('Each split is an exact condition of the fitted student for this integer input. Leaf values average teacher predictions from distillation rows reaching that leaf. This path does not establish the teacher’s reasoning or a causal effect.')
    report,audit=evaluate(exp)
    st.subheader('Separate test partition')
    st.json(report)
    st.caption('All errors are in minutes. Outcome error measures synthetic prediction quality; teacher gap measures imitation fidelity. Low average gap does not ensure fidelity everywhere.')
    st.download_button('Download test predictions CSV',audit.to_csv(index_label='synthetic_row'),'tracetree-test.csv','text/csv')
with st.expander('Complete student rules'):
    st.code(exp.rules(),language='text')
    st.download_button('Download student rules',exp.rules(),'tracetree-rules.txt','text/plain')
with st.expander('Protocol and limits'):
    st.write('Teacher: 1,000 labeled rows (seed 17). Student: 600 separate unlabeled rows (23), labeled only by teacher predictions. Test: 400 rows (31), used only after fitting. Every depth configuration starts with the same teacher settings and data; displayed depths were fixed in advance.')
    st.write('The simulation is deliberately simple, with independent features and no real printer measurements. This is global regression distillation, not causal explanation, certified equivalence, model compression speed testing or a production scheduler. Choosing depth from these test numbers requires a fresh final test set afterward.')
