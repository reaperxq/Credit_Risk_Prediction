import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
root = Path(__file__).resolve().parent
st.title('Credit Risk Prediction')
st.caption('Educational demonstration using historical dataset records. Not for lending decisions.')
p = root / 'results/model_comparison.csv'
if not p.exists():
    st.info('Run python train.py first.')
    st.stop()
res = pd.read_csv(p)
st.dataframe(res)
name = st.selectbox('Model',res.Model)
df = pd.read_csv(root / 'dataset/german_credit.csv')
i = st.number_input('Example record',0,len(df)-1,0)
x = df.drop(columns=['target','personal','foreign','age']).iloc[[i]]
st.dataframe(x)
if st.button('Predict'):
    model = joblib.load(root / 'results' / (name.replace(' ','_')+'.joblib'))
    st.write('Predicted class:', 'Bad risk' if model.predict(x)[0] else 'Good risk')
    st.write('Recorded class:', 'Bad risk' if df.target.iloc[i] else 'Good risk')
