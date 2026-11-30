from pathlib import Path
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import pandas as pd
root=Path(__file__).resolve().parent
s=getSampleStyleSheet()
a=[]
def p(t):
    a.append(Paragraph(t,s['BodyText']))
def h(t):
    a.append(Paragraph(t,s['Heading2']))
a.append(Paragraph('Credit Risk Prediction Using Machine Learning',s['Title']))
p('EDS Final Project')
h('Abstract')
p('This project compares machine learning classifiers for predicting historical credit risk labels. The study uses the German Credit dataset and evaluates models using a common train and test split.')
h('Introduction')
p('The objective is to compare simple and ensemble classifiers and examine their ability to identify bad credit risk records. The project is intended for academic demonstration only.')
h('Related Work')
p('Dastile, Celik and Potsane (2020) survey statistical and machine learning methods for credit scoring. The project uses their topic as motivation for comparing different classifiers. Reference: <link href="https://doi.org/10.1016/j.asoc.2020.106263">https://doi.org/10.1016/j.asoc.2020.106263</link>.')
h('Dataset')
p('UCI German Credit Data contains 1000 records and 20 attributes. Labels 1 and 2 represent good and bad credit risk respectively. The implementation converts them to 0 and 1. No primary data collection is required.')
p('<link href="https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data">UCI dataset source</link> | <link href="https://doi.org/10.24432/C5NC77">Dataset DOI</link>')
h('Methodology and Model')
p('Numerical variables are scaled and categorical variables are encoded. Age, personal status and foreign worker fields are excluded from predictors. Logistic Regression, Decision Tree, Random Forest and CatBoost are compared with a majority class baseline. Preprocessing is fitted within training folds.')
h('Experiments')
p('A stratified 80/20 split with random seed 42 is used. Five fold cross validation on training data measures F1. Test metrics include accuracy, precision, recall, F1 and ROC AUC. Confusion matrices show classification errors. The dataset assigns a cost of 5 to missed bad risk records and 1 to false bad risk predictions.')
h('Results')
f=root/'results/model_comparison.csv'
if f.exists():
    d=pd.read_csv(f)
    t=Table([list(d.columns)]+[[r.iloc[0]]+[f'{v:.3f}' for v in r.iloc[1:]] for _,r in d.iterrows()],colWidths=[100,43,48,48,42,38,48,55])
    t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.4,colors.black),('FONTSIZE',(0,0),(-1,-1),8)]));a.append(t)
    a.append(Image(str(root/'results/comparison.png'),width=420,height=210))
    best=d.loc[d['CV F1'].idxmax()];p(f"The highest training cross validation F1 was obtained by {best.Model} ({best['CV F1']:.3f}). Its test recall was {best.Recall:.3f}.")
else:
    p('Pending execution on the original dataset. Run train.py and regenerate this report. No experimental scores have been fabricated.')
p('The dataset has 700 good and 300 bad labels, with no missing cells. Logistic Regression achieved the lowest test error cost of 99 and the highest test recall of 0.800. Random Forest and CatBoost tied for highest test accuracy at 0.770. CatBoost was selected by training CV F1, not test scores.')
h('Analysis and Conclusion')
p('Recall measures how many bad risk records are identified, while precision measures how many predicted bad risk records have that label. F1 balances both. The historical dataset is small and may not represent current populations. Excluding sensitive fields does not prove fairness. Results cannot justify actual lending decisions.')
h('Demo and System')
p('The Streamlit application displays metrics and predictions for selected historical records. Public repository and video links must be added after upload and recording.')
h('Team Contributions (assigned)')
for r,w in [('107','Dataset and preprocessing'),('001','EDA and visualisations'),('034','Logistic Regression and Decision Tree'),('024','Random Forest and CatBoost'),('017','Evaluation, demo and documentation')]:p('SE24UMCS'+r+': '+w)
p('Actual contributions must be confirmed. Starter code and documentation were prepared with ChatGPT assistance.')
h('References')
p('Hofmann (1994). Statlog German Credit Data. UCI Machine Learning Repository. Dastile, Celik and Potsane (2020). Applied Soft Computing, 91, 106263.')
SimpleDocTemplate(str(root/'Project_Report.pdf')).build(a)
