from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay
from catboost import CatBoostClassifier
import joblib

root = Path(__file__).resolve().parent
out = root / 'results'
out.mkdir(exist_ok=True)
cols = 'checking duration history purpose amount savings employment installment personal debtors residence property age plans housing credits job dependents telephone foreign target'.split()
p = root / 'dataset/german.data'
if not p.exists():
    from urllib.request import urlretrieve
    urlretrieve('https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data', p)
df = pd.read_csv(p, sep=r'\s+', names=cols)
assert df.shape == (1000,21) and set(df.target) == {1,2}
df['target'] = df.target.map({1:0,2:1})
df.to_csv(root / 'dataset/german_credit.csv', index=False)
df.describe(include='all').to_csv(out / 'summary.csv')
for c in ['target','amount','duration','age']:
    plt.figure()
    if c == 'target':
        df[c].value_counts().sort_index().plot.bar()
    else:
        df[c].hist(bins=20)
    plt.title(c)
    plt.tight_layout()
    plt.savefig(out / (c+'.png'))
    plt.close()
x = df.drop(columns=['target','personal','foreign','age'])
y = df.target
xt,xv,yt,yv = train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
num = x.select_dtypes(include='number').columns.tolist()
cat = x.select_dtypes(exclude='number').columns.tolist()
models = {'Baseline':DummyClassifier(strategy='most_frequent'),'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced'),'Decision Tree':DecisionTreeClassifier(max_depth=5,class_weight='balanced',random_state=42),'Random Forest':RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42),'CatBoost':CatBoostClassifier(iterations=200,depth=5,verbose=False,random_seed=42,thread_count=2,auto_class_weights='Balanced',allow_writing_files=False)}
rows = []
cv = StratifiedKFold(5,shuffle=True,random_state=42)
for name,m in models.items():
    prep = ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    pipe = make_pipeline(prep,m)
    score = cross_val_score(pipe,xt,yt,cv=cv,scoring='f1').mean()
    pipe.fit(xt,yt)
    pred = pipe.predict(xv)
    prob = pipe.predict_proba(xv)[:,1]
    rows.append([name,score,accuracy_score(yv,pred),precision_score(yv,pred,zero_division=0),recall_score(yv,pred,zero_division=0),f1_score(yv,pred,zero_division=0),roc_auc_score(yv,prob)])
    ConfusionMatrixDisplay.from_predictions(yv,pred,display_labels=['Good','Bad'])
    plt.title(name)
    plt.tight_layout()
    plt.savefig(out / (name.replace(' ','_')+'.png'))
    plt.close()
    joblib.dump(pipe,out / (name.replace(' ','_')+'.joblib'))
res = pd.DataFrame(rows,columns=['Model','CV F1','Accuracy','Precision','Recall','F1','ROC AUC'])
res.to_csv(out / 'model_comparison.csv',index=False)
res.set_index('Model')[['Accuracy','Recall','F1','ROC AUC']].plot.bar(figsize=(10,5))
plt.ylim(0,1)
plt.tight_layout()
plt.savefig(out / 'comparison.png')
plt.close()
print(res.to_string(index=False))
