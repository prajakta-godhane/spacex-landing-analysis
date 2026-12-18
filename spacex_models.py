"""Fetch the public Falcon 9 course dataset and compare leakage-safe classifiers."""
from pathlib import Path
import requests, pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score,
 precision_score, recall_score, roc_auc_score)
DATA_URL='https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv'
DATA=Path(__file__).with_name('launches.csv')
def fetch_data():
 r=requests.get(DATA_URL,timeout=30); r.raise_for_status(); DATA.write_bytes(r.content)
 d=pd.read_csv(DATA); return d

def compare_models(df=None):
 d=fetch_data() if df is None else df.copy()
 y=pd.to_numeric(d['Class'],errors='coerce'); mask=y.notna(); d=d.loc[mask].copy(); y=y.loc[mask].astype(int)
 features=[c for c in ['PayloadMass','Orbit','LaunchSite','GridFins','Reused','Legs','Flights','Block','ReusedCount'] if c in d]
 X=d[features].copy(); num=[c for c in X if pd.api.types.is_numeric_dtype(X[c])]; cat=[c for c in X if c not in num]
 prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
 specs={'Dummy baseline':(DummyClassifier(strategy='prior'),{}),'Logistic Regression':(LogisticRegression(max_iter=2000),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),'SVM RBF':(SVC(probability=True,random_state=42),{'model__C':[.1,1,10],'model__gamma':['scale',.1],'model__class_weight':[None,'balanced']}),'Decision Tree':(DecisionTreeClassifier(random_state=42),{'model__max_depth':[2,4,None],'model__min_samples_leaf':[1,3,5]}),'KNN':(KNeighborsClassifier(),{'model__n_neighbors':[3,5,7],'model__weights':['uniform','distance']}),'Random Forest':(RandomForestClassifier(random_state=42),{'model__n_estimators':[200],'model__min_samples_leaf':[1,3],'model__class_weight':[None,'balanced']})}
 outer=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=42); out=[]
 for name,(est,grid) in specs.items():
  fold=[]
  for tri,tei in outer.split(X,y):
   pipe=Pipeline([('prep',prep),('model',est)])
   if grid:
    inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=42); fit=GridSearchCV(pipe,grid,cv=inner,scoring='f1',n_jobs=-1).fit(X.iloc[tri],y.iloc[tri]).best_estimator_
   else: fit=pipe.fit(X.iloc[tri],y.iloc[tri])
   yt=y.iloc[tei]; yp=fit.predict(X.iloc[tei]); pr=fit.predict_proba(X.iloc[tei])[:,1] if hasattr(fit[-1],'predict_proba') else fit.decision_function(X.iloc[tei])
   fold.append([f1_score(yt,yp),accuracy_score(yt,yp),balanced_accuracy_score(yt,yp),precision_score(yt,yp,zero_division=0),recall_score(yt,yp,zero_division=0),roc_auc_score(yt,pr)])
  a=np.array(fold); row={'Model':name}
  for i,m in enumerate(['F1','Accuracy','Balanced accuracy','Precision','Recall','ROC AUC']): row[m]=a[:,i].mean(); row[m+' SD']=a[:,i].std(ddof=1)
  out.append(row)
 results=pd.DataFrame(out).sort_values('F1',ascending=False); best=results.iloc[0]['Model']; return d,results,best,features
