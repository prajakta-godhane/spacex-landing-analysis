from pathlib import Path
import pandas as pd, numpy as np, folium
from PIL import Image, ImageDraw, ImageFont
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from spacex_models import compare_models
P=Path(__file__).parent; df=pd.read_csv(P/'launches.csv'); _,scores,best,features=compare_models(df)
font=ImageFont.load_default()
def canvas(title,subtitle,w=1500,h=850):
 im=Image.new('RGB',(w,h),'#f7f9fc'); d=ImageDraw.Draw(im); d.text((50,35),title,fill='#152238',font=font); d.text((50,68),subtitle,fill='#53657c',font=font); return im,d
# CV performance dashboard snapshot
im,d=canvas('Falcon 9 Landing Model Comparison',f'Selected: {best} by mean F1 · 90 launches · Repeated stratified 5-fold CV × 3 repeats')
left,top,plotw,ploth=270,160,1080,560; d.line((left,top,left,top+ploth),fill='#44546a',width=2); d.line((left,top+ploth,left+plotw,top+ploth),fill='#44546a',width=2)
for tick in np.arange(0,1.01,.2):
 x=left+plotw*tick; d.line((x,top,x,top+ploth),fill='#dde4ed'); d.text((x-15,top+ploth+15),f'{tick:.1f}',fill='#44546a',font=font)
for i,r in scores.sort_values('F1',ascending=False).reset_index(drop=True).iterrows():
 y=top+i*78+18; val=float(r.F1); end=left+plotw*val; color='#f28e2b' if r.Model==best else '#4e79a7'; d.text((40,y+12),str(r.Model),fill='#152238',font=font); d.rounded_rectangle((left,y,end,y+38),radius=8,fill=color); d.text((end+12,y+12),f'{val:.3f} ± {r["F1 SD"]:.3f}',fill='#152238',font=font)
d.text((left,top+ploth+45),'F1 for successful landing (higher is better); dashed line = Dummy baseline 0.800',fill='#44546a',font=font)
im.save(P/'dashboard_screenshot.png')
# Train selected RF on stratified holdout for diagnostics and permutation feature importance
X=df[features].copy(); y=df.Class.astype(int); nums=[c for c in X if pd.api.types.is_numeric_dtype(X[c])]; cats=[c for c in X if c not in nums]
prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cats)])
model=Pipeline([('prep',prep),('model',RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced',random_state=42))]); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42); model.fit(Xtr,ytr)
pi=permutation_importance(model,Xte,yte,n_repeats=30,random_state=42,scoring='f1'); imp=pd.DataFrame({'Feature':features,'Importance':pi.importances_mean,'SD':pi.importances_std}).sort_values('Importance',ascending=False); imp.to_csv(P/'feature_importance.csv',index=False)
im,d=canvas('Feature Importance', 'Permutation importance on a stratified 25% holdout · drop in F1 after shuffling each feature',1100,750)
for i,r in imp.reset_index(drop=True).iterrows():
 y0=145+i*54; d.text((50,y0+10),str(r.Feature),fill='#152238',font=font); width=max(0,int(float(r.Importance)*5000)); d.rectangle((260,y0,260+width,y0+30),fill='#59a14f'); d.text((275+width,y0+10),f'{r.Importance:.3f} ± {r.SD:.3f}',fill='#34495e',font=font)
im.save(P/'feature_importance.png')
# Confusion matrix holdout and Folium geographic map
pred=model.predict(Xte); cm=confusion_matrix(yte,pred,labels=[0,1]); im,d=canvas('Random Forest Holdout Confusion Matrix','Rows = actual outcomes · columns = predicted outcomes · 23-launch holdout',700,560)
for i,row in enumerate(cm):
 for j,v in enumerate(row):
  x=200+j*190;y0=180+i*130; d.rectangle((x,y0,x+170,y0+100),fill='#cfe3f2' if i==j else '#f8d9d5',outline='#fff',width=3); d.text((x+75,y0+42),str(v),fill='#152238',font=font)
 d.text((70,215+i*130),['Failure','Success'][i],fill='#152238',font=font)
for j,t in enumerate(['Pred: Failure','Pred: Success']):d.text((195+j*190,140),t,fill='#152238',font=font)
im.save(P/'confusion_matrix.png')
# Coordinates and rates by site
sites=df.groupby('LaunchSite').agg(lat=('Latitude','mean'),lon=('Longitude','mean'),n=('Class','size'),success=('Class','sum')).reset_index(); m=folium.Map(location=[sites.lat.mean(),sites.lon.mean()],zoom_start=4,tiles='CartoDB positron')
for _,r in sites.iterrows(): folium.CircleMarker([r.lat,r.lon],radius=9+np.sqrt(r.n),color='#286090',fill=True,fill_opacity=.8,popup=f"{r.LaunchSite}: {r.n} launches, {int(r.success)} successful ({r.success/r.n:.1%})").add_to(m)
m.save(P/'launch_sites_map.html')
im,d=canvas('Launch Site Geography','Marker size = launch count · map HTML has interactive success/failure details',950,500)
for _,r in sites.iterrows():
 x=100+(r.lon+125)*18; y0=400-(r.lat-25)*25; rad=12+np.sqrt(r.n); d.ellipse((x-rad,y0-rad,x+rad,y0+rad),fill='#4285a4',outline='white',width=3); d.text((x+rad+6,y0-4),f"{r.LaunchSite} · n={r.n} · success {r.success/r.n:.0%}",fill='#152238',font=font)
d.text((50,455),'Open launch_sites_map.html for the interactive Folium map.',fill='#53657c',font=font); im.save(P/'launch_sites_map.png')
print('Selected:',best,'; figures saved:',*[p.name for p in P.glob('*.png')]); print(imp.to_string(index=False))
