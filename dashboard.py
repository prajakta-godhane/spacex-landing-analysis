from dash import Dash, dcc, html
import plotly.express as px
from spacex_models import compare_models
from pathlib import Path
import pandas as pd

df, scores, best, features = compare_models()
long=scores.melt(id_vars=['Model'],value_vars=['F1','Accuracy','Balanced accuracy','ROC AUC'],var_name='Metric',value_name='Score')
fig=px.bar(long,x='Model',y='Score',color='Metric',barmode='group',range_y=[0,1],title='Repeated stratified 5-fold CV (3 repeats): model comparison')
importance=pd.read_csv(Path(__file__).with_name('feature_importance.csv'))
importance_fig=px.bar(importance.sort_values('Importance'),x='Importance',y='Feature',orientation='h',error_x='SD',title='Permutation feature importance (holdout F1 decrease)')
launch_map=Path(__file__).with_name('launch_sites_map.html').read_text()
app=Dash(__name__)
app.layout=html.Main([html.H1('SpaceX Falcon 9 Landing Prediction'),html.H2(f'Selected by F1: {best}'),html.P(f"Published launch data export: {len(df)} launches; positive class: successful first-stage landing (Class=1). Features: {', '.join(features)}. Excludes outcome text, date, flight number, booster serial and landing pad to reduce leakage."),html.P('Primary selection metric: F1 for Class=1, balancing precision and recall. The majority-class Dummy model is the baseline. Metrics are means ± standard deviation across 15 outer folds; inner 3-fold CV tunes each candidate. Small sample means scores are uncertain.'),dcc.Graph(figure=fig),html.Table([html.Thead(html.Tr([html.Th(c) for c in ['Model','F1 mean ± SD','Accuracy','Balanced accuracy','Precision','Recall','ROC AUC']])),html.Tbody([html.Tr([html.Td(r['Model']),*[html.Td(f"{r[m]:.3f} ± {r[m+' SD']:.3f}") for m in ['F1','Accuracy','Balanced accuracy','Precision','Recall','ROC AUC']]]) for _,r in scores.iterrows()])],style={'width':'100%','textAlign':'center'}),html.H2('Which launch features matter?'),dcc.Graph(figure=importance_fig),html.P('Permutation importance measures the change in holdout F1 when a feature is shuffled. Small holdout and near-zero values mean effects are uncertain; importance is not causation.'),html.H2('Where launches happen'),html.Iframe(srcDoc=launch_map,width='100%',height='560',style={'border':'none'})],style={'maxWidth':'1200px','margin':'auto','fontFamily':'Arial'})
if __name__=='__main__': app.run(debug=False)
