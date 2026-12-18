# Falcon 9 landing analysis

A small project for exploring Falcon 9 first-stage landing outcomes. It collects the public launch table, compares several classifiers, and presents the results with model, feature, and launch-site views.

## Data

`launches.csv` contains 90 historical launches and was downloaded from the IBM Skills Network course data export. The notebook refreshes this file from the same public URL. It is a published dataset snapshot, rather than a live scrape of SpaceX.com or a live API pull. The project keeps that distinction explicit so the results can be reproduced and their scope is clear.

## Model comparison

The target is `Class` (1 means a successful first-stage landing). The candidate models are Logistic Regression, RBF SVM, Decision Tree, KNN, Random Forest, and a majority-class Dummy baseline. Preprocessing is fit within each training fold. The evaluation uses repeated stratified five-fold cross-validation (three repeats); model settings are tuned with three-fold CV inside each outer training split.

F1 for the successful-landing class is the selection metric because it balances precision and recall. Random Forest is the leader in this run at **0.894 ± 0.038 F1**. The Dummy baseline scores **0.800**. With only 90 records, differences between the leading models are modest and should be treated as provisional.

The model uses payload mass, orbit, launch site, grid fins, reuse, legs, booster flights, block, and reuse count. Outcome text, exact date, flight number, serial, coordinates, and landing pad are excluded. Feature importance uses permutation importance on a separate stratified holdout; it is descriptive and may be unstable with this sample size.

## Views

- `dashboard.py` — interactive model leaderboard, feature-importance chart, and Folium launch-site map.
- `dashboard_screenshot.png` — model leaderboard image.
- `feature_importance.png` and `feature_importance.csv` — holdout permutation results.
- `confusion_matrix.png` — selected model diagnostic on the holdout split.
- `launch_sites_map.html` — interactive Folium map; `launch_sites_map.png` is its static overview.
- `SpaceX_Landing_Model_Comparison.ipynb` — end-to-end notebook.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter notebook SpaceX_Landing_Model_Comparison.ipynb
```

Run the dashboard in a separate terminal:

```bash
cd ~/Desktop/SpaceX
source .venv/bin/activate
python dashboard.py
```

The dashboard recomputes the cross-validation results when it starts. The notebook and dashboard need internet access to refresh the public CSV.

## Dashboard screenshots

These screenshots document the earlier dashboard view supplied with the project. That view compares six models on the 56-launch local dataset and selects Logistic Regression by mean F1. The current standalone analysis uses the 90-row published course export and selects Random Forest; the figures above are kept as historical UI screenshots and should not be read as current model results.

### Model comparison dashboard
![Model comparison dashboard](screenshots/01-model-comparison-dashboard.png)

### Model metrics table
![Model metrics table](screenshots/02-model-metrics-table.png)

### Selected model confusion matrix
![Selected model confusion matrix](screenshots/03-selected-model-confusion-matrix.png)

### Launch records dashboard
![Launch records dashboard](screenshots/04-launch-records-dashboard.png)

### Launch site filter
![Launch site filter](screenshots/05-launch-site-filter.png)
