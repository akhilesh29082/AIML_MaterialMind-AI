# Revised MaterialMind AI implementation

This revision adds an independent evaluation workflow to the existing project, not a replacement for the original application. Existing models, algorithms, reports and historical artifacts are retained. The source base is Aiml_Project (4)(3).zip because the newer archive (4)(4) could not be extracted.

## Windows VS Code setup
Open the folder containing app.py. In PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe src/test_full_suite.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Python 3.13 is not installed, install it first. The revised results were generated with Python 3.13.5 and scikit-learn 1.8.0. The original seven tests passed in that environment. Streamlit itself was unavailable in the offline environment, so verify the UI locally. In Model Analytics the revised tables and plots appear above the historical tabs; in AI Predictions the revised classifier is available as a separate selection. Revised CV-selected regressors are also available as a separate prediction choice. Original prediction choices remain available.

## Reproducibility
The supplied results are actual execution outputs. Do not rerun final evaluation for model selection. To repeat the workflow as a separate reproducibility exercise, copy the project and move its results directory aside first. It is a rerun on previously seen data, not a new independent experiment.

```powershell
.\.venv\Scripts\python.exe src/evaluation_pipeline.py prepare
.\.venv\Scripts\python.exe src/evaluation_pipeline.py develop --task all
.\.venv\Scripts\python.exe src/evaluation_pipeline.py final --task all
```

The final command refuses to evaluate again if final_test_metrics.json exists. The develop command refuses retuning after final evaluation. Do not delete the results to optimize against the holdout. The legacy src/train_all.py regenerates historical comparisons and is not the revised rubric workflow.

## Experiment design
The bundled feature CSVs are required; raw files and existing feature engineering scripts remain in data/ and src/. Exact duplicates are collapsed for the new supervised experiment (not removed from historical dashboard data). MatNavi's original flagged record is excluded. Split membership and SHA256 fingerprint are recorded. Steel DB uses a fixed five-fold StratifiedGroupKFold first fold as holdout; MatNavi uses GroupShuffleSplit. Material groups do not cross partitions. EDA feature/target plots are training-only; full-file missing/duplicate counts are inventory checks. The datasets were previously explored, so this revised holdout is not independent external validation.

Existing model builders are reused with median imputation fitted within each estimator. Stacking base models use group-disjoint internal folds. Existing scale-sensitive models retain scaling; numerical compositions are the approved features. Processing condition is not used in the final feature set and categorical encoding is not required for these numeric inputs. SVC's internal probability calibration is not group-aware; its outer validation folds are group-disjoint. Classification compares nine candidates using two repeats of three grouped stratified folds; regression compares nine candidates using three grouped folds. Scores are macro-F1 and negative MAE respectively. Two high-ranked tunable candidates undergo three-by-three nested CV; the final model is chosen from tuned and untuned options using the same first three outer folds. Candidate screening uses the development data; nested scores are not an unbiased estimate of the entire model-selection procedure. The final holdout evaluates the frozen model per target. Ablation removes engineered feature groups and Cr+Mo; permutation importance uses a training-validation fold. Negative MAE closer to zero is better. Feature importance is not causal.

## Results locations
`results/<dataset>/`: split.csv, dataset_sha256.txt, eda_summary.csv, training_feature_summary.csv, training_missing.csv, correlation and distribution PNGs. `results/<dataset>/<target>/`: CV folds and comparison, nested tuning, grid search, selection, selected model, ablation, feature importance, final metrics and predictions, confusion matrix/ROC/errors (classification) or actual-vs-predicted plot (regression).

## Demo checklist
1. Run original automated test suite.
2. Open Streamlit and check Overview, Material Explorer, AI Predictions (including revised classifier), substitution, search, costs and analytics.
3. Demonstrate PCA, clustering, CSP, BFS, DFS, A* and hill climbing using the existing pages.
4. Capture actual screenshots locally. Do not claim the old screenshots depict the new experiment.
5. Compare final results to the existing report; label old and new experimental protocols separately.
6. Before pushing, compare with the latest upstream GitHub version and keep teammates' changes. No remote updates were performed here.

## Viva focus
- Why use macro-F1? It gives each strength category equal weight.
- Why group split? Repeated measurements of the same material should not cross training and validation boundaries.
- Why tune on training only? The final test must not select parameters.
- Why might untuned win? Tuning is not guaranteed to improve generalization.
- What is ablation? Remove a feature component and measure the difference on identical folds.
- What is permutation importance? Shuffle one input and measure loss in predictive performance.
- Limitations: composition alone does not describe every heat treatment, historical datasets have been explored, material recommendations are educational, and costs are estimates.
