"""Reproducible rubric workflow. Legacy dashboard artifacts are deliberately untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance
from classification_models import get_base_classifiers
from ensemble_models import build_ensemble_models
from regression_models import get_regression_models
from model_utils import create_strength_categories

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
SEED = 42
STEEL = 'c mn si cr ni mo cu v al ti s p fe co nb b n zr total_alloying_pct carbon_equivalent mn_c_ratio cr_mo_total ni_cr_total'.split()
MAT = 'c si mn p s ni cr mo cu v al n nb_ta ceq temperature_c total_alloying_pct carbon_equivalent_calc mn_c_ratio cr_mo_total is_elevated_temp'.split()
TASKS = [('steel_db','strength_category'), ('steel_db','tensile_strength_mpa'), ('steel_db','yield_strength_mpa'), ('steel_db','ductility_pct'), ('matnavi','tensile_strength_mpa'), ('matnavi','proof_stress_mpa')]

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def load(name):
    path = ROOT / 'data' / 'processed' / f'{name}_features.csv'
    raw = pd.read_csv(path)
    df = raw.drop_duplicates().copy()
    if name == 'matnavi':
        df = df.loc[~df.is_outlier.astype(bool)].copy()
    else:
        df['strength_category'] = create_strength_categories(df)
    group = 'name' if name == 'steel_db' else 'alloy_code'
    assert not df[group].isna().any()
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'split.csv'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprint = folder / 'dataset_sha256.txt'
    if manifest.exists():
        if fingerprint.read_text().strip() != digest:
            raise RuntimeError('Dataset changed; use a new experiment directory.')
        split = pd.read_csv(manifest).set_index('row_id')['partition']
        assert set(split.index) == set(df.index) and set(split.unique()) == {'train','test'}
        train, test = df.loc[split[split=='train'].index], df.loc[split[split=='test'].index]
    else:
        if name == 'steel_db':
            a,b = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, df.strength_category, df[group]))
        else:
            a,b = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(df,groups=df[group]))
        train,test = df.iloc[a],df.iloc[b]
        pd.DataFrame({'row_id':df.index,'partition':np.where(df.index.isin(test.index),'test','train')}).to_csv(manifest,index=False)
        fingerprint.write_text(digest)
    assert not set(train[group]) & set(test[group])
    assert not set(train.index) & set(test.index)
    pd.DataFrame([{'dataset':name,'original_rows':len(raw),'missing_cells':int(raw.isna().sum().sum()),'exact_duplicates':int(raw.duplicated().sum()),'flagged_excluded':len(raw.drop_duplicates())-len(df),'train_rows':len(train),'test_rows':len(test),'train_groups':train[group].nunique(),'test_groups':test[group].nunique()}]).to_csv(folder/'eda_summary.csv',index=False)
    return train,test,group

def eda(train,name):
    folder=OUT/name
    cols=STEEL if name=='steel_db' else MAT
    targets=[t for n,t in TASKS if n==name and t!='strength_category']
    train[cols+targets].describe().T.to_csv(folder/'training_feature_summary.csv')
    train.isna().sum().rename('missing').to_csv(folder/'training_missing.csv')
    corr=train[cols+targets].corr(numeric_only=True)
    fig,ax=plt.subplots(figsize=(12,10)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=7); ax.set_yticks(range(len(corr)),corr.columns,fontsize=7); fig.colorbar(im); fig.tight_layout(); fig.savefig(folder/'training_correlation.png'); plt.close(fig)
    train[targets].hist(figsize=(10,4)); plt.tight_layout(); plt.savefig(folder/'training_distributions.png'); plt.close('all')
    if name=='steel_db':
        counts=train.strength_category.value_counts(); counts.to_csv(folder/'training_class_counts.csv'); counts.plot.bar(); plt.tight_layout(); plt.savefig(folder/'training_class_counts.png'); plt.close()

def folds(X,y,g,classification,seed=SEED,n=3):
    if classification:
        result=list(StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(X,y,g))
    else:
        result=list(GroupKFold(n).split(X,y,g))
    for a,b in result:
        assert not set(g.iloc[a]) & set(g.iloc[b])
        if classification and (y.iloc[a].nunique()!=y.nunique() or y.iloc[b].nunique()!=y.nunique()):
            raise ValueError('Class missing from a grouped fold')
    return result

def wrap(model,cols):
    # imputation inside each fitted estimator, including each stacking base estimator.
    # ColumnTransformer retains named columns for legacy simple regression selector.
    num=[c for c in cols if c!='processing_condition']; cat=[c for c in cols if c=='processing_condition']
    if cat:
        pre=ColumnTransformer([('numeric',SimpleImputer(strategy='median'),num),('category',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
    else:
        pre=SimpleImputer(strategy='median').set_output(transform='pandas')
    return Pipeline([('impute',pre),('model',clone(model))])

def make(name,raw,X,y,g,classification):
    if name=='Stacking Classifier':
        est=clone(raw); est.set_params(estimators=[(n,wrap(m,list(X.columns))) for n,m in est.estimators],cv=folds(X,y,g,True,n=3)); return est
    return wrap(raw,list(X.columns))

def score(y,p,classification):
    return f1_score(y,p,average='macro',zero_division=0) if classification else -mean_absolute_error(y,p)

def grids(name):
    return {'AdaBoost Classifier':{'model__n_estimators':[30,60,100],'model__learning_rate':[.4,.8]},'Bagging Classifier':{'model__n_estimators':[30,50],'model__estimator__max_depth':[4,6,10]},'Support Vector Machine (SVM)':{'model__svm__C':[.5,2,8]},'Decision Tree':{'model__max_depth':[3,5,9]},'K-Nearest Neighbors (KNN)':{'model__knn__n_neighbors':[3,5,9]},'Logistic Regression':{'model__lr__C':[.1,1,10]},'Gaussian Naive Bayes':{'model__gnb__var_smoothing':[1e-10,1e-9,1e-8]},'Ridge Regression':{'model__regressor__alpha':[1,10,50]},'Lasso Regression':{'model__regressor__alpha':[.1,.5,2]},'Elastic Net Regression':{'model__regressor__alpha':[.1,.5,2]},'Polynomial Regression (Deg 2)':{'model__regressor__alpha':[10,50,100]},'Decision Tree Regressor':{'model__max_depth':[3,6,10]},'KNN Regressor':{'model__regressor__n_neighbors':[3,7,11]}}.get(name,{})

def candidates(dataset,classification):
    if classification:
        return {'Dummy baseline':DummyClassifier(strategy='most_frequent'),**get_base_classifiers(),**build_ensemble_models()}
    return {'Dummy baseline':DummyRegressor(strategy='median'),**get_regression_models(dataset)}

def develop(dataset,target,train,group):
    classification=target=='strength_category'; cols=STEEL if dataset=='steel_db' else MAT
    X=train[cols]; y=train[target]; g=train[group]; models=candidates(dataset,classification)
    folder=OUT/dataset/target; folder.mkdir(exist_ok=True)
    if (folder/'final_test_metrics.json').exists(): raise RuntimeError('Final evaluation already done; do not retune on this experiment.')
    cv=folds(X,y,g,classification)+ (folds(X,y,g,True,seed=43) if classification else [])
    records=[]
    for name,raw in models.items():
        for i,(a,b) in enumerate(cv):
            xa,ya,ga=X.iloc[a],y.iloc[a],g.iloc[a]; est=make(name,raw,xa,ya,ga,classification); est.fit(xa,ya); p=est.predict(X.iloc[b]); records.append({'model':name,'fold':i,'score':score(y.iloc[b],p,classification)})
        print(dataset,target,name,flush=True)
    pd.DataFrame(records).to_csv(folder/'cv_folds.csv',index=False)
    summary=pd.DataFrame(records).groupby('model').score.agg(['mean','std']).sort_values('mean',ascending=False); summary.to_csv(folder/'model_comparison.csv')
    # Tune the two highest-ranked tunable candidates; compare on identical outer folds.
    names=[n for n in summary.index if grids(n)][:2]; nested=[]; search_rows=[]
    for name in names:
        raw=models[name]
        for i,(a,b) in enumerate(cv[:3]):
            xa,ya,ga=X.iloc[a],y.iloc[a],g.iloc[a]; est=make(name,raw,xa,ya,ga,classification)
            scoring='f1_macro' if classification else 'neg_mean_absolute_error'
            gs=GridSearchCV(est,grids(name),cv=folds(xa,ya,ga,classification,n=3),scoring=scoring,error_score='raise',n_jobs=1)
            gs.fit(xa,ya); est.fit(xa,ya)
            nested.append({'model':name,'fold':i,'tuned':score(y.iloc[b],gs.predict(X.iloc[b]),classification),'untuned':score(y.iloc[b],est.predict(X.iloc[b]),classification),'params':str(gs.best_params_)})
            search_rows.extend([{'model':name,'outer_fold':i,'params':str(p),'mean_inner_score':m,'std_inner_score':s} for p,m,s in zip(gs.cv_results_['params'],gs.cv_results_['mean_test_score'],gs.cv_results_['std_test_score'])])
    pd.DataFrame(nested).to_csv(folder/'nested_cv.csv',index=False); pd.DataFrame(search_rows).to_csv(folder/'grid_search_results.csv',index=False)
    # Selection compares all untuned and tuned candidates on the same first three folds.
    options=[(float(v),n,False) for n,v in pd.DataFrame(records).query('fold < 3').groupby('model').score.mean().items()]
    options += [(float(v),n,True) for n,v in pd.DataFrame(nested).groupby('model').tuned.mean().items()]
    _,winner,tuned=max(options,key=lambda t:t[0]); raw=models[winner]; params={}
    est=make(winner,raw,X,y,g,classification)
    if tuned:
        gs=GridSearchCV(est,grids(winner),cv=cv,scoring='f1_macro' if classification else 'neg_mean_absolute_error',error_score='raise'); gs.fit(X,y); params=gs.best_params_; est=gs.best_estimator_
    else: est.fit(X,y)
    # Ablation: fixed selected configuration, identical validation folds, no holdout.
    engineered=cols[18:] if dataset=='steel_db' else ['total_alloying_pct','carbon_equivalent_calc','mn_c_ratio','cr_mo_total','is_elevated_temp']
    experiments={'full':cols,'without_engineered':[c for c in cols if c not in engineered],'without_cr_mo':[c for c in cols if c!='cr_mo_total']}
    # Simple linear model needs its named selector feature.
    if winner=='Simple Linear Regression': experiments={'full':cols,'without_cr_mo':experiments['without_cr_mo']}
    ab=[]
    for label,features in experiments.items():
        for i,(a,b) in enumerate(cv[:3]):
            xa=X.iloc[a][features]; ya=y.iloc[a]; ga=g.iloc[a]; m=make(winner,raw,xa,ya,ga,classification); m.set_params(**params); m.fit(xa,ya); ab.append({'experiment':label,'fold':i,'score':score(y.iloc[b],m.predict(X.iloc[b][features]),classification)})
    abdf=pd.DataFrame(ab); abdf.to_csv(folder/'ablation_folds.csv',index=False); absummary=abdf.groupby('experiment').score.agg(['mean','std']); absummary['delta_vs_full']=absummary['mean']-absummary.loc['full','mean']; absummary.to_csv(folder/'ablation.csv')
    # Explain on training validation fold, not final holdout.
    a,b=cv[0]; m=make(winner,raw,X.iloc[a],y.iloc[a],g.iloc[a],classification); m.set_params(**params); m.fit(X.iloc[a],y.iloc[a]); imp=permutation_importance(m,X.iloc[b],y.iloc[b],scoring='f1_macro' if classification else 'neg_mean_absolute_error',n_repeats=3,random_state=SEED); pd.DataFrame({'feature':cols,'mean':imp.importances_mean,'std':imp.importances_std}).sort_values('mean',ascending=False).to_csv(folder/'feature_importance.csv',index=False)
    joblib.dump(est,folder/'selected_model.joblib'); save_json(folder/'selection.json',{'model':winner,'tuned':tuned,'params':params,'features':cols,'score':'macro_F1' if classification else 'negative_MAE','seed':SEED,'note':'Historical data was previously explored; revised holdout is not independent external data.'})

def final(dataset,target,test):
    folder=OUT/dataset/target; lock=folder/'final_test_metrics.json'
    if lock.exists(): raise RuntimeError('Final test already evaluated; refusing repeat.')
    config=json.loads((folder/'selection.json').read_text()); model=joblib.load(folder/'selected_model.joblib'); X=test[config['features']]; y=test[target]; p=model.predict(X); classification=target=='strength_category'
    pd.DataFrame({'row_id':test.index,'actual':y,'predicted':p}).to_csv(folder/'final_predictions.csv',index=False)
    if classification:
        prob=model.predict_proba(X); classes=model.classes_; metrics={'accuracy':accuracy_score(y,p),'precision_macro':precision_score(y,p,average='macro',zero_division=0),'recall_macro':recall_score(y,p,average='macro',zero_division=0),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'roc_auc':roc_auc_score(y,prob,labels=classes,multi_class='ovr',average='macro')}; ConfusionMatrixDisplay.from_predictions(y,p,xticks_rotation=30); plt.tight_layout(); plt.savefig(folder/'confusion_matrix.png'); plt.close()
        for i,c in enumerate(classes):
            fpr,tpr,_=roc_curve(y==c,prob[:,i]); plt.plot(fpr,tpr,label=c)
        plt.plot([0,1],[0,1],'--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(); plt.tight_layout(); plt.savefig(folder/'roc.png'); plt.close(); pd.DataFrame({'actual':y,'predicted':p,'material':test['name']}).loc[y!=p].to_csv(folder/'errors.csv',index=False)
    else:
        metrics={'mae':mean_absolute_error(y,p),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':r2_score(y,p)}; plt.scatter(y,p,alpha=.5); lo=min(min(y),min(p)); hi=max(max(y),max(p)); plt.plot([lo,hi],[lo,hi],'--'); plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.tight_layout(); plt.savefig(folder/'actual_vs_predicted.png'); plt.close()
    save_json(lock,metrics); print(metrics)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','develop','final']); parser.add_argument('--task',choices=['classification','regression','all'],default='classification'); args=parser.parse_args()
    if args.stage=='prepare':
        for name in ['steel_db','matnavi']:
            train,_,_=load(name); eda(train,name)
        return
    for dataset,target in TASKS:
        if args.task!='all' and (target=='strength_category')!=(args.task=='classification'): continue
        train,test,group=load(dataset)
        if args.stage=='develop': develop(dataset,target,train,group)
        else: final(dataset,target,test)

if __name__=='__main__': main()
