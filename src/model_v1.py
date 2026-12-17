# Novartis v1 ensemble, see notebooks/train_v1.py
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.model_selection import KFold
from scipy.stats import rankdata
BASE='/kaggle/input/competitions/novartis-breastcancer'
def conc(t,r,e):
    t=np.asarray(t);r=np.asarray(r);e=np.asarray(e);num=den=0.
    for i in range(len(t)):
        if e[i]!=1: continue
        m=t>t[i];den+=m.sum();num+=(r[m]<r[i]).sum()+0.5*(r[m]==r[i]).sum()
    return num/den
def agg(split,name,day,cols):
    d=pd.read_csv(f'{BASE}/{split}/{name}.csv').sort_values(['USUBJID',day])
    g=d.groupby('USUBJID'); out=pd.DataFrame(index=g.size().index)
    out[f'{name}_n']=g.size(); out[f'{name}_day_max']=g[day].max(); out[f'{name}_day_min']=g[day].min()
    for c in cols:
        out[f'{name}_{c}_mean']=g[c].mean(); out[f'{name}_{c}_last']=g[c].last()
        out[f'{name}_{c}_first']=g[c].first(); out[f'{name}_{c}_std']=g[c].std()
        out[f'{name}_{c}_chg']=out[f'{name}_{c}_last']-out[f'{name}_{c}_first']
    return out.reset_index()
SPECS=[('VS','VSTESTDAY',['HRTRATE','DIABP','SYSBP','WEIGHT','HEIGHT']),
('ECOG','ECOGDAY',['ECOG']),('ECG','ECGDAY',['QTCFTIME','QTINTERV','QTINTERCAT','QRSINTERV','PRINTERV','RRINTERV','EGHEARTRAT']),
('QS1','QSDAY',['SCORE1','SCORE2','SCORE3']),('QS2','QSDAY',['SCORE4','SCORE5']),
('PriorMED','PTMEDSTARTDAY',['PTMEDNAM','PTMEDENDDAY','PTMEDSET','PTMEDBRESP','PTMEDREAS']),
('PriorRAD','RADIOSTARTDAY',['RADIOENDDAY','RADIOSET','RADIOLOC']),
('PriorSUR','SURGERYDAY',['SURGERYRESIDIS'])]
def build(split):
    d=pd.read_csv(f'{BASE}/{split}.csv')
    for name,day,cols in SPECS:
        d=d.merge(agg(split,name,day,cols),on='USUBJID',how='left')
    return d
train=build('train'); test=build('test')
print(train.shape,test.shape)
drop=['USUBJID','PROGRESS','PROGRESSDAY','STUDYTYPE']
feats=[c for c in train.columns if c not in drop and c in test.columns]
X=train[feats].apply(pd.to_numeric,errors='coerce'); Xt=test[feats].apply(pd.to_numeric,errors='coerce')
X=X.replace([np.inf,-np.inf],np.nan); Xt=Xt.replace([np.inf,-np.inf],np.nan)
keep=[c for c in feats if X[c].notna().mean()>0.02 and X[c].nunique(dropna=True)>1]
X,Xt=X[keep],Xt[keep]; print('features',len(keep))
y=-np.log1p(train['PROGRESSDAY'].values); w=np.where(train['PROGRESS'].values==1,1.0,0.5)
kf=KFold(5,shuffle=True,random_state=42)
oof_h=np.zeros(len(train)); oof_e=np.zeros(len(train)); tp_h=np.zeros(len(test)); tp_e=np.zeros(len(test))
for tr,va in kf.split(X):
    h=HistGradientBoostingRegressor(max_iter=500,learning_rate=0.035,max_depth=3,min_samples_leaf=20,l2_regularization=0.1,random_state=42)
    h.fit(X.iloc[tr],y[tr],sample_weight=w[tr]); oof_h[va]=h.predict(X.iloc[va]); tp_h+=h.predict(Xt)/5
    med=X.iloc[tr].median()
    e=ExtraTreesRegressor(n_estimators=600,min_samples_leaf=5,max_features=0.5,n_jobs=-1,random_state=42)
    e.fit(X.iloc[tr].fillna(med),y[tr],sample_weight=w[tr]); oof_e[va]=e.predict(X.iloc[va].fillna(med)); tp_e+=e.predict(Xt.fillna(med))/5
for name,o in [('HGB',oof_h),('ExtraTrees',oof_e)]:
    print(name,'OOF C-index',round(conc(train['PROGRESSDAY'],o,train['PROGRESS']),4))
oof=0.6*rankdata(oof_h)/len(oof_h)+0.4*rankdata(oof_e)/len(oof_e)
print('Ensemble OOF C-index',round(conc(train['PROGRESSDAY'],oof,train['PROGRESS']),4))
pred=0.6*rankdata(tp_h)/len(tp_h)+0.4*rankdata(tp_e)/len(tp_e) if len(test)>1 else tp_h
sub=pd.DataFrame({'USUBJID':test['USUBJID'],'prediction':pred})
sub.to_csv('submission.csv',index=False); print(sub.to_string())
