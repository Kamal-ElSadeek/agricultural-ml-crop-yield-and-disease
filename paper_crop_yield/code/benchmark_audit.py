"""
benchmark_audit.py — reproducible protocol audit for the Mediterranean cereal
yield study (yield_df.csv, FAO + World Bank).

Produces every number in the benchmark audit:
  1. dataset integrity  : duplicate keys, zero-variance rainfall
  2. protocol sensitivity: A random+dupes / B random+dedup / C forward+dedup
  3. pooled-vs-per-crop  : decomposition of the inflated pooled R2
  4. head-to-head        : your model exports vs persistence and drift baselines
                           on identical de-duplicated rows

Usage:  python benchmark_audit.py --data yield_df.csv --preds <dir with pred_*.csv>
Requires: pandas, numpy, scikit-learn


# ============ 1-2. DATA INTEGRITY + PROTOCOL SENSITIVITY ============
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

d = pd.read_csv('/mnt/user-data/uploads/Farm research/code/yield_df.csv').drop(columns=['Unnamed: 0'])
d = d.rename(columns={'hg/ha_yield':'y','average_rain_fall_mm_per_year':'rain','pesticides_tonnes':'pest','avg_temp':'temp'})

def prep(df):
    X = pd.get_dummies(df[['Area','Item','Year','rain','pest','temp']], columns=['Area','Item'])
    return X, df['y'].values

def ev(m,Xtr,ytr,Xte,yte):
    m.fit(Xtr,ytr); p=m.predict(Xte)
    return dict(R2=r2_score(yte,p), RMSE=np.sqrt(mean_squared_error(yte,p)),
                MAE=mean_absolute_error(yte,p), MAPE=np.mean(np.abs((yte-p)/yte))*100, n=len(yte))

models = {'DecisionTree':lambda: DecisionTreeRegressor(random_state=0),
          'RandomForest':lambda: RandomForestRegressor(n_estimators=300,random_state=0,n_jobs=-1),
          'GradBoost':lambda: GradientBoostingRegressor(random_state=0)}

print('DATA: rows',len(d),'| unique (Area,Item,Year):',len(d.drop_duplicates(['Area','Item','Year'])))
scen = {}

# A) published-style protocol: full data, random 70/30
X,y = prep(d); Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.3,random_state=42)
scen['A. Random split, duplicates kept (published protocol)'] = {k:ev(f(),Xtr,ytr,Xte,yte) for k,f in models.items()}

# B) dedup then random split
dd = d.drop_duplicates(['Area','Item','Year']).reset_index(drop=True)
X,y = prep(dd); Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.3,random_state=42)
scen['B. Random split, duplicates removed'] = {k:ev(f(),Xtr,ytr,Xte,yte) for k,f in models.items()}

# C) dedup + forward temporal split (train <=2010, test 2011-2013)
tr = dd[dd.Year<=2010]; te = dd[dd.Year>=2011]
Xa,_ = prep(dd); Xtr = Xa.loc[tr.index]; Xte = Xa.loc[te.index]
scen['C. Forward split 2011-13, duplicates removed'] = {k:ev(f(),Xtr,tr.y.values,Xte,te.y.values) for k,f in models.items()}

# D) same as C but WITH duplicates (what a naive temporal split does)
tr2 = d[d.Year<=2010]; te2 = d[d.Year>=2011]
Xb,_ = prep(d); 
scen['D. Forward split 2011-13, duplicates kept'] = {k:ev(f(),Xb.loc[tr2.index],tr2.y.values,Xb.loc[te2.index],te2.y.values) for k,f in models.items()}

for s,res in scen.items():
    print('\n'+s)
    print(f"  {'model':<14}{'R2':>8}{'RMSE':>10}{'MAE':>9}{'MAPE%':>8}{'n_test':>8}")
    for k,m in res.items():
        print(f"  {k:<14}{m['R2']:>8.4f}{m['RMSE']:>10.0f}{m['MAE']:>9.0f}{m['MAPE']:>8.2f}{m['n']:>8}")


# ============ 3. POOLED VS PER-CROP + MATCHED BASELINES ============
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

MED = {"Albania","Algeria","Bosnia and Herzegovina","Croatia","Cyprus","Egypt","France","Greece",
"Israel","Italy","Lebanon","Libya","Malta","Monaco","Montenegro","Morocco","Slovenia","Spain",
"Syria","Tunisia","Turkey","State of Palestine"}
CROPS = ["Wheat","Maize","Rice, paddy"]

d = pd.read_csv('/mnt/user-data/uploads/Farm research/code/yield_df.csv').drop(columns=['Unnamed: 0'])
d = d.rename(columns={'hg/ha_yield':'y','average_rain_fall_mm_per_year':'rain','pesticides_tonnes':'pest','avg_temp':'temp'})

def m4(yt,yp):
    return dict(R2=r2_score(yt,yp),RMSE=np.sqrt(mean_squared_error(yt,yp)),
                MAE=mean_absolute_error(yt,yp),MAPE=np.mean(np.abs((yt-yp)/yt))*100,n=len(yt))

print("### 1. Global pooled model (published protocol A) — decomposed per crop")
X = pd.get_dummies(d[['Area','Item','Year','rain','pest','temp']],columns=['Area','Item']); y=d['y'].values
Xtr,Xte,ytr,yte,itr,ite = train_test_split(X,y,d.index,test_size=0.3,random_state=42)
rf=RandomForestRegressor(n_estimators=300,random_state=0,n_jobs=-1).fit(Xtr,ytr); p=rf.predict(Xte)
print(f"  pooled across 10 crops : R2={r2_score(yte,p):.4f}")
te=d.loc[ite].copy(); te['p']=p
for c in CROPS+['Potatoes','Cassava']:
    s=te[te.Item==c]; mm=m4(s.y.values,s.p.values)
    print(f"  within-crop {c:<14}: R2={mm['R2']:.4f}  RMSE={mm['RMSE']:.0f}  MAPE={mm['MAPE']:.1f}%  n={mm['n']}")

print("\n### 2. Mediterranean per-crop, forward split (last 3 yrs per country), dedup — matched to Kamal's protocol")
dm = d[d.Area.isin(MED) & d.Item.isin(CROPS)].drop_duplicates(['Area','Item','Year']).sort_values(['Area','Item','Year'])
for L in (1,2,3):
    dm[f'lag{L}'] = dm.groupby(['Area','Item'])['y'].shift(L)
rows=[]
for c in CROPS:
    dc = dm[dm.Item==c].dropna(subset=['lag1','lag2','lag3','rain','pest','temp'])
    te_idx=[]
    for a,g in dc.groupby('Area'):
        yrs=sorted(g.Year.unique())
        if len(yrs)>3: te_idx += list(g[g.Year.isin(yrs[-3:])].index)
    tr = dc.drop(index=te_idx); te = dc.loc[te_idx]
    feats_nowcast = ['rain','pest','temp','lag1','lag2','lag3']
    feats_lagonly = ['lag1','lag2','lag3']
    for name,F in [('RF (nowcast feats)',feats_nowcast),('RF (lags only)',feats_lagonly)]:
        rf=RandomForestRegressor(n_estimators=500,random_state=0,n_jobs=-1).fit(tr[F],tr.y)
        rows.append((c,name)+tuple(m4(te.y.values,rf.predict(te[F])).values()))
    # naive persistence baseline
    rows.append((c,'Persistence (y_t = y_t-1)')+tuple(m4(te.y.values,te.lag1.values).values()))
    # linear trend baseline per country
    pred=[]
    for _,r in te.iterrows(): pred.append(r.lag1 + (r.lag1-r.lag2))
    rows.append((c,'Linear drift')+tuple(m4(te.y.values,np.array(pred)).values()))
r=pd.DataFrame(rows,columns=['crop','model','R2','RMSE','MAE','MAPE','n'])
pd.set_option('display.width',200)
print(r.to_string(index=False,float_format=lambda v:f'{v:,.3f}'))


# ============ 4. YOUR MODELS VS BASELINES, IDENTICAL ROWS ============
import pandas as pd, numpy as np, glob, os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
R='/root/agri/crop_yield_forecasting/results/predictions/'
d=pd.read_csv('/mnt/user-data/uploads/Farm research/code/yield_df.csv').drop(columns=['Unnamed: 0'])
d=d.rename(columns={'hg/ha_yield':'y','average_rain_fall_mm_per_year':'rain','pesticides_tonnes':'pest','avg_temp':'temp'})
d=d.drop_duplicates(['Area','Item','Year']).sort_values(['Area','Item','Year'])
d['lag1']=d.groupby(['Area','Item']).y.shift(1); d['lag2']=d.groupby(['Area','Item']).y.shift(2)
key=d.set_index(['Area','Item','Year'])

def m4(yt,yp):
    yt=np.asarray(yt,float);yp=np.asarray(yp,float)
    return (r2_score(yt,yp),np.sqrt(mean_squared_error(yt,yp)),mean_absolute_error(yt,yp),np.mean(abs((yt-yp)/yt))*100,len(yt))

CFG={'Wheat':('pred_tst_country_wheat_optuna.csv',{'TST+Country':'pred_tst_country_wheat_optuna.csv','RF (repo)':'pred_rf_wheat.csv','Hybrid TCN-TFT':'pred_hybrid_tcn_tft_wheat_optuna.csv','TST':'pred_tst_wheat_optuna.csv','TCN (Optuna)':'pred_tcn_wheat_optuna.csv'},{'GRU':'pred_gru_wheat_random_asha.csv','LSTM':'pred_lstm_wheat_optuna.csv','GNN+TST':'pred_gnn_tst_wheat_ga.csv'}),
 'Maize':('pred_tst_country_maize_optuna.csv',{'TST+Country':'pred_tst_country_maize_optuna.csv','RF (repo)':'pred_rf_maize.csv','Hybrid TCN-TFT':'pred_hybrid_tcn_tft_maize_optuna.csv','TST':'pred_tst_maize_optuna.csv','TCN (Optuna)':'pred_tcn_maize_optuna.csv'},{'GRU':'pred_gru_maize_random_asha.csv','LSTM':'pred_lstm_maize_optuna.csv','GNN+TST':'pred_gnn_tst_maize_ga.csv'}),
 'Rice, paddy':('pred_tst_country_rice_paddy_optuna.csv',{'TST+Country':'pred_tst_country_rice_paddy_optuna.csv','Hybrid TCN-TFT':'pred_hybrid_tcn_tft_rice_paddy_optuna.csv','TST':'pred_tst_rice_paddy_optuna.csv','TCN (Optuna)':'pred_tcn_rice_paddy_optuna.csv'},{'GRU':'pred_gru_rice_paddy_random_asha.csv','LSTM':'pred_lstm_rice_paddy_optuna.csv','GNN+TST':'pred_gnn_tst_rice_paddy_ga.csv'})}

for crop,(anchor,keyed,unkeyed) in CFG.items():
    a=pd.read_csv(R+anchor)
    au=a.groupby(['country','year'],as_index=False).agg(y_true=('y_true','first'))
    ks=set(zip(au.country,au.year))
    rows=[]
    # persistence + drift on these exact rows
    pl1=[];pl2=[];yt=[]
    for _,r in au.iterrows():
        rec=key.loc[(r.country,crop,r.year)]
        pl1.append(float(rec.lag1)); pl2.append(float(rec.lag2)); yt.append(float(r.y_true))
    pl1=np.array(pl1);pl2=np.array(pl2);yt=np.array(yt)
    rows.append(('Persistence (y_t-1)',)+m4(yt,pl1))
    rows.append(('Linear drift',)+m4(yt,2*pl1-pl2))
    for name,f in keyed.items():
        x=pd.read_csv(R+f); pc=[c for c in x.columns if c.startswith('y_pred')][0]
        x=x[[(c,y) in ks for c,y in zip(x.country,x.year)]]
        u=x.groupby(['country','year'],as_index=False).agg(yt=('y_true','first'),yp=(pc,'mean'))
        u=u.merge(au,on=['country','year'])
        rows.append((name,)+m4(u.y_true,u.yp))
    for name,f in unkeyed.items():
        x=pd.read_csv(R+f); pc=[c for c in x.columns if c.startswith('y_pred')][0]
        # labels broken: align by sorting y_true (row set is identical to anchor's raw rows)
        x=x.sort_values('y_true').reset_index(drop=True)
        ar=a.sort_values('y_true').reset_index(drop=True)
        assert np.allclose(x.y_true.values,ar.y_true.values)
        x=pd.DataFrame({'country':ar.country,'year':ar.year,'y_true':x.y_true,'yp':x[pc]})
        u=x.groupby(['country','year'],as_index=False).agg(y_true=('y_true','first'),yp=('yp','mean'))
        rows.append((name+' *',)+m4(u.y_true,u.yp))
    t=pd.DataFrame(rows,columns=['model','R2','RMSE','MAE','MAPE%','n']).sort_values('R2',ascending=False)
    print(f"\n### {crop}  (unique country-year test rows, duplicates removed)")
    print(t.to_string(index=False,float_format=lambda v:f'{v:,.3f}'))
print("\n* deep-model rows: country/year labels reconstructed by y_true alignment (their exported labels are corrupt); duplicate-row averaging may differ slightly from the true assignment.")
