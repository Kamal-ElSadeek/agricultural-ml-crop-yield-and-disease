import pandas as pd, numpy as np, json, glob
from boot import *
E="/mnt/user-data/uploads/Farm research/Paper1_Yield_Project/12_r3_outputs/E_report/"
OUT={}
# --- R2 tuned (original) + combo
T=pd.read_csv('R2_tuned_boot.csv')
P=read('/home/claude/p2/res/11_hpo_outputs/predictions')
A=P.groupby(['crop','model','country','year'],as_index=False).agg(y=('y_true','first'),p=('y_pred','mean'))
rows=[]
for c in A.crop.unique():
    W=A[A.crop==c].pivot_table(index=['country','year'],columns='model',values='p')
    y=A[A.crop==c].groupby(['country','year']).y.first()
    d=pd.DataFrame({'y':y,'p':W[['Persistence','DampedETS','PARC']].mean(axis=1),'pe':W.Persistence}).reset_index()
    o=boot(d);o.update(crop=c,model='Combo');rows.append(o)
T=pd.concat([T,pd.DataFrame(rows)],ignore_index=True)
T['sig_both']=(T.r_hi_key<1)&(T.r_hi_cty<1)
T['sig_cty']=(T.r_hi_cty<1)
T.to_csv('/home/claude/p2/v4/T8_tuned_original.csv',index=False)
# conformal
cov={}
for (c,m),g in P.groupby(['crop','model']):
    if m=='PARC':
        a=g.groupby(['country','year']).agg(y=('y_true','first'),lo=('lo','mean'),hi=('hi','mean'),p=('y_pred','mean'))
        cov[c]=(round(((a.y>=a.lo)&(a.y<=a.hi)).mean()*100,1), round(((a.hi-a.lo)/a.p).mean()*100,1))
OUT['parc_conformal']=cov
# pools
pools=[]
for f in glob.glob('/home/claude/p2/res/11_hpo_outputs/best_params/*.json'):
    j=json.load(open(f))
    if 'pool' in j['params']: pools.append((j['crop'],j['model'],j['params']['pool'],j['params'].get('target'),j['params'].get('lam')))
pp=pd.DataFrame(pools,columns=['crop','model','pool','target','lam'])
OUT['pool_counts']=pp.pool.value_counts().to_dict(); OUT['target_counts']=pp.target.value_counts(dropna=False).to_dict(); OUT['n_pairs']=len(pp)
# --- R3 calendar tuned and rolling: flags
C=pd.read_csv(E+'C_tuned.csv'); C['sig_both']=(C.ratio_hi_key<1)&(C.ratio_hi_country<1); C['sig_cty']=C.ratio_hi_country<1
D=pd.read_csv(E+'D_rolling_origin.csv'); D['sig_both']=(D.ratio_hi_key<1)&(D.ratio_hi_country<1); D['sig_cty']=D.ratio_hi_country<1
C.to_csv('/home/claude/p2/v4/T9_calendar_tuned.csv',index=False); D.to_csv('/home/claude/p2/v4/T9_rolling.csv',index=False)
for nm,X,mc in [('orig',T,'model'),('cal',C,'model')]:
    for c,g in X.groupby('crop'):
        print(nm,c,'both:',list(g[g.sig_both].model),'cty-only:',list(g[g.sig_cty&~g.sig_both].model))
for (o,c),g in D.groupby(['origins','crop']):
    print('roll',o[:8],c,'both:',list(g[g.sig_both].model),'cty-only:',list(g[g.sig_cty&~g.sig_both].model))
# precise borderline
print(T[T.model.isin(['Combo'])][['crop','ratio','r_lo_key','r_hi_key','r_lo_cty','r_hi_cty','R2','MAPE']].round(4))
R1=pd.read_csv('R1_clean_boot.csv')
print(R1[R1.model=='StackedEnsemble'][['crop','gain','g_lo_key','g_hi_key','g_lo_cty','g_hi_cty']].round(5))
print('cty excl 0:',R1[(R1.g_lo_cty>0)][['crop','model','g_lo_cty']].round(5).values.tolist())
print('key excl 0:',R1[(R1.g_lo_key>0)][['crop','model','g_lo_key']].round(5).values.tolist())
print(OUT)
# mean of seeds R2 for calendar new models
B=pd.read_csv(E+'B_clean_calendar_lags.csv')
print(B[B.model.str.contains('GNN|TCN_TFT')][['crop','model','R2','R2_mean_of_seeds','ratio']].round(3))
# calendar untuned: worse than persistence counts
for c,g in B[~B.model.isin(['Persistence','Drift','GNN_TST','GNN_TST_July','TCN_TFT'])].groupby('crop'):
    print(c,'n models',len(g),'ratio>1:',list(g[g.ratio>1].model))
json.dump(OUT,open('/home/claude/p2/v4/numbers.json','w'),indent=1,default=str)
