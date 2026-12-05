import numpy as np, pandas as pd
from pathlib import Path
CROPS=["Wheat","Maize","Rice, paddy"]
def slug(c): return c.replace(", ","_").lower()
def r2(y,p):
    ss=((y-y.mean())**2).sum(); return 1-((p-y)**2).sum()/ss
def boot(df,B=2000,seed=0):
    y,p,pe=df.y.values.astype(float),df.p.values.astype(float),df.pe.values.astype(float)
    o=dict(n=len(df),R2=r2(y,p),R2p=r2(y,pe),gain=r2(y,p)-r2(y,pe),ratio=np.sqrt(((p-y)**2).mean()/((pe-y)**2).mean()),MAPE=100*np.mean(np.abs(p-y)/y))
    rng=np.random.default_rng(seed)
    U={"key":[np.array([i]) for i in range(len(df))],"cty":list(df.groupby("country").indices.values())}
    for lab,u in U.items():
        g=[];rt=[]
        for _ in range(B):
            idx=np.concatenate([u[j] for j in rng.integers(0,len(u),len(u))])
            yy,pp,ee=y[idx],p[idx],pe[idx]
            if ((ee-yy)**2).sum()==0: continue
            g.append(r2(yy,pp)-r2(yy,ee)); rt.append(np.sqrt(((pp-yy)**2).mean()/((ee-yy)**2).mean()))
        o[f"g_lo_{lab}"],o[f"g_hi_{lab}"]=np.percentile(g,2.5),np.percentile(g,97.5)
        o[f"r_lo_{lab}"],o[f"r_hi_{lab}"]=np.percentile(rt,2.5),np.percentile(rt,97.5)
        o[f"g_bm_{lab}"]=np.mean(g)
    return o
def read(folder):
    P=[]
    for f in sorted(Path(folder).glob("*.csv")):
        rest,seed=f.stem.rsplit("_s",1)
        crop=next((c for c in CROPS if rest.endswith(slug(c))),None)
        if crop is None or not seed.isdigit(): continue
        d=pd.read_csv(f); d["model"]=rest[:-len(slug(crop))-1]; d["crop"]=crop; d["seed"]=int(seed); P.append(d)
    return pd.concat(P,ignore_index=True)
def table(P):
    seedR2=P.groupby(["crop","model","seed"]).apply(lambda g: r2(g.y_true.values,g.y_pred.values)).groupby(["crop","model"]).mean()
    A=P.groupby(["crop","model","country","year"],as_index=False).agg(y=("y_true","first"),p=("y_pred","mean"))
    rows=[]
    for crop in A.crop.unique():
        pe=A[(A.crop==crop)&(A.model=="Persistence")].set_index(["country","year"]).p
        for m,g in A[A.crop==crop].groupby("model"):
            g=g.set_index(["country","year"]).join(pe.rename("pe"),how="inner").reset_index()
            o=boot(g); o.update(crop=crop,model=m,R2_seedmean=seedR2[(crop,m)]); rows.append(o)
    return pd.DataFrame(rows)
