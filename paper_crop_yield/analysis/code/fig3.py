import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':8})
T=pd.read_csv('/home/claude/p2/ana/R1_clean_boot.csv')
T=T[~T.model.isin(['Persistence','Drift','StackedEnsemble'])]
order=['TCN','SVR','ExtraTrees','GRU','XGBoost','RandomForest','GradientBoosting','LSTM','DNN','CNN','TST_Country','TST','AdaBoost']
fig,axs=plt.subplots(1,3,figsize=(4.79,3.75),sharey=True)
for ax,(crop,lab) in zip(axs,[('Wheat','Wheat'),('Maize','Maize'),('Rice, paddy','Rice')]):
    g=T[T.crop==crop].set_index('model').loc[order]
    y=np.arange(len(order))[::-1]
    ax.hlines(y+0.13,g.g_lo_key,g.g_hi_key,color='#9a9a9a',lw=1.6,label='Country-year resampling')
    ax.hlines(y-0.13,g.g_lo_cty,g.g_hi_cty,color='#1f4e79',lw=0.9,label='Country resampling')
    ax.plot(g.gain,y,'o',color='#222222',ms=3.6,zorder=3,label='Point estimate')
    ax.axvline(0,color='#d62728',ls='--',lw=0.9)
    ax.set_title(lab,fontsize=9)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7)
axs[0].set_yticks(np.arange(len(order))[::-1]); axs[0].set_yticklabels(order)
fig.supxlabel('R² gain over persistence (95% CI)',fontsize=8,y=0.075)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h[::-1],l[::-1],loc='lower center',ncol=3,fontsize=6.5,frameon=False,bbox_to_anchor=(0.55,0.0))
fig.tight_layout(rect=(0,0.07,1,1))
fig.savefig('fig3_v4.png',dpi=300)
