from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O=Path(__file__).resolve().parent.parent
D=O/'figures/source_data'
O=O/'generated_figures'
for folder in ['Editable_SVG','Figure_Previews']:(O/folder).mkdir(parents=True,exist_ok=True)
core=pd.read_csv(D/'chance_core.csv')
null=pd.read_csv(D/'label_shuffle.csv')
probe=pd.read_csv(D/'identity_probe.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
colors=['#47779B','#A6AFB7','#BF9357','#40877F']
def save(fig,n):
 for ext,folder in [('svg','Editable_SVG'),('png','Figure_Previews'),('pdf','Figure_Previews')]:fig.savefig(O/f'{folder}/{n}.{ext}',dpi=300,facecolor='white')
 plt.close(fig)
# panels use equal positions; all 12 conditions
pops=['CIKM','rumor3','full4']; print('populations',core.population.unique(),core.protocol.unique(),null.population.unique());pops=list(dict.fromkeys(['CIKM']+list(core.population.unique())))
labels={'CIKM':'CIKM','rumor3':'Rumor-only','full4':'Four-class','rumor_only':'Rumor-only','full':'Four-class'}
order=[(p,e) for p in pops for e in ['roberta','bertweet']]; names=[labels.get(p,p)+' · '+('RoBERTa' if e=='roberta' else 'BERTweet') for p,e in order]
def ordered(df):return df.set_index(['population','encoder']).loc[order].reset_index()
protocols=['random_duplicate_blocked','group_separated']; print(core[['population','protocol']].drop_duplicates())
fig,axs=plt.subplots(1,2,figsize=(7.1,3.35),sharey=True);y=np.arange(len(order))
for i,(ax,pr) in enumerate(zip(axs,protocols)):
 t=ordered(core[core.protocol==pr]);ax.axvline(0,color='#777',lw=.8,ls='--');ax.hlines(y,t.ci_low*100,t.ci_high*100,color=colors[0],lw=1.5);ax.scatter(t.delta*100,y,color=colors[0],s=24,zorder=3);ax.set_title(('a  Duplicate-blocked random' if i==0 else 'b  Group-separated'),loc='left',fontweight='bold');ax.set_xlabel('Macro-F1 difference (pp)');ax.set_xlim(-6,22);ax.set_yticks(y,names);ax.invert_yaxis() if i==0 else None
fig.subplots_adjust(left=.27,right=.98,bottom=.17,top=.88,wspace=.22);save(fig,'Fig07_chance')
fig,axs=plt.subplots(1,2,figsize=(7.1,3.4),sharey=True)
for i,(ax,pr) in enumerate(zip(axs,protocols)):
 t=null.query("metric=='macro_f1' and protocol==@pr");s=ordered(t[t['null']=='sample_shuffle']);g=ordered(t[t['null']=='size_matched_group_shuffle']);ax.scatter(s.observed,y,color=colors[0],label='Observed',s=25,zorder=3);ax.hlines(y-.14,s.null_min,s.null_max,color=colors[1],lw=2);ax.scatter(s.null_mean,y-.14,color=colors[1],s=18,label='Sample shuffle');ax.hlines(y+.14,g.null_min,g.null_max,color=colors[2],lw=2);ax.scatter(g.null_mean,y+.14,color=colors[2],s=18,label='Group shuffle');ax.set_yticks(y,names);ax.set_xlim(.20,.52);ax.set_title(('a  Duplicate-blocked random' if i==0 else 'b  Group-separated'),loc='left',fontweight='bold');ax.set_xlabel('Pooled macro-F1');ax.invert_yaxis() if i==0 else None
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.59,.005));fig.subplots_adjust(left=.27,right=.98,bottom=.24,top=.88,wspace=.22);save(fig,'Fig08_shuffle')
fig,ax=plt.subplots(figsize=(7.1,3.4));
for i,m in enumerate(['original','group_random','group_mean','group_LEACE']):
 t=ordered(probe[probe.method==m]);ax.barh(y+(i-1.5)*.17,t.accuracy*100,height=.15,color=colors[i],label=['Original','Rank-matched random','Mean projection','LEACE'][i])
t=ordered(probe[probe.method=='group_LEACE']);ax.scatter(t.majority_accuracy*100,y,marker='|',s=85,color='#222',label='Majority group',zorder=5);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('Seen-group accuracy (%)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=3,frameon=False,fontsize=7);fig.subplots_adjust(left=.27,right=.98,bottom=.15,top=.78);save(fig,'Fig09_identity')
