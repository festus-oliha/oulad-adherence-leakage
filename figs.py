import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#888","axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.axisbelow":True})
B1, B2, G = "#257de0", "#f47230", "#9aa0a6"
R = pd.read_pickle("results.pkl")
rf = R[R.model=="Random forest"]
splits = ["random rows (70/10/20)","grouped by student (80/20)","temporal (2013 -> 2014)"]
lab = ["Random rows","Grouped by student","Temporal\n(2013 → 2014)"]
fig, ax = plt.subplots(figsize=(6.2,3.5)); x=np.arange(3); w=0.36
c=[rf[(rf.split==s)&(rf.regime=="concurrent")].R2.item() for s in splits]
l=[rf[(rf.split==s)&(rf.regime=="lagged")].R2.item() for s in splits]
b1=ax.bar(x-w/2,c,w-0.03,color=B1,label="Same-week features"); b2=ax.bar(x+w/2,l,w-0.03,color=B2,label="Previous-weeks features")
for b,v in list(zip(b1,c))+list(zip(b2,l)): ax.text(b.get_x()+b.get_width()/2,v+0.015,f"{v:.2f}",ha="center",fontsize=8)
act=R[(R.split==splits[1])&(R.model=="Any-activity indicator only")].R2.item()
ax.axhline(act,color=G,ls="--",lw=1,label="Any-activity indicator alone")
ax.axhline(0.957,color="#555",ls=":",lw=1,label="Prototype model (reported R² 0.957)")
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("Test R² (random forest)"); ax.set_ylim(0,1.08)
ax.legend(frameon=False,fontsize=7.5,loc="upper center",bbox_to_anchor=(0.5,1.22),ncol=2)
fig.tight_layout(); fig.savefig("figs/fig1_r2.png",dpi=300); plt.close()

df=pd.read_pickle("learner_weeks.pkl"); df=df[df.week>=1].reset_index(drop=True)
df["num_of_prev_attempts"]=df.num_of_prev_attempts.astype(float); df["studied_credits"]=df.studied_credits.astype(float)
y=df.adherence.values
tr,te=next(GroupShuffleSplit(1,test_size=.2,random_state=42).split(df,groups=df.id_student))
CONC=["planned_minutes","focus_score","consistency_score","sessions_last_7_days","help_seeking_rate","avg_quiz_score_recent"]
LAGF=["planned_minutes","avg_quiz_score_recent","week","num_of_prev_attempts","studied_credits"]+[c+s for c in ["adherence","focus_score","consistency_score","sessions_last_7_days","help_seeking_rate"] for s in ["_lag1","_lag3m"]]
P={}
for k,F in [("c",CONC),("l",LAGF)]:
    X=df[F].astype(float).fillna(-1).values
    P[k]=np.clip(HistGradientBoostingRegressor(max_iter=300,random_state=0).fit(X[tr],y[tr]).predict(X[te]),0,1)
s=np.random.default_rng(1).choice(len(te),3000,replace=False)
fig,axs=plt.subplots(1,2,figsize=(6.4,3.1),sharey=True)
for a,k,t,col in [(axs[0],"c","Same-week features",B1),(axs[1],"l","Previous-weeks features",B2)]:
    a.scatter(y[te][s],P[k][s],s=5,alpha=0.25,color=col,edgecolor="none"); a.plot([0,1],[0,1],color="#333",lw=0.8,ls="--")
    a.set_title(f"{t} (R² = {r2_score(y[te],P[k]):.2f})",fontsize=9,loc="left"); a.set_xlabel("True adherence")
axs[0].set_ylabel("Predicted adherence")
fig.tight_layout(); fig.savefig("figs/fig2_scatter.png",dpi=300); plt.close()

abl={"All same-week features":0.9833,"Without focus_score":0.8114,"focus_score + planned only":0.8983,
     "Sessions/consistency + planned only":0.7694,"Any-activity indicator only":act}
fig,ax=plt.subplots(figsize=(6.2,2.6)); names=list(abl)[::-1]; vals=[abl[n] for n in names]
bars=ax.barh(names,vals,color=[G if n.startswith("Any") else B1 for n in names],height=0.6)
for b,v in zip(bars,vals): ax.text(v+0.01,b.get_y()+b.get_height()/2,f"{v:.2f}",va="center",fontsize=8)
ax.set_xlim(0,1.08); ax.set_xlabel("Test R² (gradient boosting, grouped split)")
fig.tight_layout(); fig.savefig("figs/fig3_ablation.png",dpi=300); plt.close()

wk=[("1–4",0.333),("5–12",0.378),("13–24",0.416),("25–40",0.404)]
fig,ax=plt.subplots(figsize=(4.6,2.6)); bb=ax.bar([a for a,_ in wk],[b for _,b in wk],color=B2,width=0.6)
for b,(_,v) in zip(bb,wk): ax.text(b.get_x()+b.get_width()/2,v+0.01,f"{v:.2f}",ha="center",fontsize=8)
ax.set_ylim(0,0.6); ax.set_xlabel("Week of module presentation"); ax.set_ylabel("Test R² (forecast)")
fig.tight_layout(); fig.savefig("figs/fig4_weeks.png",dpi=300); plt.close()
print("ok")
