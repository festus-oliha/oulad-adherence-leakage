import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import r2_score, roc_auc_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
df = pd.read_pickle("learner_weeks.pkl"); df = df[df.week >= 1].reset_index(drop=True)
df["num_of_prev_attempts"]=df.num_of_prev_attempts.astype(float); df["studied_credits"]=df.studied_credits.astype(float)
y = df.adherence.values
tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=42).split(df, groups=df.id_student))
def fit(F, yy=y, clf=False):
    X = df[F].astype(float).fillna(-1).values
    m = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(max_iter=300, random_state=0).fit(X[tr], yy[tr])
    return m, X
out = {}
CONC = ["planned_minutes","focus_score","consistency_score","sessions_last_7_days","help_seeking_rate","avg_quiz_score_recent"]
for name, F in [("all concurrent", CONC), ("concurrent without focus_score", [f for f in CONC if f!="focus_score"]),
                ("sessions/consistency + planned only", ["planned_minutes","consistency_score","sessions_last_7_days"]),
                ("focus_score + planned only", ["planned_minutes","focus_score"])]:
    m, X = fit(F); out[name] = round(r2_score(y[te], np.clip(m.predict(X[te]),0,1)), 4)
print("CONCURRENT ABLATIONS (grouped split, R2):", out)
LAGF = ["planned_minutes","avg_quiz_score_recent","week","num_of_prev_attempts","studied_credits"] + [c+s for c in ["adherence","focus_score","consistency_score","sessions_last_7_days","help_seeking_rate"] for s in ["_lag1","_lag3m"]]
m, X = fit(LAGF); p = np.clip(m.predict(X[te]),0,1)
wk = df.week.values[te]
print("LAGGED R2 by week of course:")
for a,b in [(1,4),(5,12),(13,24),(25,40)]:
    s=(wk>=a)&(wk<=b); print(f"  weeks {a}-{b}: n={s.sum()}, R2={r2_score(y[te][s],p[s]):.3f}, MAE={mean_absolute_error(y[te][s],p[s]):.3f}")
act = (df.active_days.values>0).astype(int)
mc, Xc = fit(LAGF, act, clf=True); pa = mc.predict_proba(Xc[te])[:,1]
print("Any activity this week from lagged features: AUC=%.3f, base rate=%.3f" % (roc_auc_score(act[te], pa), act[te].mean()))
# bootstrap by student for lagged R2
rng=np.random.default_rng(0); ids=df.id_student.values[te]; u=np.unique(ids); pos={k:np.where(ids==k)[0] for k in u}
bs=[]
for _ in range(200):
    sel=np.concatenate([pos[k] for k in rng.choice(u,len(u))]); bs.append(r2_score(y[te][sel],p[sel]))
print("Lagged GB R2 student-bootstrap 95%% CI: %.3f-%.3f" % tuple(np.percentile(bs,[2.5,97.5])))
print("rows", len(df), "students", df.id_student.nunique(), "enrolments", df.groupby(["code_module","code_presentation","id_student"]).ngroups)
