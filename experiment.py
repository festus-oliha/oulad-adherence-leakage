import numpy as np, pandas as pd, time, json
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
t0 = time.time()
df = pd.read_pickle("/home/claude/oulad/learner_weeks.pkl")
df = df[df.week >= 1].reset_index(drop=True)          # lagged features need a previous week
y = df.adherence.values

CONC = ["planned_minutes", "focus_score", "consistency_score", "sessions_last_7_days", "help_seeking_rate", "avg_quiz_score_recent"]
LAGF = ["planned_minutes", "avg_quiz_score_recent", "week", "num_of_prev_attempts", "studied_credits"] + \
       [c + s for c in ["adherence", "focus_score", "consistency_score", "sessions_last_7_days", "help_seeking_rate"] for s in ["_lag1", "_lag3m"]]
df["num_of_prev_attempts"] = df.num_of_prev_attempts.astype(float); df["studied_credits"] = df.studied_credits.astype(float)
REG = {"concurrent": CONC, "lagged": LAGF}

rng = np.random.default_rng(42)
n = len(df); idx = rng.permutation(n)
splits = {
    "random rows (70/10/20)": (idx[: int(.8 * n)], idx[int(.8 * n):]),   # train+val refit, as in thesis
}
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(gss.split(df, groups=df.id_student)); splits["grouped by student (80/20)"] = (tr, te)
splits["temporal (2013 -> 2014)"] = (np.where(df.year == 2013)[0], np.where(df.year == 2014)[0])

def metrics(yt, yp): return dict(MAE=mean_absolute_error(yt, yp), RMSE=mean_squared_error(yt, yp) ** .5, R2=r2_score(yt, yp))
SUB = 200_000
res = []
for sname, (tr, te) in splits.items():
    trs = tr if len(tr) <= SUB else np.random.default_rng(0).choice(tr, SUB, replace=False)
    yt = y[te]
    res.append(dict(split=sname, regime="-", model="Mean baseline", **metrics(yt, np.full(len(te), y[tr].mean()))))
    # zero-activity indicator: does the student have any clicks this week? (concurrent information only)
    z = (df.active_days.values > 0)
    m1 = y[tr][z[tr]].mean(); m0 = y[tr][~z[tr]].mean()
    res.append(dict(split=sname, regime="concurrent", model="Any-activity indicator only", **metrics(yt, np.where(z[te], m1, m0))))
    res.append(dict(split=sname, regime="lagged", model="Persistence (last week)", **metrics(yt, np.nan_to_num(df.adherence_lag1.values[te], nan=y[tr].mean()))))
    for rname, F in REG.items():
        X = df[F].astype(float).fillna(-1).values
        for mname, mdl in [("Ridge regression", Ridge(alpha=1.0)),
                           ("Gradient boosting", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=0)),
                           ("Random forest", RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=2, random_state=0))]:
            mdl.fit(X[trs], y[trs]); p = np.clip(mdl.predict(X[te]), 0, 1)
            r = dict(split=sname, regime=rname, model=mname, **metrics(yt, p))
            if mname == "Random forest":
                r["importance"] = dict(zip(F, np.round(mdl.feature_importances_, 3).tolist()))
            res.append(r); print(sname, rname, mname, {k: round(v, 4) for k, v in r.items() if k in ("MAE", "RMSE", "R2")}, round(time.time() - t0), "s", flush=True)
R = pd.DataFrame(res); R.to_pickle("/home/claude/oulad/results.pkl")
pd.set_option("display.width", 200)
print(R.drop(columns=["importance"]).round(4).to_string())
for r in res:
    if "importance" in r and isinstance(r["importance"], dict) and r["split"].startswith("random"):
        print(r["regime"], sorted(r["importance"].items(), key=lambda kv: -kv[1])[:6])
