"""Build a learner-week dataset from OULAD mirroring the feature names of the
StudyPilot AI adherence model, in two timing regimes:
  * concurrent: features computed from the same week as the target week
  * lagged:     features computed only from weeks before the target week
Target: adherence_w = min(1, clicks_w / planned_clicks_w), where planned_clicks_w is
the mean weekly clicks of the module-presentation cohort that week (a workload proxy).
"""
import numpy as np, pandas as pd, time
t0 = time.time()
D = "/home/claude/oulad/data/"
sv = pd.read_pickle(D + "student_vle.pkl")
vle = pd.read_pickle(D + "vle.pkl")[["id_site", "activity_type"]]
st = pd.read_pickle(D + "student.pkl")
reg = pd.read_pickle(D + "student_registration.pkl")
asm = pd.read_pickle(D + "assessment.pkl")
sa = pd.read_pickle(D + "student_assessment.pkl")
K = ["code_module", "code_presentation", "id_student"]

for c in ["date", "sum_click", "id_student", "id_site"]:
    sv[c] = sv[c].astype("int64")
sv = sv[sv.date >= 0]
sv["week"] = sv.date // 7
sv = sv.merge(vle, on="id_site", how="left")
sv["forum"] = np.where(sv.activity_type.isin(["forumng", "ouwiki", "oucollaborate"]), sv.sum_click, 0)

g = sv.groupby(K + ["week"])
wk = g.agg(clicks=("sum_click", "sum"), forum=("forum", "sum"),
           active_days=("date", "nunique"), n_sites=("id_site", "nunique")).reset_index()
print("weekly rows with activity", len(wk), round(time.time() - t0), "s")

# full grid: every enrolled student x every week of the presentation while registered
reg = reg.copy(); reg["id_student"] = reg.id_student.astype("int64")
st["id_student"] = st.id_student.astype("int64")
last_week = sv.groupby(["code_module", "code_presentation"]).week.max().rename("last_week").reset_index()
reg = reg.merge(last_week, on=["code_module", "code_presentation"])
reg["unreg_week"] = np.where(reg.date_unregistration.notna(), np.floor(reg.date_unregistration.fillna(0) / 7), np.inf)
rows = []
for r in reg.itertuples(index=False):
    end = int(min(r.last_week, r.unreg_week - 1)) if np.isfinite(r.unreg_week) else int(r.last_week)
    if end < 0: continue
    rows.append(pd.DataFrame({"code_module": r.code_module, "code_presentation": r.code_presentation,
                              "id_student": r.id_student, "week": np.arange(0, end + 1)}))
grid = pd.concat(rows, ignore_index=True)
df = grid.merge(wk, on=K + ["week"], how="left").fillna({"clicks": 0, "forum": 0, "active_days": 0, "n_sites": 0})
print("learner-weeks", len(df), round(time.time() - t0), "s")

# cohort workload proxy ("planned"): mean weekly clicks of enrolled cohort that week
coh = df.groupby(["code_module", "code_presentation", "week"]).agg(coh_clicks=("clicks", "mean"),
                  coh_cpd=("clicks", lambda x: np.nan)).reset_index()
act = df[df.active_days > 0]
cpd = (act.clicks / act.active_days).groupby([act.code_module, act.code_presentation, act.week]).mean().rename("coh_cpd").reset_index()
coh = coh.drop(columns="coh_cpd").merge(cpd, on=["code_module", "code_presentation", "week"], how="left")
df = df.merge(coh, on=["code_module", "code_presentation", "week"])
df["planned_clicks"] = df.coh_clicks.clip(lower=1.0)
MIN_PER_CLICK = 2.0  # arbitrary scale; tree models are invariant to it
df["planned_minutes"] = df.planned_clicks * MIN_PER_CLICK
df["adherence"] = (df.clicks / df.planned_clicks).clip(upper=1.0)

# concurrent (same-week) features, named as in the thesis
df["sessions_last_7_days"] = df.active_days
df["consistency_score"] = df.active_days / 7.0
cpd_s = np.where(df.active_days > 0, df.clicks / df.active_days.replace(0, 1), 0.0)
df["focus_score"] = np.clip(cpd_s / df.coh_cpd.fillna(1).clip(lower=1e-6), 0, 1)
df["help_seeking_rate"] = np.where(df.clicks > 0, df.forum / df.clicks.replace(0, 1), 0.0)

# recent quiz score: mean score of assessments submitted before the end of the week (known in both regimes)
sa = sa.merge(asm[["id_assessment", "code_module", "code_presentation"]], on="id_assessment")
sa["id_student"] = sa.id_student.astype("int64")
sa = sa[sa.score.notna()]
sa["sub_week"] = (sa.date_submitted // 7).astype(int)
sa = sa.sort_values("sub_week")
qs = sa.groupby(K + ["sub_week"]).score.mean().rename("q").reset_index().rename(columns={"sub_week": "week"})
df = df.sort_values(K + ["week"]).merge(qs, on=K + ["week"], how="left")
df["avg_quiz_score_recent"] = df.groupby(K).q.transform(lambda s: s.shift(1).ffill()).fillna(-1) / 100.0
df.drop(columns="q", inplace=True)

# lagged features: values from previous week (and mean of previous 3 weeks)
grp = df.groupby(K, sort=False)
for c in ["adherence", "focus_score", "consistency_score", "sessions_last_7_days", "help_seeking_rate"]:
    df[c + "_lag1"] = grp[c].shift(1)
    df[c + "_lag3m"] = grp[c].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
df = df.merge(st[K + ["gender", "age_band", "highest_education", "imd_band", "disability", "num_of_prev_attempts", "studied_credits"]], on=K, how="left")
df["year"] = df.code_presentation.str[:4].astype(int)
df["pres_id"] = df.code_module + "_" + df.code_presentation
df.to_pickle("/home/claude/oulad/learner_weeks.pkl")
print(df.shape, round(time.time() - t0), "s")
print(df[["adherence", "focus_score", "consistency_score", "planned_minutes"]].describe().round(3))
print("share adherence==0:", round((df.adherence == 0).mean(), 3), " ==1:", round((df.adherence == 1).mean(), 3))
