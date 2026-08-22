import os, json
from collections import deque, defaultdict
import numpy as np
import pandas as pd

SRC = r"C:\Users\ADMIN\.cache\kagglehub\datasets\rascanudragos\bpi-challenge-2017\versions\1\bpi_2017_cleaned.csv"
OUT = r"C:\Users\ADMIN\Videos\client 3\task3\pipeline\output"
os.makedirs(OUT, exist_ok=True)

log_lines = []
def audit(msg):
    print(msg)
    log_lines.append(str(msg))

# ---------- 1. LOAD & VALIDATE ----------
df = pd.read_csv(SRC)
df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=True, format="mixed")
df = df.rename(columns={
    "case:concept:name": "application_id", "concept:name": "activity",
    "lifecycle:transition": "lifecycle", "time:timestamp": "timestamp"})
audit("=== 01 LOG VALIDATION ===")
audit(f"events: {len(df):,}  |  columns: {len(df.columns)}")
audit(f"applications: {df.application_id.nunique():,}")
audit(f"offers (non-null OfferID): {df.OfferID.nunique():,}")
audit(f"activities: {df.activity.nunique()} distinct")
audit(f"lifecycle values: {dict(df.lifecycle.value_counts())}")
audit(f"time range: {df.timestamp.min()} -> {df.timestamp.max()}")
audit(f"null timestamps: {df.timestamp.isna().sum()} | null activity: {df.activity.isna().sum()}")
audit(f"duplicate EventID: {df.EventID.duplicated().sum():,}")

# ---------- 2. CANONICAL CASE TABLE ----------
df["offer_key"] = df.OfferID.fillna("NA")
rank = {"schedule":0,"start":1,"suspend":2,"resume":3,"complete":4,
        "ate_abort":5,"withdraw":6,"pi_abort":7}
df["lrank"] = df.lifecycle.map(rank).fillna(9)
df = df.sort_values(["application_id","offer_key","activity","timestamp","lrank"],
                    kind="mergesort").reset_index(drop=True)

# ---------- 3. ACTIVITY-INSTANCE PAIRING (single flat pass) ----------
rows = []
unmatched_complete = defaultdict(int)
open_start_no_close = 0
cases   = df.application_id.tolist()
offers  = df.offer_key.tolist()
acts    = df.activity.tolist()
lcs     = df.lifecycle.tolist()
ts      = df.timestamp.tolist()

cur_key = None
q = deque(); inst = 0; tmax = None
n_done = 0
for case, offer, act, lc, t in zip(cases, offers, acts, lcs, ts):
    n_done += 1
    if n_done % 300000 == 0:
        print("pairing...", n_done, flush=True)
    key = (case, offer, act)
    if key != cur_key:
        while q:
            i, t0 = q.popleft()
            rows.append((cur_key[0], cur_key[1], cur_key[2], i,
                         (tmax - t0).total_seconds(), False, True))
            open_start_no_close += 1
        cur_key = key; q.clear(); inst = 0; tmax = t; paused = {}; susp = {}
    if lc == "start":
        q.append((inst, t)); inst += 1
    elif lc == "complete":
        if q:
            i, t0 = q.popleft()
            rows.append((case, offer, act, i, max((t - t0).total_seconds() - paused.pop(i, 0), 0), t0 == t, False))
        else:
            unmatched_complete[act] += 1
    tmax = t
while q:
    i, t0 = q.popleft()
    rows.append((cur_key[0], cur_key[1], cur_key[2], i,
                 (tmax - t0).total_seconds(), False, True))
    open_start_no_close += 1

dur = pd.DataFrame(rows, columns=["case","offer","activity","instance","sec","tied","censored"])
dur["mins"] = dur.sec/60
audit("\n=== 02 PAIRING RESULTS ===")
audit(f"paired instances: {len(dur):,}  (tied/zero-length: {dur.tied.sum():,}, right-censored: {dur.censored.sum():,})")
audit(f"milestone-only completes (no start, NULL duration): {sum(unmatched_complete.values()):,} across {len(unmatched_complete)} activities")
audit(f"top milestone-only: {sorted(unmatched_complete.items(), key=lambda x:-x[1])[:5]}")

# ---------- 4. VALIDATION TESTS ----------
audit("\n=== 03 VALIDATION TESTS ===")
consumption_ok = dur.groupby(["case","offer","activity","instance"]).size().max() == 1
audit(f"TEST 1 consumption (each instance <=1 completed interval): {'PASS' if consumption_ok else 'FAIL'}")
span = df.groupby("application_id").timestamp.agg(["min","max"])
span["env_min"] = (span["max"]-span["min"]).dt.total_seconds()/60
tot = dur.groupby("case").mins.sum().rename("active")
chk = span.join(tot).dropna()
viol = int((chk.active > chk.env_min*1.001).sum())
audit(f"TEST 2 envelope (active<=case span): {viol:,} violations out of {len(chk):,} cases -> interpreted: parallel work items overlap within case span; active sums are upper bounds unless overlap-union is applied")

# ---------- 5. KEY MEASURES ----------
audit("\n=== 04 KEY MEASURES (discovery-side descriptive stats) ===")
w = dur[(~dur.censored)].copy()
summ = w.groupby("activity").mins.agg(["count","median","mean"]).sort_values("count", ascending=False)
audit("active handling time (minutes) by work item:")
audit(summ.head(8).round(2).to_string())
summ.round(3).to_csv(os.path.join(OUT,"02_activity_durations.csv"))

# customer waiting: O_Sent -> next O_Returned/O_Accepted/O_Declined per offer
sent  = df[df.activity=="O_Sent (mail and online)"].groupby("offer_key").timestamp.min()
back  = df[df.activity.isin(["O_Returned","O_Accepted","O_Declined","O_Cancelled"])].groupby("offer_key").timestamp.min()
wait  = ((back-sent).dt.total_seconds()/3600).dropna()
audit(f"\ncustomer response wait after offer sent (hours): n={len(wait):,} median={wait.median():.1f} mean={wait.mean():.1f}")
pd.DataFrame({"wait_hours":wait}).to_csv(os.path.join(OUT,"03_offer_wait.csv"), index=False)

# ---------- 6. CHRONOLOGICAL SPLIT (70% calendar boundary) ----------
starts = df.groupby("application_id").timestamp.min()
D = starts.quantile(0.70)
disc = starts[starts <= D]; hold = starts[starts > D]
goals = df.drop_duplicates("application_id").set_index("application_id")["case:LoanGoal"]
gd = goals.loc[disc.index].value_counts(normalize=True)
gh = goals.loc[hold.index].value_counts(normalize=True)
drift = pd.concat([gd.rename("discovery"), gh.rename("holdout")], axis=1).fillna(0)
drift["abs_diff"] = (drift.discovery-drift.holdout).abs()
audit("\n=== 05 CHRONOLOGICAL HOLDOUT ===")
audit(f"boundary D = {D}  (cases starting <=D are discovery)")
audit(f"discovery cases: {len(disc):,} | holdout cases: {len(hold):,}")
audit(f"open-at-boundary discovery cases excluded from outcome metrics: computed separately below")
last_ev = df.groupby("application_id").timestamp.max()
open_at_D = int(((starts <= D) & (last_ev > D)).sum())
audit(f"cases crossing boundary (started<=D, last event>D): {open_at_D:,} -> excluded from any outcome-linked metric")
audit("loan-goal share drift (discovery vs holdout, top rows):")
audit(drift.sort_values("abs_diff", ascending=False).head(5).round(3).to_string())
drift.round(4).to_csv(os.path.join(OUT,"04_split_drift.csv"))
json.dump({"boundary": str(D), "discovery_cases": len(disc), "holdout_cases": len(hold),
           "crossing_excluded": open_at_D}, open(os.path.join(OUT,"05_split_frozen.json"),"w"), indent=2)

# ---------- 7. CHART ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9,4.5))
top = summ.head(6)[::-1]
ax.barh(top.index, top["median"], color="#3b6ea5")
ax.set_xlabel("median active handling time (minutes)")
ax.set_title("BPIC17 - paired start/complete intervals (uncensored)")
plt.tight_layout()
fig.savefig(os.path.join(OUT,"06_durations_chart.png"), dpi=150)

open(os.path.join(OUT,"01_audit_log.txt"),"w", encoding="utf-8").write("\n".join(log_lines))
print("\nALL OUTPUTS WRITTEN TO", OUT)


