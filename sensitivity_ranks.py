import sys
from collections import deque
import pandas as pd

SRC = r"C:\Users\ADMIN\.cache\kagglehub\datasets\rascanudragos\bpi-challenge-2017\versions\1\bpi_2017_cleaned.csv"

VARIANTS = {
    "A_base":  {"schedule":0,"start":1,"suspend":2,"resume":3,"complete":4,"ate_abort":5,"withdraw":6,"pi_abort":7},
    "B_swap":  {"schedule":0,"resume":1,"suspend":2,"start":3,"complete":4,"ate_abort":5,"withdraw":6,"pi_abort":7},
    "C_demote":{"schedule":0,"start":1,"suspend":2,"resume":3,"ate_abort":4,"withdraw":5,"complete":6,"pi_abort":7},
}

def run(rank):
    df = pd.read_csv(SRC)
    df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=True, format="mixed")
    df = df.rename(columns={"case:concept:name":"application_id","concept:name":"activity",
                            "lifecycle:transition":"lifecycle","time:timestamp":"timestamp"})
    df["offer_key"] = df.OfferID.fillna("NA")
    df["lrank"] = df.lifecycle.map(rank).fillna(9)
    df = df.sort_values(["application_id","offer_key","activity","timestamp","lrank"], kind="mergesort")
    rows = []
    cases = df.application_id.tolist(); offers = df.offer_key.tolist()
    acts = df.activity.tolist(); lcs = df.lifecycle.tolist(); ts = df.timestamp.tolist()
    cur=None; q=deque(); inst=0; tmax=None
    for case,offer,act,lc,t in zip(cases,offers,acts,lcs,ts):
        key=(case,offer,act)
        if key!=cur:
            while q:
                i,t0=q.popleft(); rows.append((cur[2],(tmax-t0).total_seconds()/60,True))
            cur=key; q.clear(); inst=0; tmax=t
        if lc=="start":
            q.append((inst,t)); inst+=1
        elif lc=="complete" and q:
            i,t0=q.popleft(); rows.append((act,(t-t0).total_seconds()/60,False))
        tmax=t
    d = pd.DataFrame(rows, columns=["activity","mins","censored"])
    u = d[~d.censored]
    return u.groupby("activity").mins.median()

base = run(VARIANTS["A_base"]).rename("A_base")
print("median active minutes by activity (uncensored)")
print(f"{'activity':28s} " + "".join(f"{k:>12s}" for k in VARIANTS))
b = base.copy()
for name in ["B_swap","C_demote"]:
    alt = run(VARIANTS[name])
    alt = alt.rename(name); b = pd.concat([b, alt], axis=1)
for act,row in b.sort_values("A_base",ascending=False).head(6).iterrows():
    vals = " ".join(f"{row[v]:>11.1f}m" for v in VARIANTS)
    print(f"{act:28s} {vals}")





