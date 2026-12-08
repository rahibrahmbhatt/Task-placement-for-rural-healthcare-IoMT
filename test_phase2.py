import copy
import csv
import hashlib
import os
import random
import statistics
from collections import Counter

import phase2_tasks as p2

BASE = os.path.dirname(os.path.abspath(__file__))
cfg = p2.load_cfg()
P = cfg["phase2"]
WL = P["workload"]
results = []


def check(ok, name, extra=""):
    results.append(ok)
    print("PASS" if ok else "FAIL", "-", name, extra)


print("NOTE:", cfg.get("speeds_status", ""))
print("(this test generates several hundred thousand tasks, so it can take a minute or two)\n")

pool, stats = p2.build_pool(cfg)
u1_counts = Counter(x["patient"] for x in pool if x["urgency"] == "U1")
split_of = p2.split_patients(cfg, list(stats.keys()), u1_counts)
groups = {s: {x for x in split_of if split_of[x] == s} for s in ("train", "val", "test")}

# 1. all recordings used
check(len(stats) == P["expected_recordings"], "all recordings used",
      f"({len(stats)} of {P['expected_recordings']})")

# 2. re-running gives identical results (pool, split and a streamed workload)
def stream_hash(split, level):
    h = hashlib.sha256()
    for t in p2.iter_workload(cfg, pool, split_of, split, level):
        h.update(repr([t[c] for c in p2.TASK_COLS]).encode())
    return h.hexdigest()

pool_b, stats_b = p2.build_pool(cfg)
split_b = p2.split_patients(cfg, list(stats_b.keys()), Counter(x["patient"] for x in pool_b if x["urgency"] == "U1"))
same = (pool == pool_b and split_of == split_b and stream_hash("train", "low") == stream_hash("train", "low"))
check(same, "re-running gives identical pool, split and workload")

# 3. all urgency classes in the pool
pool_counts = Counter(x["urgency"] for x in pool)
check(all(pool_counts[u] > 0 for u in ("U1", "U2", "U3")), "U1, U2, U3 all non-empty", dict(pool_counts))

# 4. U1 concentration in the pool (reported honestly)
total_u1 = sum(u1_counts.values())
top_p, top_n = u1_counts.most_common(1)[0]
print(("PASS" if top_n / total_u1 <= 0.5 else "WARN"), "- U1 spread across patients:",
      f"{len(u1_counts)} patients have U1 windows; top patient {top_p} holds {top_n / total_u1:.0%}")

# 5. threshold change changes counts
cfg2 = copy.deepcopy(cfg)
cfg2["phase2"]["urgency_rule"]["u1_aggregate_min"] = 3
pool2, _ = p2.build_pool(cfg2)
c2 = Counter(x["urgency"] for x in pool2)
check(c2 != pool_counts, "changing a threshold changes class counts", dict(c2))


# ---- independent re-implementation of the rule
def score(x, bands):
    for lo, hi, s in bands:
        if x >= lo and x < hi:
            return s
    return None


def expected_urgency(r):
    s = [score(float(r["spo2"]), P["bands"]["spo2"]), score(float(r["hr"]), P["bands"]["hr"]),
         score(float(r["rr"]), P["bands"]["rr"])]
    rule = P["urgency_rule"]
    if max(s) >= rule["u1_if_any_param_score"] or sum(s) >= rule["u1_aggregate_min"]:
        return "U1", sum(s)
    if sum(s) >= rule["u2_aggregate_min"]:
        return "U2", sum(s)
    return "U3", sum(s)


# ---- one pass over the train/medium workload, collecting what the checks need
rng = random.Random(0)
reservoir, seen = [], 0
sp01, last_arrival = [], 0.0
types, sizes, link = Counter(), set(), {}
priv_by_type = {}
per_work = {}
u1_p3 = agg_bad = 0
for t in p2.iter_workload(cfg, pool, split_of, "train", WL["default_level"]):
    last_arrival = t["arrival_s"]
    types[t["task_type"]] += 1
    sizes.add(t["size_kb"])
    priv_by_type.setdefault(t["task_type"], Counter())[t["privacy"]] += 1
    per_work.setdefault(t["task_type"], []).append(t["work_units"]) if len(per_work.get(t["task_type"], [])) < 5000 else None
    if t["urgency"] == "U1" and t["privacy"] == "P3":
        u1_p3 += 1
    if t["source_patient"] == "AGG":
        if t["privacy"] != "P3" or t["urgency"] != "U3":
            agg_bad += 1
        continue
    link.setdefault(t["sim_patient"], set()).add(t["source_patient"])
    if t["sim_patient"] == "SP01" and len(sp01) < 200:
        sp01.append(float(t["window_start_s"]))
    seen += 1                                   # reservoir sample of patient-linked tasks
    if len(reservoir) < 30:
        reservoir.append(t)
    else:
        k = rng.randrange(seen)
        if k < 30:
            reservoir[k] = t

# 6. rule spot check (20 patient-linked tasks)
ok = all(expected_urgency(r) == (r["urgency"], int(r["partial_news2_score"])) for r in reservoir[:20])
check(ok, "rule spot check: 20 tasks match the urgency rule")

# 7. window medians vs the RAW Numerics files (separate reading code)
files = p2.find_numerics_files(os.path.join(BASE, P["data_dir"]))
by_pid = {p2.patient_id(f): f for f in files}
V = P["validity"]
raw_ok = True
for r in reservoir[:10]:
    with open(by_pid[r["source_patient"]], newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().upper() for h in next(rd)]
        idx = {k: [i for i, h in enumerate(head) if h.startswith(k)][0] for k in ("TIME", "HR", "RESP", "SPO2")}
        data = list(rd)
    start = float(r["window_start_s"])
    win = [d for d in data if start <= float(d[idx["TIME"]]) < start + P["window_s"]]

    def med(key, lohi):
        v = []
        for d in win:
            try:
                x = float(d[idx[key]])
            except ValueError:
                continue
            if x == x and lohi[0] <= x <= lohi[1]:
                v.append(x)
        return round(statistics.median(v), 2)

    exp = (med("HR", V["hr"]), med("RESP", V["rr"]), med("SPO2", V["spo2"]))
    if abs(exp[0] - float(r["hr"])) > 0.01 or abs(exp[1] - float(r["rr"])) > 0.01 \
            or abs(exp[2] - float(r["spo2"])) > 0.01:
        raw_ok = False
check(raw_ok, "window medians match the raw Numerics files", "(10 windows)")

# 8. dropouts excluded and counted
check(not p2.valid(0, V["hr"]) and not p2.valid(None, V["spo2"]),
      "dropout values (HR=0, missing) are treated as invalid",
      f"(excluded windows: {sum(s['windows_excluded'] for s in stats.values())}, "
      f"invalid samples: {sum(s['invalid_samples'] for s in stats.values())})")

# 9. stratified held-out patients
disjoint = not (groups["train"] & groups["val"] or groups["train"] & groups["test"]
                or groups["val"] & groups["test"])
u1_pats = {s: sum(1 for x in groups[s] if u1_counts[x] > 0) for s in groups}
check(disjoint and all(v >= 2 for v in u1_pats.values()),
      "held-out patients: no overlap, and every split has at least 2 patients with U1",
      {"patients": {k: len(v) for k, v in groups.items()}, "patients_with_U1": u1_pats})
streams_ok = all(len(v) == 1 for v in link.values()) and \
    all(x in groups["train"] for v in link.values() for x in v)
check(streams_ok, "each simulated patient is linked to ONE source patient from its own split")

# 10. replay in order, looping
starts = sorted({w["window_start_s"] for w in pool if w["patient"] in link["SP01"]})
step_ok = True
for a, b in zip(sp01, sp01[1:]):
    nxt = starts[(starts.index(a) + 1) % len(starts)] if a in starts else None
    if nxt != b:
        step_ok = False
check(step_ok and len(sp01) > len(starts), "a simulated patient replays its windows in order and loops",
      f"(first stream cycled {len(sp01)} windows over {len(starts)})")

# 11. privacy follows task type
only_ok = (u1_p3 == 0 and agg_bad == 0 and
           all(k in ("P1", "P2") for ty in ("alert_check", "vitals_analysis", "trend_analysis")
               for k in priv_by_type.get(ty, {})) and
           set(priv_by_type.get("aggregate_stats", {})) <= {"P3"})
check(only_ok, "privacy follows task type (P1/P2 for patient tasks, P3 only for aggregate statistics)",
      {k: dict(v) for k, v in priv_by_type.items()})

# 12. timeline, day vs night, task variation
check((WL["hours"] - 1) * 3600 <= last_arrival <= WL["hours"] * 3600, "timeline covers the full horizon",
      f"({WL['hours']} simulated hours, last arrival {last_arrival / 3600:.1f} h)")
mean = lambda ty: statistics.mean(per_work[ty])
check(len(types) == 4 and len(sizes) > 20 and mean("trend_analysis") > mean("alert_check"),
      "tasks differ in size and compute", dict(types))

# 13. calibrated load: high level, during an outage, 80-100% on the local nodes
out = os.path.join(BASE, "data", "test_run")
r = p2.run_all(cfg, out, levels=["high"])
utils = {s["split"]: s["outage_util_day"] for s in r["summaries"]}
check(all(0.80 <= u <= 1.00 for u in utils.values()),
      "high level, during an outage: local nodes at 80-100% utilisation (daytime)", utils)
day = [s for s in r["summaries"] if s["split"] == "train"][0]
check(day["tasks_per_hour_day_8_20"] > day["tasks_per_hour_night_0_6"], "daytime load is heavier than night",
      f"(day {day['tasks_per_hour_day_8_20']}/h, night {day['tasks_per_hour_night_0_6']}/h)")

print("\nSummary:", sum(results), "of", len(results), "checks passed")
