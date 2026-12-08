import csv
import json
import os
import random
import re
import statistics
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(path=None):
    with open(path or os.path.join(BASE, "config.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------- reading data
def find_numerics_files(data_dir):
    found = []
    for root, _, files in os.walk(data_dir):
        for fn in files:
            if fn.lower().endswith("numerics.csv"):
                found.append(os.path.join(root, fn))
    return sorted(found)


def to_float(s):
    try:
        v = float(s)
        return v if v == v else None  # None for NaN
    except ValueError:
        return None


def read_numerics(path):
    """Returns list of (time_s, hr, rr, spo2); missing values are None."""
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip().upper() for h in next(rd)]

        def col(prefix):
            for i, h in enumerate(header):
                if h.startswith(prefix):
                    return i
            raise ValueError(f"No column starting with {prefix} in {path}: {header}")

        i_t, i_hr, i_rr, i_sp = col("TIME"), col("HR"), col("RESP"), col("SPO2")
        need = max(i_t, i_hr, i_rr, i_sp)
        rows = []
        for r in rd:
            if len(r) > need:
                rows.append((to_float(r[i_t]), to_float(r[i_hr]),
                             to_float(r[i_rr]), to_float(r[i_sp])))
    return rows


# ---------------------------------------------------------------- urgency rule
def valid(x, lo_hi):
    return x is not None and lo_hi[0] <= x <= lo_hi[1]


def band_score(x, bands):
    for lo, hi, s in bands:
        if lo <= x < hi:
            return s
    raise ValueError(f"value {x} is outside all bands (should have been excluded earlier)")


def classify(hr, rr, spo2, p):
    b, rule = p["bands"], p["urgency_rule"]
    scores = [band_score(spo2, b["spo2"]), band_score(hr, b["hr"]), band_score(rr, b["rr"])]
    total, worst = sum(scores), max(scores)
    if worst >= rule["u1_if_any_param_score"] or total >= rule["u1_aggregate_min"]:
        return "U1", total
    if total >= rule["u2_aggregate_min"]:
        return "U2", total
    return "U3", total


# ------------------------------------------------- pool of real BIDMC windows
def patient_id(path):
    m = re.search(r"bidmc_?(\d+)", os.path.basename(path).lower())
    return "P" + (m.group(1) if m else os.path.basename(path))


def build_pool(cfg):
    """Cut every recording into windows. Invalid windows are excluded and counted."""
    p = cfg["phase2"]
    files = find_numerics_files(os.path.join(BASE, p["data_dir"]))
    if not files:
        raise FileNotFoundError("No *Numerics.csv files found under the data folder.")
    files = files[:p["max_patients"]]
    w, V = p["window_s"], p["validity"]
    names = (("hr", 1), ("rr", 2), ("spo2", 3))
    pool, stats = [], {}
    for path in files:
        pid = patient_id(path)
        rows = [r for r in read_numerics(path) if r[0] is not None]
        st = {"windows_total": 0, "windows_used": 0, "windows_excluded": 0, "invalid_samples": 0}
        for r in rows:
            for name, k in names:
                if not valid(r[k], V[name]):
                    st["invalid_samples"] += 1
        if rows:
            t_end = max(r[0] for r in rows)
            start = 0.0
            while start + w <= t_end + 1e-9:
                st["windows_total"] += 1
                win = [r for r in rows if start <= r[0] < start + w]
                vals, ok = [], len(win) > 0
                for name, k in names:
                    v = [r[k] for r in win if valid(r[k], V[name])]
                    if not win or len(v) / len(win) < V["min_valid_fraction"]:
                        ok = False
                        break
                    vals.append(round(statistics.median(v), 2))
                if ok:
                    urg, total = classify(vals[0], vals[1], vals[2], p)
                    pool.append({"patient": pid, "window_start_s": start, "hr": vals[0],
                                 "rr": vals[1], "spo2": vals[2], "score": total, "urgency": urg})
                    st["windows_used"] += 1
                else:
                    st["windows_excluded"] += 1
                start += w
        stats[pid] = st
    return pool, stats


# ------------------------------------------------ patient split (stratified)
def split_patients(cfg, pids, u1_counts, seed=None):
    """Whole patients go to train/val/test. Patients with U1 windows are dealt out so every
    split gets some: each one goes to the split with the least U1 so far (per its share)."""
    ps = cfg["phase2"]["patient_split"]
    seed = ps["main_seed"] if seed is None else seed
    fr = {"train": ps["train"], "val": ps["val"], "test": ps["test"]}
    rng = random.Random(f"{cfg['seed']}-patient-split-{seed}")
    ids = sorted(pids)

    def quotas(m):
        qt, qv = round(m * fr["test"]), round(m * fr["val"])
        return {"test": qt, "val": qv, "train": m - qt - qv}

    u1_ids = [x for x in ids if u1_counts.get(x, 0) > 0]
    others = [x for x in ids if u1_counts.get(x, 0) == 0]
    rng.shuffle(u1_ids)                                   # random tie-break
    u1_ids.sort(key=lambda x: -u1_counts[x])              # stable sort keeps the shuffle for ties
    q = quotas(len(u1_ids))
    order = ["train", "val", "test"]
    rng.shuffle(order)
    load = {s: 0 for s in fr}
    split_of = {}
    for x in u1_ids:
        open_splits = [s for s in order if q[s] > 0]
        s = min(open_splits, key=lambda s: load[s] / fr[s])
        split_of[x] = s
        q[s] -= 1
        load[s] += u1_counts[x]
    total_q = quotas(len(ids))
    used = Counter(split_of.values())
    slots = []
    for s in ("test", "val", "train"):
        slots += [s] * max(total_q[s] - used[s], 0)
    rng.shuffle(others)
    for i, x in enumerate(others):
        split_of[x] = slots[i] if i < len(slots) else "train"
    return split_of


def split_seed_report(cfg, pool, stats):
    u1 = Counter(x["patient"] for x in pool if x["urgency"] == "U1")
    rows = []
    for seed in cfg["phase2"]["patient_split"]["report_seeds"]:
        sof = split_patients(cfg, list(stats.keys()), u1, seed)
        for s in ("train", "val", "test"):
            pats = [x for x in sof if sof[x] == s]
            u1w = sum(u1[x] for x in pats)
            top = max((u1[x] for x in pats), default=0)
            rows.append({"split_seed": seed, "split": s, "patients": len(pats),
                         "patients_with_U1": sum(1 for x in pats if u1[x] > 0),
                         "U1_windows": u1w,
                         "top_patient_share_of_split_U1": round(top / u1w, 3) if u1w else 0})
    return rows


# ------------------------------------------------------- workload generator
def local_capacity(cfg):
    sp = cfg["speed_work_units_per_s"]
    edge = cfg["edge_nodes"] * sp["edge"]
    return edge, edge + cfg["fog_nodes"] * sp["fog"]


def make_streams(cfg, pool, split_of, split):
    """Each simulated patient is linked to ONE source patient from its split and replays that
    patient's windows in order, looping when it reaches the end."""
    wl = cfg["phase2"]["workload"]
    rng = random.Random(f"{cfg['seed']}-streams-{split}")
    by_patient = {}
    for w in pool:
        if split_of[w["patient"]] == split:
            by_patient.setdefault(w["patient"], []).append(w)
    if not by_patient:
        raise ValueError(f"No windows available for split '{split}'")
    for pid in by_patient:
        by_patient[pid].sort(key=lambda w: w["window_start_s"])
    order = sorted(by_patient)
    rng.shuffle(order)
    streams = []
    for k in range(wl["n_sim_patients"]):
        pid = order[k % len(order)]
        wins = by_patient[pid]
        streams.append({"id": f"SP{k + 1:02d}", "source": pid, "wins": wins,
                        "pos": rng.randrange(len(wins))})
    return streams


def calibrated_base_rate(cfg, streams):
    """Solve the per-patient arrival rate so that at the 'high' level, during an outage (all work
    on the 6 local nodes), daytime utilisation equals target_high_day_utilisation."""
    p = cfg["phase2"]
    wl = p["workload"]
    if not wl["auto_calibrate"]:
        return wl["base_rate_per_patient_per_hour"]
    tt, u2t, a = p["task_types"], p["urgency_to_type"], wl["aggregate_share"]
    sum_e = 0.0
    for s in streams:
        wins = s["wins"]
        patient_mean = sum(tt[u2t[w["urgency"]]]["work_units"] for w in wins) / len(wins)
        sum_e += (1 - a) * patient_mean + a * tt["aggregate_stats"]["work_units"]
    _, local_cap = local_capacity(cfg)
    day_mult = statistics.mean(wl["hour_of_day_multiplier"][8:20])
    return (wl["target_high_day_utilisation"] * local_cap * 3600.0
            / (wl["levels"]["high"] * day_mult * sum_e))


def iter_workload(cfg, pool, split_of, split, level):
    """Generator: yields tasks in arrival order without storing them all in memory."""
    p = cfg["phase2"]
    wl = p["workload"]
    streams = make_streams(cfg, pool, split_of, split)
    base = calibrated_base_rate(cfg, streams)
    rng = random.Random(f"{cfg['seed']}-workload-{split}-{level}")
    mult = wl["levels"][level]
    j, a = p["size_work_jitter"], wl["aggregate_share"]
    tt, u2t, dl = p["task_types"], p["urgency_to_type"], p["deadline_s"]
    pbt = {t: (list(d.keys()), list(d.values())) for t, d in p["privacy_by_type"].items()}
    counter = 0
    for h in range(wl["hours"]):
        rate = base * mult * wl["hour_of_day_multiplier"][h % 24] / 3600.0
        hour_tasks = []
        if rate > 0:
            for s in streams:
                wins = s["wins"]
                t, end = h * 3600.0, (h + 1) * 3600.0
                while True:
                    t += rng.expovariate(rate)
                    if t >= end:
                        break
                    if rng.random() < a:
                        ttype, urg, src = "aggregate_stats", "U3", "AGG"
                        ws = hr = rr = spo2 = sc = ""
                    else:
                        w = wins[s["pos"]]
                        s["pos"] = (s["pos"] + 1) % len(wins)
                        urg, src, ws = w["urgency"], w["patient"], w["window_start_s"]
                        hr, rr, spo2, sc = w["hr"], w["rr"], w["spo2"], w["score"]
                        ttype = u2t[urg]
                    keys, wts = pbt[ttype]
                    spec = tt[ttype]
                    hour_tasks.append({
                        "sim_patient": s["id"], "source_patient": src, "window_start_s": ws,
                        "arrival_s": round(t, 3), "hr": hr, "rr": rr, "spo2": spo2,
                        "partial_news2_score": sc, "urgency": urg,
                        "privacy": rng.choices(keys, weights=wts)[0], "task_type": ttype,
                        "size_kb": round(spec["size_kb"] * rng.uniform(1 - j, 1 + j), 2),
                        "work_units": round(spec["work_units"] * rng.uniform(1 - j, 1 + j), 3),
                        "deadline_s": dl[urg]})
        hour_tasks.sort(key=lambda x: (x["arrival_s"], x["sim_patient"]))
        for tk in hour_tasks:
            counter += 1
            tk["task_id"] = f"W{counter:07d}"
            yield tk


def stream_summary(cfg, tasks, split, level, sinks=()):
    """Consumes a task generator, returns a summary dict (and feeds each task to the sinks)."""
    wl = cfg["phase2"]["workload"]
    hours = wl["hours"]
    day_h = sum(1 for h in range(hours) if 8 <= h % 24 < 20)
    night_h = sum(1 for h in range(hours) if h % 24 < 6)
    n = day = night = agg = 0
    work_all = work_day = 0.0
    urg = Counter()
    bursts = [0] * (hours * 6)                      # U1 arrivals per 10 minutes
    for t in tasks:
        n += 1
        urg[t["urgency"]] += 1
        w = t["work_units"]
        work_all += w
        hod = int(t["arrival_s"] // 3600) % 24
        if 8 <= hod < 20:
            day += 1
            work_day += w
        if hod < 6:
            night += 1
        if t["task_type"] == "aggregate_stats":
            agg += 1
        if t["urgency"] == "U1":
            bursts[min(int(t["arrival_s"] // 600), len(bursts) - 1)] += 1
        for s in sinks:
            s(t)
    edge_cap, local_cap = local_capacity(cfg)
    day_rate = work_day / (day_h * 3600.0) if day_h else 0.0
    return {
        "split": split, "level": level, "simulated_hours": hours,
        "sim_patients": wl["n_sim_patients"], "tasks": n, "aggregate_tasks": agg,
        "tasks_per_hour_avg": round(n / hours, 1),
        "tasks_per_hour_day_8_20": round(day / day_h, 1) if day_h else 0,
        "tasks_per_hour_night_0_6": round(night / night_h, 1) if night_h else 0,
        "U1": urg["U1"], "U2": urg["U2"], "U3": urg["U3"],
        "U1_share": round(urg["U1"] / n, 4) if n else 0,
        "U1_per_10min_avg": round(urg["U1"] / len(bursts), 1),
        "U1_per_10min_peak": max(bursts),
        "outage_util_day": round(day_rate / local_cap, 3),
        "outage_util_24h_avg": round(work_all / (hours * 3600.0) / local_cap, 3),
        "edge_only_util_day": round(day_rate / edge_cap, 3),
    }


# ------------------------------------------------------------------ outputs
TASK_COLS = ["task_id", "sim_patient", "source_patient", "window_start_s", "arrival_s", "hr", "rr",
             "spo2", "partial_news2_score", "urgency", "privacy", "task_type", "size_kb",
             "work_units", "deadline_s"]
POOL_COLS = ["patient", "split", "windows_total", "windows_used", "windows_excluded",
             "invalid_samples", "U1", "U2", "U3", "U1_share_of_patient", "share_of_all_U1"]
SUM_COLS = ["split", "level", "simulated_hours", "sim_patients", "tasks", "aggregate_tasks",
            "tasks_per_hour_avg", "tasks_per_hour_day_8_20", "tasks_per_hour_night_0_6",
            "U1", "U2", "U3", "U1_share", "U1_per_10min_avg", "U1_per_10min_peak",
            "outage_util_day", "outage_util_24h_avg", "edge_only_util_day"]
SEED_COLS = ["split_seed", "split", "patients", "patients_with_U1", "U1_windows",
             "top_patient_share_of_split_U1"]


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r[c] for c in cols} for r in rows])


def pool_report(pool, stats, split_of):
    c = {pid: Counter() for pid in stats}
    for x in pool:
        c[x["patient"]][x["urgency"]] += 1
    total_u1 = sum(c[pid]["U1"] for pid in c)
    rows = []
    for pid in sorted(stats):
        st, u = stats[pid], c[pid]
        used = st["windows_used"]
        rows.append({"patient": pid, "split": split_of.get(pid, ""),
                     "windows_total": st["windows_total"], "windows_used": used,
                     "windows_excluded": st["windows_excluded"],
                     "invalid_samples": st["invalid_samples"],
                     "U1": u["U1"], "U2": u["U2"], "U3": u["U3"],
                     "U1_share_of_patient": round(u["U1"] / used, 3) if used else 0,
                     "share_of_all_U1": round(u["U1"] / total_u1, 3) if total_u1 else 0})
    return rows


def run_all(cfg, out_dir, levels=None):
    """Pool -> stratified patient split -> workloads (streamed) -> reports."""
    p = cfg["phase2"]
    wl = p["workload"]
    levels = levels or list(wl["levels"].keys())
    pool, stats = build_pool(cfg)
    u1 = Counter(x["patient"] for x in pool if x["urgency"] == "U1")
    split_of = split_patients(cfg, list(stats.keys()), u1)
    prow = pool_report(pool, stats, split_of)
    write_csv(os.path.join(out_dir, "pool_per_patient.csv"), POOL_COLS, prow)
    srows = split_seed_report(cfg, pool, stats)
    write_csv(os.path.join(out_dir, "split_seed_report.csv"), SEED_COLS, srows)
    summaries = []
    for split in ("train", "val", "test"):
        for level in levels:
            sinks, fh, wr, preview = [], None, None, []
            if level == wl["default_level"]:
                sinks.append(lambda t, pv=preview: pv.append(t) if len(pv) < wl["preview_rows"] else None)
                if wl["write_full_traces"]:
                    os.makedirs(out_dir, exist_ok=True)
                    fh = open(os.path.join(out_dir, f"workload_{split}.csv"), "w", newline="")
                    wr = csv.DictWriter(fh, fieldnames=TASK_COLS)
                    wr.writeheader()
                    sinks.append(lambda t, wr=wr: wr.writerow({c: t[c] for c in TASK_COLS}))
            summaries.append(stream_summary(
                cfg, iter_workload(cfg, pool, split_of, split, level), split, level, sinks))
            if fh:
                fh.close()
            if preview:
                write_csv(os.path.join(out_dir, f"workload_{split}_preview.csv"), TASK_COLS, preview)
    write_csv(os.path.join(out_dir, "workload_summary.csv"), SUM_COLS, summaries)
    return {"pool": pool, "stats": stats, "split_of": split_of, "pool_rows": prow,
            "seed_rows": srows, "summaries": summaries}


if __name__ == "__main__":
    cfg = load_cfg()
    out = os.path.join(BASE, cfg["phase2"]["data_dir"])
    print("NOTE:", cfg.get("speeds_status", ""))
    r = run_all(cfg, out)
    print("Recordings used:", len(r["stats"]), "| windows in pool:", len(r["pool"]))
    print("Excluded windows:", sum(s["windows_excluded"] for s in r["stats"].values()),
          "| invalid samples:", sum(s["invalid_samples"] for s in r["stats"].values()))
    print("Pool urgency split:", dict(Counter(x["urgency"] for x in r["pool"])))
    print("\nPER-PATIENT SPLIT (windows)")
    print("patient split  used  U1  U2  U3  U1_share_of_all_U1")
    for x in r["pool_rows"]:
        print(f"{x['patient']:>7} {x['split']:>5} {x['windows_used']:>5} {x['U1']:>3} {x['U2']:>3} "
              f"{x['U3']:>3}  {x['share_of_all_U1']}")
    print("\nSPLIT SEEDS (stratified by U1)")
    for x in r["seed_rows"]:
        print(f"seed {x['split_seed']} {x['split']:>5}: {x['patients']} patients, "
              f"{x['patients_with_U1']} with U1, {x['U1_windows']} U1 windows, "
              f"top patient share {x['top_patient_share_of_split_U1']}")
    print("\nWORKLOAD SUMMARY (utilisation = all work on the 6 local nodes, i.e. during an outage)")
    for s in r["summaries"]:
        print(f"{s['split']:>5} {s['level']:>6}: {s['tasks']} tasks over {s['simulated_hours']} h "
              f"({s['tasks_per_hour_avg']}/h; day {s['tasks_per_hour_day_8_20']}, night "
              f"{s['tasks_per_hour_night_0_6']}) | outage util day {s['outage_util_day']}, "
              f"24h avg {s['outage_util_24h_avg']} | U1 share {s['U1_share']}, U1 per 10 min "
              f"avg {s['U1_per_10min_avg']} peak {s['U1_per_10min_peak']}")
    print("\nFiles written to:", out)
