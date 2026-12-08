"""Builds the tables for the post-pilot checks from data/phase5/runs.jsonl (written by run_checks.py).

   python analyse_checks.py

Writes to data/phase5/:  runs.csv, summary_mean_ci.csv, paired_differences.csv, check_a_rod_disagreement.csv,
check_b_u1_privacy.csv, u1_queue_wait.csv, migration_per_seed.csv, speed_sweep.csv and results.md (all tables).
Paired differences: the same seed gives the same patients, arrivals and link for every method and queue, so
each comparison is made seed by seed (method A minus method B on the same seed) and then averaged.
"""
import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "phase5")

# two-sided 95% critical values of Student's t, by degrees of freedom
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
        29: 2.045, 30: 2.042}


def t_crit(df):
    return T975.get(df, 2.0 if df < 60 else 1.96)


def _betacf(a, b, x):
    """Continued fraction for the regularised incomplete beta function (Numerical Recipes, 6.4)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def t_pvalue(t, df):
    """Two-sided p-value of Student's t with df degrees of freedom."""
    if not math.isfinite(t):
        return 0.0
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x)) if 0 < x < 1 else 0.0
    if x <= 0:
        return 0.0
    ibeta = front * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1.0 - front * _betacf(b, a, 1 - x) / b
    return min(1.0, max(0.0, ibeta))


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean_ci(v):
    v = [float(x) for x in v if x not in ("", None)]
    if not v:
        return None
    m = statistics.mean(v)
    if len(v) < 2:
        return {"n": len(v), "mean": m, "se": "", "lo": "", "hi": ""}
    se = statistics.stdev(v) / math.sqrt(len(v))
    h = t_crit(len(v) - 1) * se
    return {"n": len(v), "mean": m, "se": se, "lo": m - h, "hi": m + h}


def paired(a_runs, b_runs, metric):
    """A minus B, seed by seed."""
    A = {r["seed"]: r[metric] for r in a_runs if r.get(metric) not in ("", None)}
    B = {r["seed"]: r[metric] for r in b_runs if r.get(metric) not in ("", None)}
    seeds = sorted(set(A) & set(B))
    if not seeds:
        return None
    d = [float(A[s]) - float(B[s]) for s in seeds]
    m = statistics.mean(d)
    out = {"n": len(d), "mean_a": statistics.mean(float(A[s]) for s in seeds),
           "mean_b": statistics.mean(float(B[s]) for s in seeds), "diff": m,
           "wins_a_lower": sum(1 for x in d if x < 0), "losses_a_higher": sum(1 for x in d if x > 0),
           "ties": sum(1 for x in d if x == 0)}
    if len(d) > 1:
        sd = statistics.stdev(d)
        se = sd / math.sqrt(len(d))
        out.update(se=se, lo=m - t_crit(len(d) - 1) * se, hi=m + t_crit(len(d) - 1) * se,
                   p_t=(t_pvalue(m / se, len(d) - 1) if se > 0 else (1.0 if m == 0 else 0.0)))
    else:
        out.update(se="", lo="", hi="", p_t="")
    out["p_sign"] = sign_test(out["wins_a_lower"], out["losses_a_higher"])
    return out


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name, rows):
    if not rows:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ formatting
def pc(x, d=2):
    return "" if x in ("", None) else f"{100 * x:.{d}f}%"


def pp(x, d=2):
    """Percentage points, with sign."""
    return "" if x in ("", None) else f"{100 * x:+.{d}f} pp"


def num(x, d=1):
    return "" if x in ("", None) else f"{x:.{d}f}"


def pval(p):
    if p in ("", None):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


CELL_ORDER = [("medium", 0.95), ("medium", 0.8), ("medium", 0.6), ("high", 0.6), ("stress", 0.6)]
NAMES = {"proposed": "Proposed", "abl_det_rod": "Ablation: deterministic RoD", "abl_no_link": "Ablation: no link term",
         "abl_no_battery": "Ablation: no battery term", "abl_no_migration": "Ablation: no migration",
         "latency_greedy": "Latency-greedy", "v1_design": "v1.0 trust-aware (det. RoD)", "round_robin": "Round-robin"}


def cell_name(level, up):
    return f"{level} load, {int(round(up * 100))}% uptime"


def main():
    path = os.path.join(OUT, sys.argv[1] if len(sys.argv) > 1 else "runs.jsonl")
    runs = load(path)
    for r in runs:
        r["target_uptime"] = float(r["target_uptime"])
    write_csv("runs.csv", runs)
    G = defaultdict(list)
    for r in runs:
        G[(r["exp"], r["variant"], r["level"], r["target_uptime"], r["queue"], r["policy"])].append(r)

    def get(exp, var, lv, up, q, pol):
        return G.get((exp, var, lv, up, q, pol), [])

    md = ["# Post-pilot checks: results", "",
          f"Source: `{os.path.basename(path)}`, {len(runs)} runs. Seeds {min(r['seed'] for r in runs)}-{max(r['seed'] for r in runs)} "
          f"(paired: every method and queue sees the same patients, arrivals and link on a seed). "
          f"Speeds: {runs[0]['speeds_status']}.", "",
          "Intervals are 95% confidence intervals (Student's t over seeds). 'Paired diff.' is method A minus method B on "
          "the same seed, averaged over seeds; p (t) is the paired t-test, p (sign) the exact sign test; W/L = seeds where "
          "A was lower / higher than B. A negative difference in a miss rate favours A.", ""]

    # ---------------- summary means
    summ = []
    for (exp, var, lv, up, q, pol), rs in sorted(G.items()):
        row = {"exp": exp, "variant": var, "level": lv, "uptime": up, "queue": q, "policy": pol, "seeds": len(rs),
               "speeds": rs[0]["speeds"], "days": rs[0]["days"]}
        for m in ("realised_uptime", "U1_miss_rate", "U2_miss_rate", "U3_miss_rate", "late", "lost_power", "unplaced",
                  "power_failures", "migrations_per_task", "util_edge", "util_fog", "util_cloud", "util_fog_outage",
                  "U1_resp_mean", "U1_P1_share", "on_cloud", "U1_on_cloud"):
            c = mean_ci([r.get(m, "") for r in rs])
            if c:
                row[m + "_mean"], row[m + "_lo"], row[m + "_hi"] = c["mean"], c["lo"], c["hi"]
        summ.append(row)
    write_csv("summary_mean_ci.csv", summ)

    # ---------------- 6. headline table: all methods, both queues (main)
    md += ["## 1. All methods, FCFS and priority queues side by side (main experiment)", ""]
    pols = ["proposed", "abl_det_rod", "abl_no_link", "abl_no_battery", "abl_no_migration", "latency_greedy",
            "v1_design", "round_robin"]
    for lv, up in CELL_ORDER:
        if not get("main", "base", lv, up, "fcfs", "proposed"):
            continue
        rs0 = get("main", "base", lv, up, "fcfs", "proposed")
        ru = mean_ci([r["realised_uptime"] for r in rs0])
        md += [f"### {cell_name(lv, up)} (realised uptime {pc(ru['mean'], 1)}, {len(rs0)} seeds, {rs0[0]['days']} measured day each, after a 12-hour warm-up)", ""]
        rows = []
        for pol in pols:
            line = [NAMES[pol]]
            for q in ("fcfs", "priority"):
                rs = get("main", "base", lv, up, q, pol)
                c = mean_ci([r["U1_miss_rate"] for r in rs])
                c2 = mean_ci([r["U2_miss_rate"] for r in rs])
                lp = mean_ci([r["lost_power"] for r in rs])
                line += [f"{pc(c['mean'])} [{pc(c['lo'])}, {pc(c['hi'])}]" if c else "-",
                         pc(c2["mean"]) if c2 else "-", num(lp["mean"], 0) if lp else "-"]
            rows.append(line)
        md += [table(["Method", "U1 miss, FCFS [95% CI]", "U2 miss, FCFS", "Lost to power, FCFS",
                      "U1 miss, priority [95% CI]", "U2 miss, priority", "Lost to power, priority"], rows), ""]
        util = []
        for q in ("fcfs", "priority"):
            rs = get("main", "base", lv, up, q, "proposed")
            util.append(f"{q}: Edge {statistics.mean(r['util_edge'] for r in rs):.3f} / Fog {statistics.mean(r['util_fog'] for r in rs):.3f}"
                        f" / Cloud {statistics.mean(r['util_cloud'] for r in rs):.3f}")
        md += ["Utilisation of the proposed method: " + "; ".join(util) + ".", ""]

    # ---------------- paired differences
    pdiff = []
    comps = [("proposed", "abl_det_rod"), ("proposed", "abl_no_link"), ("proposed", "latency_greedy"),
             ("proposed", "v1_design"), ("proposed", "round_robin"), ("proposed", "abl_no_battery"),
             ("proposed", "abl_no_migration")]
    metrics = ["U1_miss_rate", "U2_miss_rate", "U3_miss_rate", "late", "lost_power", "power_failures"]
    keys = sorted({(r["exp"], r["variant"], r["level"], r["target_uptime"], r["queue"]) for r in runs})
    for exp, var, lv, up, q in keys:
        for a, b in comps:
            for m in metrics:
                res = paired(get(exp, var, lv, up, q, a), get(exp, var, lv, up, q, b), m)
                if res:
                    pdiff.append(dict(exp=exp, variant=var, level=lv, uptime=up, queue=q, A=a, B=b, metric=m, **res))
    for exp, var, lv, up, _ in {k[:4] + ("",) for k in keys}:
        for pol in pols:
            for m in metrics:
                res = paired(get(exp, var, lv, up, "priority", pol), get(exp, var, lv, up, "fcfs", pol), m)
                if res:
                    pdiff.append(dict(exp=exp, variant=var, level=lv, uptime=up, queue="priority-fcfs", A=pol + " (priority)",
                                      B=pol + " (fcfs)", metric=m, **res))
    write_csv("paired_differences.csv", pdiff)

    def pd_rows(exp, var, A, B, q, metric="U1_miss_rate", cells=CELL_ORDER):
        rows = []
        for lv, up in cells:
            x = [d for d in pdiff if (d["exp"], d["variant"], d["level"], d["uptime"], d["queue"], d["A"], d["B"], d["metric"])
                 == (exp, var, lv, up, q, A, B, metric)]
            if not x:
                continue
            d = x[0]
            f = pp if metric.endswith("rate") else (lambda v: num(v, 1))
            rows.append([cell_name(lv, up), q, d["n"], pc(d["mean_a"]) if metric.endswith("rate") else num(d["mean_a"]),
                         pc(d["mean_b"]) if metric.endswith("rate") else num(d["mean_b"]), f(d["diff"]),
                         f"[{f(d['lo'])}, {f(d['hi'])}]", f"{d['wins_a_lower']}/{d['losses_a_higher']}", pval(d["p_t"]),
                         pval(d["p_sign"])])
        return rows

    HEAD = ["Cell", "Queue", "Seeds", "A", "B", "Paired diff. A-B", "95% CI", "W/L", "p (t)", "p (sign)"]
    md += ["## 2. Paired differences on U1 misses (main experiment)", ""]
    for a, b in comps:
        md += [f"### {NAMES[a]} (A) vs {NAMES[b]} (B)", ""]
        rows = []
        for q in ("fcfs", "priority"):
            rows += pd_rows("main", "base", a, b, q)
        md += [table(HEAD, rows), ""]
    md += ["### Priority (A) vs FCFS (B), same method, same seed: U1 misses", ""]
    rows = []
    for pol in pols:
        for lv, up in CELL_ORDER:
            x = [d for d in pdiff if (d["exp"], d["level"], d["uptime"], d["queue"], d["A"], d["metric"])
                 == ("main", lv, up, "priority-fcfs", pol + " (priority)", "U1_miss_rate")]
            if x:
                d = x[0]
                rows.append([NAMES[pol], cell_name(lv, up), d["n"], pc(d["mean_a"]), pc(d["mean_b"]), pp(d["diff"]),
                             f"[{pp(d['lo'])}, {pp(d['hi'])}]", f"{d['wins_a_lower']}/{d['losses_a_higher']}", pval(d["p_t"])])
    md += [table(["Method", "Cell", "Seeds", "Priority", "FCFS", "Diff.", "95% CI", "W/L", "p (t)"], rows), ""]
    md += ["### Battery term: tasks lost to power failure, proposed (A) vs no battery term (B)", ""]
    rows = []
    for q in ("fcfs", "priority"):
        rows += pd_rows("main", "base", "proposed", "abl_no_battery", q, "lost_power")
    md += [table(HEAD, rows), ""]

    # ---------------- check (a)
    ca = []
    for exp, var, lv, up, q in keys:
        for r in get(exp, var, lv, up, q, "proposed"):
            if r.get("rod_decisions"):
                ca.append(r)
    rows_a, out_a = [], []
    for exp, var, lv, up, q in keys:
        rs = [r for r in get(exp, var, lv, up, q, "proposed") if r.get("rod_decisions")]
        if not rs:
            continue
        dec, dif, grey = (sum(r[k] for r in rs) for k in ("rod_decisions", "rod_differ", "rod_grey"))
        d1, f1 = sum(r["rod_decisions_U1"] for r in rs), sum(r["rod_differ_U1"] for r in rs)
        per_seed = [r["rod_differ"] / r["rod_decisions"] for r in rs]
        rec = {"exp": exp, "variant": var, "level": lv, "uptime": up, "queue": q, "seeds": len(rs), "decisions": dec,
               "differ": dif, "differ_share": dif / dec, "max_seed_share": max(per_seed), "grey": grey,
               "grey_share": grey / dec, "U1_decisions": d1, "U1_differ": f1, "U1_differ_share": f1 / d1 if d1 else ""}
        for u in ("U2", "U3"):
            du, fu = sum(r[f"rod_decisions_{u}"] for r in rs), sum(r[f"rod_differ_{u}"] for r in rs)
            rec[f"{u}_differ_share"] = fu / du if du else ""
        out_a.append(rec)
        if exp == "main":
            rows_a.append([cell_name(lv, up), q, f"{dec:,}", f"{dif:,}", pc(dif / dec, 3), pc(rec["max_seed_share"], 3),
                           f"{f1:,} of {d1:,}", pc(rec["U1_differ_share"], 3) if d1 else "", pc(grey / dec, 2)])
    write_csv("check_a_rod_disagreement.csv", out_a)
    md += ["## 3. Check (a): how often do probabilistic and deterministic RoD choose different nodes?", "",
           "In every run of the proposed method, each placement decision was also evaluated with the deterministic RoD "
           "(same node states, same moment, nothing acted on). A decision counts as different if the node chosen is not "
           "among the nodes the deterministic version would rank first (random tie-breaks are not counted as differences). "
           "'Grey zone' = decisions where at least one allowed node had a probabilistic RoD strictly between 0.001 and 0.999, "
           "i.e. where the two forms could disagree at all.", "",
           table(["Cell", "Queue", "Decisions", "Different", "Share", "Worst seed", "U1 different", "U1 share", "Grey-zone share"], rows_a), ""]

    # ---------------- check (b)
    rows_b, out_b = [], []
    for exp, var, lv, up, q in keys:
        rs = get(exp, var, lv, up, q, "proposed")
        if not rs or rs[0].get("U1_P1_share") in ("", None):
            continue
        rec = {"exp": exp, "variant": var, "level": lv, "uptime": up, "queue": q,
               "U1_P1_share": statistics.mean(r["U1_P1_share"] for r in rs),
               "U1_P1_miss": statistics.mean(r["U1_P1_miss_rate"] for r in rs if r["U1_P1_miss_rate"] != "") if any(r["U1_P1_miss_rate"] != "" for r in rs) else "",
               "U1_P2_miss": statistics.mean(r["U1_P2_miss_rate"] for r in rs if r["U1_P2_miss_rate"] != "") if any(r["U1_P2_miss_rate"] != "" for r in rs) else "",
               "U1_on_cloud_share": statistics.mean(r["U1_on_cloud"] / max(1, r["U1_tasks"]) for r in rs)}
        out_b.append(rec)
        if exp in ("main", "u1_link"):
            rows_b.append([var, cell_name(lv, up), q, pc(rec["U1_P1_share"], 1), pc(rec["U1_P1_miss"]) if rec["U1_P1_miss"] != "" else "-",
                           pc(rec["U1_P2_miss"]) if rec["U1_P2_miss"] != "" else "-", pc(rec["U1_on_cloud_share"], 2)])
    write_csv("check_b_u1_privacy.csv", out_b)
    md += ["## 4. Check (b): what share of U1 tasks are P1? (proposed method)", "",
           table(["Scenario", "Cell", "Queue", "U1 that are P1", "U1 miss (P1)", "U1 miss (P2)", "U1 placed on the Cloud"], rows_b), ""]
    if any(k[0] == "u1_link" for k in keys):
        md += ["### Scenario where the link term can act: every U1 task is P2 (Cloud allowed)", ""]
        rows = []
        for var in ("u1_all_P2", "u1_all_P2_short_outages"):
            for q in ("fcfs", "priority"):
                for b in ("abl_no_link", "abl_det_rod", "v1_design"):
                    rows += [[var, NAMES[b]] + r for r in pd_rows("u1_link", var, "proposed", b, q, cells=[("high", 0.6)])]
        md += [table(["Scenario", "B"] + HEAD, rows), ""]

    # ---------------- queue wait of U1, met vs missed
    rows_w, out_w = [], []
    for lv, up in CELL_ORDER:
        for q in ("fcfs", "priority"):
            for pol in ("proposed", "latency_greedy", "v1_design"):
                rs = get("main", "base", lv, up, q, pol)
                if not rs:
                    continue
                f = lambda k: [r[k] for r in rs if r.get(k) not in ("", None)]
                late_n = sum(r["U1_late_n"] for r in rs)
                causes = {k: sum(r[f"U1_cause_{k}"] for r in rs) for k in ("queue_wait", "service", "placement_delay",
                                                                           "transfer", "stranded", "unplaced", "lost_power", "other")}
                tot = sum(causes.values())
                rec = {"level": lv, "uptime": up, "queue": q, "policy": pol, "U1_missed_total": tot,
                       "wait_met_mean": statistics.mean(f("U1_wait_met_mean")) if f("U1_wait_met_mean") else "",
                       "wait_missed_mean": (sum(r["U1_wait_missed_mean"] * r["U1_late_n"] for r in rs if r["U1_late_n"]) / late_n) if late_n else "",
                       "late_behind_U3": (sum(r["U1_late_behind_U3_share"] * r["U1_late_n"] for r in rs if r["U1_late_n"]) / late_n) if late_n else "",
                       "met_behind_U3": statistics.mean(f("U1_met_behind_U3_share")) if f("U1_met_behind_U3_share") else "",
                       "pred_wait_mean": statistics.mean(f("U1_wait_pred_mean")) if f("U1_wait_pred_mean") else "",
                       "actual_wait_mean": statistics.mean(f("U1_wait_actual_mean")) if f("U1_wait_actual_mean") else "",
                       **{f"cause_{k}": v for k, v in causes.items()},
                       **{f"missed_on_{k}": sum(r[f"U1_missed_on_{k}"] for r in rs) for k in ("edge", "fog", "cloud", "none")}}
                out_w.append(rec)
                if pol == "proposed":
                    top = ", ".join(f"{k.replace('_', ' ')} {v / tot:.0%}" for k, v in sorted(causes.items(), key=lambda x: -x[1]) if v) if tot else "-"
                    rows_w.append([cell_name(lv, up), q, f"{tot:,}", num(rec["wait_met_mean"], 3),
                                   num(rec["wait_missed_mean"], 2) if late_n else "-",
                                   pc(rec["met_behind_U3"], 1) if rec["met_behind_U3"] != "" else "-",
                                   pc(rec["late_behind_U3"], 1) if late_n else "-", top])
    write_csv("u1_queue_wait.csv", out_w)
    md += ["## 5. Queue wait of U1 tasks that missed versus met the deadline (proposed method, all seeds pooled)", "",
           "Wait = time from reaching the node to starting service. 'Behind a U3' = a U3 task was in service or waiting "
           "ahead of the U1 task when it reached the node. Cause = largest part of a missed task's response time (or "
           "what happened to it).", "",
           table(["Cell", "Queue", "U1 missed", "Mean wait, met (s)", "Mean wait, late (s)", "Met: behind a U3",
                  "Late: behind a U3", "Causes of U1 misses"], rows_w), ""]

    # ---------------- migration per seed
    rows_m, out_m = [], []
    for lv, up in [("medium", 0.95), ("medium", 0.8), ("medium", 0.6)]:
        for q in ("fcfs", "priority"):
            A = {r["seed"]: r for r in get("main", "base", lv, up, q, "proposed")}
            B = {r["seed"]: r for r in get("main", "base", lv, up, q, "abl_no_migration")}
            for s in sorted(set(A) & set(B)):
                a, b = A[s], B[s]
                out_m.append({"level": lv, "uptime": up, "queue": q, "seed": s, "late_with_migration": a["late"],
                              "late_without_migration": b["late"], "difference": a["late"] - b["late"],
                              "migrations": a["migrations"], "mig_link": a["mig_link"], "mig_battery": a["mig_battery"],
                              "stranded_running": a["stranded_running"], "stranded_waiting": a["stranded_waiting"],
                              "late_cause_queue_wait": a["late_cause_queue_wait"], "late_cause_stranded": a["late_cause_stranded"],
                              "late_cause_queue_wait_nomig": b["late_cause_queue_wait"], "late_cause_stranded_nomig": b["late_cause_stranded"],
                              "realised_uptime": a["realised_uptime"]})
            if A:
                sub = [m for m in out_m if (m["level"], m["uptime"], m["queue"]) == (lv, up, q)]
                d = paired(list(A.values()), list(B.values()), "late")
                ds = paired(list(A.values()), list(B.values()), "late_cause_stranded")
                rows_m.append([cell_name(lv, up), q, num(d["mean_a"]), num(d["mean_b"]), num(d["diff"]),
                               f"[{num(d['lo'])}, {num(d['hi'])}]", f"{d['wins_a_lower']}/{d['losses_a_higher']}/{d['ties']}",
                               num(statistics.mean(m["migrations"] for m in sub)),
                               num(statistics.mean(m["stranded_running"] for m in sub)),
                               num(statistics.mean(m["stranded_waiting"] for m in sub)),
                               num(ds["mean_b"]), num(statistics.mean(m["late_cause_queue_wait_nomig"] for m in sub))])
    write_csv("migration_per_seed.csv", out_m)
    md += ["## 6. Migration: late tasks per run with and without migration", "",
           "'Late' = all tasks (U1-U3) finished after their deadline in one run (1 measured day). The per-seed values are "
           "in migration_per_seed.csv. Stranded = Cloud tasks caught by a link drop: 'in service' cannot be moved, "
           "'waiting/in transit' can.", "",
           table(["Cell", "Queue", "Late, with mig.", "Late, without", "Paired diff.", "95% CI", "W/L/T", "Migrations",
                  "Stranded in service", "Stranded waiting", "Late from stranding (no mig.)", "Late from queueing (no mig.)"], rows_m), ""]

    # ---------------- speed sweep
    rows_s, out_s = [], []
    sweep = [("main", "base")] + sorted({(r["exp"], r["variant"]) for r in runs if r["exp"] == "speed_sweep"})
    for exp, var in sweep:
        for lv, up in [("medium", 0.6), ("high", 0.6)]:
            for q in ("fcfs", "priority"):
                rs = get(exp, var, lv, up, q, "proposed")
                if not rs:
                    continue
                line = [rs[0]["speeds"], f"{rs[0]['days']} d", cell_name(lv, up), q]
                rec = {"variant": var, "speeds": rs[0]["speeds"], "days": rs[0]["days"], "level": lv, "uptime": up, "queue": q}
                for pol in ("proposed", "abl_det_rod", "latency_greedy", "v1_design"):
                    c = mean_ci([r["U1_miss_rate"] for r in get(exp, var, lv, up, q, pol)])
                    rec[pol] = c["mean"] if c else ""
                    line.append(pc(c["mean"]) if c else "-")
                for b in ("abl_det_rod", "latency_greedy", "v1_design"):
                    d = paired(rs, get(exp, var, lv, up, q, b), "U1_miss_rate")
                    rec[f"diff_vs_{b}"], rec[f"p_vs_{b}"] = (d["diff"], d["p_t"]) if d else ("", "")
                    line.append(f"{pp(d['diff'])} (p {pval(d['p_t'])})" if d else "-")
                line.append(" / ".join(f"{statistics.mean(r[k] for r in rs):.2f}" for k in ("util_edge", "util_fog", "util_cloud")))
                rec["util"] = line[-1]
                out_s.append(rec)
                rows_s.append(line)
    write_csv("speed_sweep.csv", out_s)
    md += ["## 7. Sensitivity to the Edge : Fog : Cloud speed ratio (U1 miss rate)", "",
           "The arrival rate recalibrates to the local capacity for every ratio, so the load level means the same thing in "
           "each row. 1:4:20 is the placeholder used so far (taken from the main experiment). Every run has a 12-hour warm-up and 1 measured day.", "",
           table(["Edge:Fog:Cloud", "Days", "Cell", "Queue", "Proposed", "Det. RoD", "Latency-greedy", "v1.0",
                  "Proposed - det. RoD", "Proposed - greedy", "Proposed - v1.0", "Util. E/F/C (proposed)"], rows_s), ""]

    # ---------------- U1 as counts per day (supervisor check 3) and the wait estimate of each method (check 1)
    rows_c, out_c = [], []
    for q in ("priority", "fcfs"):
        for lv, up in CELL_ORDER:
            base = get("main", "base", lv, up, q, "proposed")
            if not base:
                continue
            for pol in ("proposed", "latency_greedy", "v1_design"):
                rs = get("main", "base", lv, up, q, pol)
                if not rs:
                    continue
                for r in rs:
                    r["U1_tasks_per_day"] = r["U1_tasks"] / r["days"]
                    r["U1_missed_per_day"] = r["U1_missed"] / r["days"]
                t = mean_ci([r["U1_tasks_per_day"] for r in rs])
                m = mean_ci([r["U1_missed_per_day"] for r in rs])
                rec = {"queue": q, "level": lv, "uptime": up, "policy": pol, "seeds": len(rs),
                       "U1_tasks_per_day": t["mean"], "U1_missed_per_day": m["mean"], "U1_missed_lo": m["lo"],
                       "U1_missed_hi": m["hi"], "U1_miss_rate": statistics.mean(r["U1_miss_rate"] for r in rs),
                       "U1_wait_pred_mean": statistics.mean(r["U1_wait_pred_mean"] for r in rs if r.get("U1_wait_pred_mean") not in ("", None)),
                       "U1_wait_actual_mean": statistics.mean(r["U1_wait_actual_mean"] for r in rs if r.get("U1_wait_actual_mean") not in ("", None))}
                d = paired(base, rs, "U1_missed_per_day") if pol != "proposed" else None
                if d:
                    rec.update(diff_proposed_minus=d["diff"], diff_lo=d["lo"], diff_hi=d["hi"],
                               W=d["wins_a_lower"], L=d["losses_a_higher"], p_t=d["p_t"])
                out_c.append(rec)
                rows_c.append([cell_name(lv, up), q, NAMES[pol], num(rec["U1_tasks_per_day"], 0),
                               f"{num(m['mean'])} [{num(m['lo'])}, {num(m['hi'])}]", pc(rec["U1_miss_rate"]),
                               f"{num(d['diff'])} [{num(d['lo'])}, {num(d['hi'])}]" if d else "-",
                               f"{d['wins_a_lower']}/{d['losses_a_higher']}" if d else "-",
                               f"{num(rec['U1_wait_pred_mean'], 2)} / {num(rec['U1_wait_actual_mean'], 2)}"])
    write_csv("u1_counts_per_day.csv", out_c)
    md += ["## 8. U1 misses as counts per day (20 seeds, 1 measured day each)", "",
           "All three methods use the same wait estimate: with priority queues it is the priority-aware ECT wait "
           "(est_wait in sim5.py, called by the proposed method, v1.0 and latency-greedy alike). The last column compares "
           "the mean predicted and actual queue wait of U1 tasks for each method. 'Proposed - method' is the paired "
           "difference in U1 tasks missed per day (negative = the proposed method misses fewer); W/L = seeds where the "
           "proposed method missed fewer / more.", "",
           table(["Cell", "Queue", "Method", "U1 tasks per day", "U1 missed per day [95% CI]", "U1 miss rate",
                  "Proposed - method [95% CI]", "W/L", "U1 wait predicted / actual (s)"], rows_c), ""]

    with open(os.path.join(OUT, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print("\nWritten to", OUT)


if __name__ == "__main__":
    main()
