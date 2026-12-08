"""Builds the C2 result tables from data/phase6/c2_runs.jsonl (or the file named as the first argument).

    python analyse_c2.py

Writes c2_runs.csv, c2_summary.csv, c2_paired.csv and results_c2.md to data/phase6, and prints the tables.
"""
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

from analyse_checks import mean_ci, paired, pval, table

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "phase6")
NAMES = {"proposed_rf": "Proposed + RF trust", "proposed": "Proposed + EWMA trust", "proposed_no_trust": "Proposed, no trust",
         "abl_hard_trust": "Proposed, hard trust for all (EWMA)", "v1_design": "v1.0 trust-aware (EWMA)",
         "latency_greedy": "Latency-greedy (no trust)", "abl_hard_trust_rf": "Proposed, hard trust for all (RF)"}
ATT = {"none": "no attack (0 compromised)", "wrong": "wrong results", "drop": "dropped tasks", "onoff": "on-off"}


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


def pc(x, d=2):
    return "-" if x in ("", None) else f"{100 * x:.{d}f}%"


def f1(x, d=1):
    return "-" if x in ("", None) else f"{x:,.{d}f}"


def main():
    path = os.path.join(OUT, sys.argv[1] if len(sys.argv) > 1 else "c2_runs.jsonl")
    runs = [json.loads(l) for l in open(path) if l.strip()]
    for r in runs:
        r["per_day"] = 1.0 / float(r["days"])
        for k in ("bad_total", "U1_bad", "U1_missed", "on_attacker", "on_attacker_U1", "wrong_silent", "dropped", "wrong_detected"):
            r[k + "_day"] = r[k] * r["per_day"]
    write_csv("c2_runs.csv", runs)
    G = defaultdict(list)
    for r in runs:
        G[(r["level"], r["target_uptime"], r["attack"], r["policy"])].append(r)
    cells = sorted({(r["level"], r["target_uptime"]) for r in runs}, key=lambda c: (c[0] != "medium", -c[1]))
    pols = [p for p in NAMES if any(r["policy"] == p for r in runs)]
    atts = [a for a in ("none", "wrong", "drop", "onoff") if any(r["attack"] == a for r in runs)]
    md = ["# C2: placement under attack - results", "",
          f"Source: `{os.path.basename(path)}`, {len(runs)} runs, seeds {min(r['seed'] for r in runs)}-{max(r['seed'] for r in runs)}. "
          "On each seed 0, 1 or 2 of the 6 local nodes are compromised (in turn over the seeds); the attack starts with the "
          "measured day. Every method sees the same compromised nodes and the same bad results on a seed (paired). Priority "
          "queues. 'U1 failed' = U1 tasks that missed the deadline or got a wrong or dropped result. 'Bad results' = wrong "
          "(caught or silent) plus dropped results. 'On attacker' = share of tasks run on a compromised node while it was "
          "attacking. Detection = time from the start of the attack until the node's trust first fell below 0.6 (a node never "
          "flagged counts as the whole day). False flags = share of time an honest node's trust was below 0.6.", ""]
    summ = []
    for lv, up in cells:
        md += [f"## {lv} load, {int(round(up * 100))}% uptime", ""]
        rows = []
        for a in atts:
            for p in pols:
                rs = G.get((lv, up, a, p), [])
                if not rs:
                    continue
                c = mean_ci([r["U1_miss_rate"] for r in rs])
                rec = {"level": lv, "uptime": up, "attack": a, "policy": p, "seeds": len(rs),
                       "U1_failed": c["mean"], "U1_failed_lo": c["lo"], "U1_failed_hi": c["hi"],
                       "U2_failed": statistics.mean(r["U2_miss_rate"] for r in rs),
                       "U3_failed": statistics.mean(r["U3_miss_rate"] for r in rs),
                       "U1_bad_day": statistics.mean(r["U1_bad_day"] for r in rs),
                       "bad_day": statistics.mean(r["bad_total_day"] for r in rs),
                       "silent_wrong_day": statistics.mean(r["wrong_silent_day"] for r in rs),
                       "on_attacker_share": statistics.mean(r["on_attacker_share"] for r in rs),
                       "U1_deadline_missed_day": statistics.mean(r["U1_deadline_missed"] * r["per_day"] for r in rs),
                       "false_flag_share": statistics.mean(r["false_flag_share"] for r in rs)}
                det = [r["detect_time_capped_s"] for r in rs if r["detect_time_capped_s"] != ""]
                rec["detect_min"] = statistics.mean(det) / 60.0 if det else ""
                nd = sum(r["detected_nodes"] for r in rs)
                nc = sum(r["n_comp"] for r in rs)
                rec["nodes_detected"] = f"{nd}/{nc}" if nc else ""
                summ.append(rec)
                rows.append([ATT[a], NAMES[p], rec["seeds"], f"{pc(c['mean'])} [{pc(c['lo'])}, {pc(c['hi'])}]",
                             f1(rec["U1_bad_day"]), f1(rec["U1_deadline_missed_day"]), f1(rec["bad_day"], 0),
                             f1(rec["silent_wrong_day"], 0), pc(rec["on_attacker_share"]),
                             f1(rec["detect_min"], 0) if rec["detect_min"] != "" else "-", rec["nodes_detected"] or "-",
                             pc(rec["false_flag_share"])])
        md += [table(["Attack", "Method", "Seeds", "U1 failed [95% CI]", "U1 wrong or lost / day (incl. ordinary faults)", "U1 late / day",
                      "Bad results / day", "Silent wrong / day", "On attacker", "Detection (min)", "Nodes flagged",
                      "False flags"], rows), ""]
    write_csv("c2_summary.csv", summ)

    # paired differences: RF against every other method
    pdiff = []
    metrics = ["U1_miss_rate", "U1_bad", "bad_total", "on_attacker_share", "U2_miss_rate", "U1_deadline_missed"]
    for lv, up in cells:
        for a in atts:
            for b in pols:
                for A_ in ("proposed_rf", "proposed"):
                    if b == A_ or (A_ == "proposed" and b == "proposed_rf"):
                        continue
                    for m in metrics:
                        d = paired(G.get((lv, up, a, A_), []), G.get((lv, up, a, b), []), m)
                        if d:
                            pdiff.append(dict(level=lv, uptime=up, attack=a, A=A_, B=b, metric=m, **d))
    write_csv("c2_paired.csv", pdiff)
    HEAD = ["Cell", "Attack", "B", "Seeds", "A", "B value", "Paired diff. A-B", "95% CI", "W/L", "p (t)"]
    for A_, m, lab, fmt in (("proposed_rf", "U1_miss_rate", "U1 failed", "pct"), ("proposed_rf", "bad_total", "bad results per day", "num"),
                            ("proposed", "U1_miss_rate", "U1 failed", "pct"), ("proposed", "bad_total", "bad results per day", "num")):
        md += [f"## Paired: {NAMES[A_]} (A) against each method (B): {lab}", ""]
        rows = []
        for d in pdiff:
            if d["A"] != A_ or d["metric"] != m:
                continue
            f = (lambda v: f"{100 * v:+.2f} pp") if fmt == "pct" else (lambda v: f"{v:+,.1f}")
            g = (lambda v: pc(v)) if fmt == "pct" else (lambda v: f1(v))
            rows.append([f"{d['level']} {int(round(d['uptime'] * 100))}%", ATT[d["attack"]], NAMES[d["B"]], d["n"], g(d["mean_a"]),
                         g(d["mean_b"]), f(d["diff"]), f"[{f(d['lo'])}, {f(d['hi'])}]" if d["lo"] != "" else "-",
                         f"{d['wins_a_lower']}/{d['losses_a_higher']}", pval(d["p_t"])])
        md += [table(HEAD, rows), ""]

    # by number of compromised nodes
    md += ["## By number of compromised nodes (U1 failed, mean over seeds)", ""]
    rows = []
    for lv, up in cells:
        for a in [x for x in atts if x != "none"]:
            for n in (1, 2):
                line = [f"{lv} {int(round(up * 100))}%", ATT[a], n]
                for p in pols:
                    rs = [r for r in G.get((lv, up, a, p), []) if r["n_comp"] == n]
                    line.append(pc(statistics.mean(r["U1_miss_rate"] for r in rs)) if rs else "-")
                rows.append(line)
    md += [table(["Cell", "Attack", "Compromised"] + [NAMES[p] for p in pols], rows), ""]

    vf = os.path.join(OUT, "rf_validation.csv")
    if os.path.exists(vf):
        rows = [[r["attack"], r["detector"], r["rows"], r["positives"], f"{float(r['pr_auc']):.3f}", f"{float(r['recall']):.3f}",
                 f"{float(r['precision']):.3f}", f"{float(r['false_positive_rate']):.4f}"] for r in csv.DictReader(open(vf))]
        md += ["## RF trust model on the validation seeds (201-205, never used in training)", "",
               "Every 2 minutes, each local node is a row: compromised or honest. A row counts as 'flagged' when the detector's "
               "trust is below 0.6 (RF: P(compromised) above 0.4; EWMA: 1 - EWMA above 0.4).", "",
               table(["Attack", "Detector", "Rows", "Compromised rows", "PR-AUC", "Recall", "Precision", "False-positive rate"], rows), ""]
    with open(os.path.join(OUT, "results_c2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print("\nWritten to", OUT)


if __name__ == "__main__":
    main()
