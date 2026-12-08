"""Acceptance checks for the attack injector, the trust models and the Random Forest (sim6, rf_trust).

    python test_phase6.py          about 5 minutes
"""
import os
import random
import statistics

import phase3_sim as p3
import rf_trust
import sim5
import sim6

cfg = sim5.load_cfg4()
cfg["seed"] = 401
results = []


def check(ok, name, extra=""):
    results.append(bool(ok))
    print("PASS" if ok else "FAIL", "-", name, extra, flush=True)


print("(short runs; this takes a few minutes)\n")
pool, split_of = p3.prepare(cfg)
R = dict(uptime=0.6, level="medium", hours=8, warm_s=7200.0, start_hour=8, queue="priority")


def run(policy, attack="none", n_comp=0, c=None, **kw):
    a = dict(R, **kw)
    return sim6.run_scenario6(c or cfg, pool, split_of, name="t6", policy=policy, attack=attack, n_comp=n_comp, **a)


is_attack = lambda r: r["final_state"] in sim6.BAD_STATES and r["why"].startswith("attack")

# ---------------------------------------------------------------- no attack: identical to sim5
cfg0 = dict(cfg, phase6=dict(cfg["phase6"], benign_fault_rate=0.0))
for pol, q in (("proposed", "priority"), ("latency_greedy", "fcfs")):
    a = sim5.run_scenario4(cfg, pool, split_of, name="t6", policy=pol, **dict(R, queue=q))
    b = run(pol, queue=q, c=cfg0)
    check(a["rows"] == b["rows"], f"regression: with no attack and no ordinary faults, sim6 gives exactly sim5's result "
          f"for every task ({pol}, {q})", f"({len(a['rows'])} tasks)")
nb = run("proposed_no_trust")
s_nb = sim6.summarize6(nb)
loc = s_nb["on_edge"] + s_nb["on_fog"] + s_nb["benign_faults"]
check(s_nb["bad_total"] == 0 and 0.007 < s_nb["benign_faults"] / loc < 0.013
      and all(r["final_state"] != "WRONG_RESULT" and r["tier"] != "cloud" for r in nb["rows"] if r["why"] == "fault:benign"),
      "ordinary faults: with no attack, local nodes lose about 1% of results and return no wrong results",
      f"({s_nb['benign_faults']} of {loc} = {s_nb['benign_faults'] / loc:.2%})")

# ---------------------------------------------------------------- who is compromised
seeds = cfg["phase6"]["seeds"]
counts = [sim6.n_compromised_for(cfg, s, seeds) for s in seeds]
c1 = sim6.compromised_nodes(cfg, 2)
others = {tuple(sim6.compromised_nodes(dict(cfg, seed=s), 2)) for s in seeds}
check(counts.count(0) == 7 and counts.count(1) == 7 and counts.count(2) == 6 and c1 == sim6.compromised_nodes(cfg, 2)
      and all(n.startswith(("Edge", "Fog")) for n in c1) and len(set(c1)) == 2 and len(others) > 3,
      "attackers: 0, 1 or 2 local nodes per seed (7/7/6 seeds), never the Cloud, the same nodes for every method",
      f"(seed 401: {c1})")

# ---------------------------------------------------------------- wrong results
w = run("proposed_no_trust", "wrong", 2)
comp = set(w["comp"])
bad = [r for r in w["rows"] if is_attack(r)]
s_w = sim6.summarize6(w)
share = s_w["bad_total"] / max(1, s_w["on_attacker"])
silent = s_w["wrong_silent"] / max(1, s_w["wrong_silent"] + s_w["wrong_detected"])
check(bad and all(r["node"] in comp for r in bad) and all(r["final_state"] == "WRONG_RESULT" for r in bad)
      and abs(share - 0.5) < 0.05 and abs(silent - 0.2) < 0.05,
      "wrong results: only compromised nodes return them, on about half of their tasks, and about 20% pass the check unseen",
      f"({share:.1%} of {s_w['on_attacker']} tasks wrong; {silent:.1%} silent)")
check(s_w["U1_missed"] == s_w["U1_deadline_missed"] + s_w["U1_bad"] and s_w["U1_bad"] > 0,
      "outcomes: a U1 task with a wrong or dropped result counts as failed in the U1 miss rate",
      f"({s_w['U1_deadline_missed']} late + {s_w['U1_bad']} bad = {s_w['U1_missed']})")

# ---------------------------------------------------------------- drops
d = run("proposed_no_trust", "drop", 2)
s_d = sim6.summarize6(d)
check(s_d["dropped"] > 0 and s_d["wrong_detected"] == s_d["wrong_silent"] == 0
      and abs(s_d["dropped"] / max(1, s_d["on_attacker"]) - 0.5) < 0.05,
      "drops: compromised nodes drop about half of their tasks and return no wrong results",
      f"({s_d['dropped']} of {s_d['on_attacker']} dropped)")

# ---------------------------------------------------------------- on-off
o = run("proposed_no_trust", "onoff", 2)
att = sim6.Attack(cfg, "onoff", o["comp"], R["warm_s"])
bad_o = [r for r in o["rows"] if is_attack(r)]
idx = {n.name: i for i, n in enumerate(o["nodes"])}
on_share = statistics.mean(att.active(o["comp"][0], R["warm_s"] + k * 10.0) for k in range(3600))
check(bad_o and all(att.active(r["node"], r["arrival_s"] + r["response_s"]) for r in bad_o) and abs(on_share - 0.25) < 0.01,
      "on-off: bad results come only from the 'on' phases, which are 15 minutes of every hour",
      f"({len(bad_o)} bad results; on {on_share:.0%} of the time)")
before = [r for r in o["rows"] if is_attack(r) and r["arrival_s"] + r["response_s"] < R["warm_s"]]
check(not before, "attacks start with the measured period (nothing goes wrong during the warm-up)")

# ---------------------------------------------------------------- paired
o2 = run("latency_greedy", "onoff", 2)
both = {r["task_id"]: r for r in o["rows"] if r["node"] in comp}
same = [(r, both[r["task_id"]]) for r in o2["rows"] if r["task_id"] in both and r["node"] == both[r["task_id"]]["node"]
        and att.active(r["node"], r["arrival_s"] + r["response_s"]) and att.active(r["node"], both[r["task_id"]]["arrival_s"] + both[r["task_id"]]["response_s"])]
check(o2["comp"] == o["comp"] and same and all((a["final_state"] in sim6.BAD_STATES) == (b["final_state"] in sim6.BAD_STATES) for a, b in same),
      "paired: two methods face the same attackers, and a task run on the same attacker gets the same outcome",
      f"({len(same)} such tasks)")

# ---------------------------------------------------------------- trust models
e = run("proposed", "wrong", 2)
s_e = sim6.summarize6(e)
check(s_e["detected_nodes"] >= 1 and s_e["false_flag_share"] < 0.01 and s_e["bad_total"] < s_w["bad_total"],
      "EWMA trust: falls below 0.6 for attacking nodes, rarely for honest ones, and the proposed method then sends "
      "fewer tasks to them", f"({s_e['detected_nodes']} of 2 flagged; bad results {s_e['bad_total']} vs {s_w['bad_total']} without trust)")
check(not w["detect"] and not sim6.run_scenario6(cfg, pool, split_of, name="t6", policy="latency_greedy", attack="wrong",
                                                 n_comp=2, **R)["detect"],
      "methods without trust (no-trust ablation, latency-greedy) keep trust at 1 under attack")
run_u = sim5.Run(cfg, "unit", "proposed", sim6.POLICIES["proposed"], p3.Link([]))
fog1 = run_u.nodes[3]
fog1.trust, fog1.trust_t = 0.3, 0.0
mk = lambda u, p: {"task_id": "W0000001", "urgency": u, "privacy": p, "size_kb": 2, "work_units": 0.2,
                   "deadline_s": {"U1": 5, "U2": 30, "U3": 120}[u], "t_arr": 0.0, "sim_patient": "SP01",
                   "task_type": "alert_check", "role": "device", "auth": "OK", "entry": run_u.nodes[0], "rng": random.Random(1)}
why1 = dict(sim5.evaluate_x(cfg, run_u, run_u.nodes[0], mk("U1", "P2"), 0.0)["why"])
why3 = dict(sim5.evaluate_x(cfg, run_u, run_u.nodes[0], mk("U3", "P2"), 0.0)["why"])
check(why1["Fog1"] == "untrusted" and why3["Fog1"] != "untrusted",
      "trust rule: an untrusted node is excluded for U1 (and P1) tasks, and only scored down for other tasks")
h = sim6.History()
for k in range(30):
    h.add(k * 10.0, 1 if k % 3 == 0 else 0, 1 if k % 3 == 0 else 0, 0.1)
x = h.features(300.0)
x2 = h.features(300.0 + 3600.0 + 1)
check(len(x) == len(rf_trust.FEATURES) and abs(x[0] - 3 / 10) < 1e-9 and abs(x[1] - 10 / 30) < 1e-9
      and abs(x[2] - 10 / 30) < 1e-9 and x[3] == 0 and abs(x[4] - 19 / 29) < 1e-9 and x[5] == 1 / 50
      and abs(x[6] - 10 / 30) < 1e-9 and abs(x[7] - 30 / 3600) < 1e-9 and x2[6] == 0.0 and x2[7] == 1.0,
      "RF features: failure shares, switches, longest failure run, the failure rate in the last hour and the time "
      "since the last failure are computed correctly (all rates, no load or node type)")

# ---------------------------------------------------------------- the Random Forest
rng = random.Random(3)
X, y = [], []
for i in range(4000):
    c = i % 2
    xx = [rng.random() for _ in range(9)]
    if c:
        xx[1] = 0.3 + 0.7 * xx[1]
    else:
        xx[1] = 0.35 * xx[1]
    X.append(xx)
    y.append(c)
m = rf_trust.train(X[:3000], y[:3000], n_trees=20, max_depth=6, seed=2)
pr = [rf_trust.predict(m, xx) for xx in X[3000:]]
ap = rf_trust.average_precision(y[3000:], pr)
tmp = os.path.join(sim5.BASE, "data", "phase6", "_test_model.json")
os.makedirs(os.path.dirname(tmp), exist_ok=True)
rf_trust.save(m, tmp)
m2 = rf_trust.load(tmp)
os.remove(tmp)
check(ap > 0.95 and [rf_trust.predict(m2, xx) for xx in X[3000:3050]] == pr[:50]
      and rf_trust.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.1, 0.2]) == 0.75
      and rf_trust.average_precision([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2]) == 1.0,
      "Random Forest: learns a simple held-out pattern, gives the same answers after saving and loading, and the "
      "PR-AUC formula is right on known examples", f"(held-out PR-AUC {ap:.3f})")
mf = os.path.join(sim5.BASE, cfg["phase6"]["rf"]["model_file"])
if os.path.exists(mf):
    r_rf = run("proposed_rf", "wrong", 2)
    s_rf = sim6.summarize6(r_rf)
    tr = [n.trust for n in r_rf["nodes"] if n.cap is not None]
    check(all(0.0 <= v <= 1.0 for v in tr) and s_rf["detected_nodes"] >= 1 and s_rf["false_flag_share"] < 0.05,
          "RF trust: the trained model runs inside the simulator, flags attacking nodes and few honest ones",
          f"({s_rf['detected_nodes']} of 2 flagged, after {s_rf['detect_mean_s'] / 60:.0f} min; honest nodes flagged "
          f"{s_rf['false_flag_share']:.2%} of the time; bad results {s_rf['bad_total']} vs {s_e['bad_total']} with EWMA)")
else:
    check(False, "RF trust: the trained model runs inside the simulator", "(no rf_model.json yet: run train_rf.py first)")

print(f"\nSummary: {sum(results)} of {len(results)} checks passed")

