import random

import phase2_tasks as p2
import phase3_sim as p3

cfg = p2.load_cfg()
P3 = cfg["phase3"]
results = []


def check(ok, name, extra=""):
    results.append(bool(ok))
    print("PASS" if ok else "FAIL", "-", name, extra)


print("(short runs of one simulated hour each, so this takes about a minute)\n")
pool, split_of = p3.prepare(cfg)
START = P3["start_hour"]


def run(name, level="medium", down=(), policy="proposed", compromised=(), p_wrong=0.0, trace_limit=0,
        trace_from_s=0.0, hours=1):
    return p3.run_scenario(cfg, pool, split_of, name, level, START, hours, down=down, policy=policy,
                           compromised=compromised, p_wrong=p_wrong, trace_limit=trace_limit,
                           trace_from_s=trace_from_s)


up = run("t_up")                                          # link always UP
dn = run("t_down", down=[[0, 3600]])                      # link DOWN for the whole hour
stress = {pol: run("t_stress", level="stress", down=[[0, 3600]], policy=pol,
                   trace_limit=200 if pol == "proposed" else 0, trace_from_s=1800) for pol in P3["policies"]}
n_tasks = sum(1 for _ in p3.window_tasks(cfg, pool, split_of, P3["split"], "medium", START, 1))
S = {k: p3.summarize(v) for k, v in {"up": up, "dn": dn, **{f"st_{p}": r for p, r in stress.items()}}.items()}

# ---------------- (a) P1 never reaches the Cloud (every method, every scenario)
allp1 = [S["up"]["P1_on_cloud"], S["dn"]["P1_on_cloud"]] + [S[f"st_{p}"]["P1_on_cloud"] for p in P3["policies"]]
check(sum(allp1) == 0, "(a) zero P1 tasks reach the Cloud, for every method",
      f"(link up: {S['up']['on_cloud']} Cloud tasks, none of them P1)")

# ---------------- (b) link DOWN blocks the Cloud, Edge authorization is unaffected
auth_up = {r["task_id"]: r["auth"] for r in up["rows"]}
auth_dn = {r["task_id"]: r["auth"] for r in dn["rows"]}
n_ok = sum(1 for v in auth_dn.values() if v == "OK")
check(S["dn"]["on_cloud"] == 0 and S["up"]["on_cloud"] > 0, "(b) link DOWN blocks the Cloud",
      f"(Cloud tasks: {S['up']['on_cloud']} with link up, {S['dn']['on_cloud']} with link down)")
check(auth_up == auth_dn and n_ok > 0,
      "(b) Edge authorization is identical with the link down (holds by design: the saved rules are never updated)",
      f"({n_ok} tasks authorized while the link was down)")
check(S["dn"]["on_edge"] + S["dn"]["on_fog"] > 0, "(b) during the outage the work moves to the local nodes",
      f"(Edge {S['dn']['on_edge']}, Fog {S['dn']['on_fog']})")

# ---------------- (c) every task ends in exactly one logged final state
ok_c = True
for res in [up, dn] + list(stress.values()):
    ids = [r["task_id"] for r in res["rows"]]
    if len(ids) != len(set(ids)) or any(r["final_state"] not in p3.FINAL_STATES for r in res["rows"]):
        ok_c = False
    if any(r["auth"] != "OK" and r["node"] for r in res["rows"]):
        ok_c = False
check(ok_c and len(up["rows"]) == n_tasks, "(c) every task has exactly one logged final state",
      f"({len(up['rows'])} of {n_tasks} tasks)")
check(run("t_up")["rows"] == up["rows"], "re-running gives identical results")

# ---------------- same workload for every method
ids0 = {r["task_id"]: r["auth"] for r in stress["proposed"]["rows"]}
same = all({r["task_id"]: r["auth"] for r in stress[p]["rows"]} == ids0 for p in P3["policies"])
check(same, "all methods are run on exactly the same tasks and the same authorization outcomes",
      f"({len(ids0)} tasks, methods: {', '.join(P3['policies'])})")

# ---------------- RBAC
nodes = p3.build_nodes(cfg)
edges = [n for n in nodes if n.tier == "edge"]
rules = P3["access_rules"]["roles"]
types = list(cfg["phase2"]["task_types"].keys())
rbac_ok = all(p3.authorize(e, role, True, ty) == ("OK" if ty in rules[role] else "DENIED_RBAC")
              for e in edges for role in rules for ty in types)
rbac_ok = rbac_ok and p3.authorize(edges[0], "doctor", False, "alert_check") == "DENIED_AUTH" \
    and p3.authorize(edges[0], "visitor", True, "alert_check") == "DENIED_RBAC"
check(rbac_ok and all(e.rules and e.rules_version for e in edges),
      "RBAC: every Edge holds a saved copy of the rules; every role/task type is allowed or denied correctly",
      f"({len(rules)} roles x {len(types)} task types)")
check(S["up"]["denied_auth"] > 0 and S["up"]["denied_rbac"] > 0, "denied requests are logged and stop at the Edge",
      f"(identity {S['up']['denied_auth']}, RBAC {S['up']['denied_rbac']})")

# ---------------- stress scenario: deadlines really are missed, and the filters really bite
sp = S["st_proposed"]
check(all(S[f"st_{p}"]["late"] > 0 for p in P3["policies"]),
      "stress scenario: deadlines are actually missed by every method",
      {p: S[f"st_{p}"]["late"] for p in P3["policies"]})
check(sp["excl_too_risky"] > 0 and sp["excl_link_down"] > 0 and sp["excl_privacy"] > 0,
      "stress scenario: the privacy, link and delay-risk filters all exclude nodes",
      f"(privacy {sp['excl_privacy']}, link_down {sp['excl_link_down']}, too_risky {sp['excl_too_risky']})")
trace = stress["proposed"]["trace"]
p1_cloud = [t for t in trace if t["privacy"] == "P1" and t["tier"] == "cloud"]
chosen = [t for t in trace if t["chosen"] == "YES"]
fb = [t for t in trace if t["chosen"] == "FALLBACK"]
check(p1_cloud and all(t["excluded_by"] == "privacy" for t in p1_cloud)
      and all(t["excluded_by"] == "-" for t in chosen) and all(t["excluded_by"] == "too_risky" for t in fb),
      "filter: the Cloud is excluded for every P1 task; chosen nodes passed every filter; fallback nodes fail only the risk filter",
      f"({len(trace)} node decisions, {len(chosen)} chosen, {len(fb)} fallback)")
rod_values = [t["rod"] for t in trace if t["chosen"] in ("YES", "FALLBACK")]
risky = [t for t in trace if t["excluded_by"] == "too_risky"]
check(len(risky) > 0 and max(rod_values) > 0,
      "the trace shows real risk: nodes excluded as too risky, and chosen or fallback nodes with RoD above 0",
      f"(highest RoD among chosen/fallback nodes: {max(rod_values):.3f}; {len(risky)} node exclusions for risk)")
print("RESULT - U1 missed deadlines in the stress scenario:",
      {p: f"{S[f'st_{p}']['U1_miss_rate']:.1%}" for p in P3["policies"]},
      "| mean response (s):", {p: S[f"st_{p}"]["mean_response_s"] for p in P3["policies"]})

# ---------------- load balance: ties, drift, Jain
rng = random.Random(1)
idle = p3.build_nodes(cfg)
t_task = {"task_id": "X1", "urgency": "U2", "privacy": "P2", "size_kb": 20, "work_units": 1.0,
          "deadline_s": 30, "t_arr": 0.0}
p1_task = dict(t_task, privacy="P1")                     # P1: the Cloud is excluded, so only local nodes compete
picks = set()
for _ in range(60):
    ev = p3.evaluate(cfg, idle, idle[0], p1_task, 0.0, p3.Link([]), rng)
    picks.add(ev["best"][0].name)
fogs_picked = {n for n in picks if n.startswith("Fog")}
busy = p3.build_nodes(cfg)
busy[3].busy_until = 5.0                                 # Fog1 has a queue
least = {p3.evaluate(cfg, busy, busy[0], p1_task, 0.0, p3.Link([]), random.Random(i))["best"][0].name
         for i in range(30)}
check(len(fogs_picked) >= 2 and "Fog1" not in least,
      "ties are broken by least load, then at random (identical idle Fog nodes all get used; a Fog with a queue is avoided)",
      f"(picked: {sorted(picks)})")
nd = p3.Node("N", "fog", 4.0, 0.5)
vals = [p3.current_trust(nd, t, 600, 1.0) for t in (100, 600, 3000)]
check(vals[0] < vals[1] < vals[2] and vals[2] > 0.99, "trust of a node with no new observations drifts up toward full trust",
      f"(0.50 -> {vals[0]:.2f} -> {vals[1]:.2f} -> {vals[2]:.2f})")
check(S["up"]["jain_fog"] >= 0.9, "load is balanced across the three Fog nodes (Jain's index >= 0.9)",
      f"(Jain Fog {S['up']['jain_fog']}, Jain over the 6 local nodes {S['up']['jain_local']}; "
      f"Edges are 4x slower, so they are used only under load)")

# ---------------- urgent tasks fall back to the best available node instead of retrying
fb_unit = p3.build_nodes(cfg)
for n in fb_unit:
    if n.tier != "cloud":
        n.busy_until = 500.0                             # every local node is hopelessly queued
u_task = dict(t_task, urgency="U1", privacy="P1", deadline_s=5)
ev = p3.evaluate(cfg, fb_unit, fb_unit[0], u_task, 0.0, p3.Link([]), random.Random(0))
check(ev["best"] is None and ev["fallback"] is not None and ev["fallback"][0].tier != "cloud",
      "a U1 task that no node can serve on time falls back to the least risky node that passes the hard rules")
check(all(s["unplaced"] == 0 for s in (S["dn"], S["up"], sp)) and sp["fallback"] > 0,
      "no U1/U2 task is left unplaced", f"(stress: {sp['fallback']} fallback placements)")

# ---------------- predicted delay risk versus observed late rate
rows_cal, tot = p3.calibration(stress["proposed"])
placed = sum(1 for r in stress["proposed"]["rows"]
             if r["pred_rod"] != "" and r["final_state"] in ("COMPLETED", "COMPLETED_LATE"))
check(sum(r["tasks"] for r in rows_cal) == placed and placed > 0 and 0 <= tot["brier"] <= 1,
      "predicted delay risk is compared with the observed late rate",
      f"(mean predicted {tot['mean_predicted_risk']}, observed {tot['observed_late_rate']}, "
      f"Brier {tot['brier']}, ECE {tot['ece']})")

# ---------------- wrong results are their own state
d = P3["demo_trust"]
tr = run("t_trust", compromised=d["compromised"], p_wrong=d["p_wrong"])
st = p3.summarize(tr)
wrong = [r for r in tr["rows"] if r["final_state"] == "WRONG_RESULT"]
check(len(wrong) > 0 and all(r["node"] in d["compromised"] for r in wrong) and st["wrong_result"] == len(wrong)
      and st["on_time"] + st["late"] + st["wrong_result"] == sum(1 for r in tr["rows"] if r["node"]),
      "a wrong result is logged as its own final state, not as COMPLETED", f"({len(wrong)} wrong results)")

# ---------------- EWMA trust and the estimates
check(abs(p3.ewma_update(0.9, 1, 0.1) - 0.91) < 1e-9 and abs(p3.ewma_update(0.9, 0, 0.1) - 0.81) < 1e-9,
      "EWMA trust update T(t+1) = alpha*o + (1 - alpha)*T(t)")
tmap = {n.name: n.trust for n in tr["nodes"]}
bad = d["compromised"][0]
others = min(v for k, v in tmap.items() if k != bad)
share = lambda res: sum(1 for r in res["rows"] if r["node"] == bad) / max(1, sum(1 for r in res["rows"] if r["node"]))
check(share(tr) < share(up), "a node that returns wrong results is used less than when it is honest",
      f"(share of tasks {share(tr):.1%} vs {share(up):.1%}; final trust {bad} {tmap[bad]:.2f}, others >= {others:.2f})")
th = P3["trust"]["threshold"]
nodes2 = p3.build_nodes(cfg)
nodes2[4].trust = th - 0.1                               # Fog2 below the threshold
tr_rows = []
ev2 = p3.evaluate(cfg, nodes2, nodes2[0], t_task, 0.0, p3.Link([]), random.Random(0), tr_rows)
fog2 = [t for t in tr_rows if t["node"] == "Fog2"][0]
check(fog2["excluded_by"] == "untrusted" and ev2["best"][0].name != "Fog2",
      "a node below the trust threshold is filtered out and never chosen")
node = p3.Node("X", "fog", 4.0, 0.9)
entry = p3.Node("E", "edge", 1.0, 0.9)
task = {"size_kb": 20, "work_units": 1.0, "deadline_s": 30, "t_arr": 0.0}
r0, _ = p3.analytic_rod(cfg, 0.0, task, node, entry)
node.busy_until = 40.0
r_q, _ = p3.analytic_rod(cfg, 0.0, task, node, entry)
r_s, _ = p3.analytic_rod(cfg, 0.0, task, p3.Node("Y", "fog", 0.05, 0.9), entry)
r_t, _ = p3.analytic_rod(cfg, 0.0, dict(task, deadline_s=0.5), p3.Node("Z", "fog", 4.0, 0.9), entry)
r_late, _ = p3.analytic_rod(cfg, 100.0, task, p3.Node("W", "fog", 4.0, 0.9), entry)
check(0 <= r0 <= 1 and r_q > r0 and r_s > r0 and r_t > r0 and r_late > 0.999,
      "analytic RoD rises with a longer queue, a slower node and a tighter deadline, and is 1 once the deadline has passed",
      f"(idle {r0:.3f}, long queue {r_q:.3f}, slow node {r_s:.3f}, tight deadline {r_t:.3f}, past deadline {r_late:.3f})")

print("\nSummary:", sum(results), "of", len(results), "checks passed")
