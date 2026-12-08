import copy
import json
import os
import random
import statistics
from collections import deque

import models
import phase3_sim as p3
import sim4

cfg = sim4.load_cfg4()
P4 = cfg["phase4"]
results = []


def check(ok, name, extra=""):
    results.append(bool(ok))
    print("PASS" if ok else "FAIL", "-", name, extra)


print("(short runs plus a few one-day runs; this takes a few minutes)\n")
pool, split_of = p3.prepare(cfg)
lk = P4["link"]


def make_task(i, urgency="U3", privacy="P2", work=100.0, entry=None, size=20):
    return {"task_id": f"W{i:07d}", "urgency": urgency, "privacy": privacy, "size_kb": size, "work_units": work,
            "deadline_s": {"U1": 5, "U2": 30, "U3": 120}[urgency], "t_arr": 0.0, "sim_patient": "SP01",
            "task_type": "trend_analysis", "role": "device", "auth": "OK", "entry": entry,
            "rng": random.Random(i)}


def fresh_run(policy="proposed", link=None, flags=None):
    run = sim4.Run(cfg, "unit", policy, dict(sim4.POLICIES[policy], **(flags or {})), link or p3.Link([]))
    run.rng_tie = random.Random(1)
    return run


def queue_tasks(run, node, n, t=0.0, work=100.0):
    """Put n long tasks on a node at time t: the first runs, the others wait."""
    entry = run.nodes[0]
    tasks = []
    for i in range(n):
        task = make_task(i + 1, work=work, entry=entry)
        sim4.place(cfg, run, task, node, t, None, False, 0)
        tasks.append(task)
    return tasks


# ================================================================ link model
long_run = {u: models.LinkModel(u, cfg["seed"], 24 * 400, lk["step_s"], lk["mean_down_s"], lk["tod_factor"], 0, "long")
            for u in lk["uptimes"]}
check(all(abs(long_run[u].realised_uptime() - u) <= 0.01 for u in long_run),
      "link: measured uptime is within 1 percentage point of the target over 400 days",
      {u: round(long_run[u].realised_uptime(), 4) for u in long_run})
drops = long_run[0.80].drops()
eve = sum(1 for d in drops if 18 <= (d / 3600) % 24 < 24)
night = sum(1 for d in drops if 0 <= (d / 3600) % 24 < 6)
check(eve > 1.5 * night, "link: outages follow the time-of-day pattern (more in the evening than at night)",
      f"(evening {eve} outage starts, night {night})")
runs_, cur = [], 0
for s in long_run[0.60].states:
    if not s:
        cur += 1
    elif cur:
        runs_.append(cur)
        cur = 0
check(abs(statistics.mean(runs_) * lk["step_s"] - lk["mean_down_s"]) < 0.15 * lk["mean_down_s"],
      "link: the mean outage length matches the configured value",
      f"({statistics.mean(runs_) * lk['step_s'] / 60:.0f} min, configured {lk['mean_down_s'] / 60:.0f} min)")

# ================================================================ solar and battery: energy accounting
sol = lambda h: models.solar_w(h * 3600, 0, 6, 18, 100)
check(sol(2) == 0 and sol(22) == 0 and abs(sol(12) - 100) < 1e-6 and abs(sol(9) - sol(15)) < 1e-6 and sol(9) < sol(12),
      "solar: zero at night, a sine-shaped curve with its maximum at midday", f"(07:00 {sol(7):.0f} W, 12:00 {sol(12):.0f} W)")


def big_battery_node():
    nd = sim4.build_nodes(cfg)[3]                                # a Fog node, with a battery too big to be clamped
    nd.cap, nd.soc = 1e6, 5e5
    nd.min_soc = nd.max_soc = nd.soc
    return nd


def step_to(nd, t_end, step=30):
    t = nd.last_t
    while t < t_end:
        t = min(t + step, t_end)
        sim4.advance(cfg, nd, t)


nd = big_battery_node()                                        # night, idle: the charge must fall by exactly the idle power
soc0 = nd.soc
step_to(nd, 6 * 3600)
expected = soc0 - nd.p_idle * 6
check(abs(nd.soc - expected) < 1e-6, "battery: an idle node at night loses exactly its idle power",
      f"({soc0 - nd.soc:.3f} Wh lost, expected {nd.p_idle * 6:.3f} Wh)")
soc1 = nd.soc                                                  # 06:00 to 12:00, idle: the charge must follow the solar integral
step_to(nd, 12 * 3600)
eta = cfg["phase4"]["solar"]["eta"]
integral = sum(eta * sim4.solar_now(cfg, s + 0.5, nd.panel_w) for s in range(6 * 3600, 12 * 3600)) / 3600.0
expected = soc1 + integral - nd.p_idle * 6
check(nd.soc > soc1 and abs(nd.soc - expected) / abs(expected - soc1) < 0.005,
      "battery: an idle node charges in the morning, and the charge matches an independent integral of the solar curve",
      f"({nd.soc - soc1:.1f} Wh gained, expected {expected - soc1:.1f} Wh)")
nd = big_battery_node()                                        # busy node at night: 100 s of work costs the extra busy power
nd.queue.append({"start": 0.0, "finish": 100.0, "row": {}, "task": {}})
step_to(nd, 600)
expected = 5e5 - (nd.p_idle * 600 + (nd.p_busy - nd.p_idle) * 100) / 3600.0
check(abs(nd.soc - expected) < 1e-6, "battery: busy time drains the extra busy power",
      f"({5e5 - nd.soc:.4f} Wh used, expected {5e5 - expected:.4f} Wh)")
nd = sim4.build_nodes(cfg)[3]
nd.soc = nd.cap                                                # a full battery in the sun stays at exactly 100%
step_to(nd, 12 * 3600)
sim4.advance(cfg, nd, 12 * 3600 + 30)
check(nd.soc == nd.cap, "battery: a full battery stays at 100% and never above")

# ================================================================ one-day runs
day = {pol: sim4.run_scenario4(cfg, pool, split_of, name="t_day", policy=pol, uptime=0.60, hours=24) for pol in ("proposed", "round_robin")}
S = {p: sim4.summarize4(r) for p, r in day.items()}
res = day["proposed"]
check(all(len({r["task_id"] for r in d["rows"]}) == len(d["rows"]) and all(r["final_state"] in sim4.FINAL_STATES for r in d["rows"])
          for d in day.values()),
      "integration: one simulated day with outages runs end to end for the proposed method and round-robin, "
      "and every task has exactly one final state", {p: S[p]["tasks"] for p in S})
check(all(s["P1_on_cloud"] == 0 for s in S.values()), "privacy: zero P1 tasks reach the Cloud, for both methods")
local = [n for n in res["nodes"] if n.cap is not None]
check(all(0.0 <= n.min_soc and n.max_soc <= n.cap + 1e-9 for d in day.values() for n in d["nodes"] if n.cap is not None),
      "battery: charge stays within 0 to 100% of capacity in a full-day run",
      f"(lowest charge in the run: {min(n.min_soc / n.cap for n in local):.0%})")
check(S["proposed"]["on_cloud"] > 0 and S["proposed"]["on_fog"] > 0, "the work is spread over the Fog and the Cloud",
      f"(Edge {S['proposed']['on_edge']}, Fog {S['proposed']['on_fog']}, Cloud {S['proposed']['on_cloud']})")

# ================================================================ forced drain
nd2 = sim4.build_nodes(cfg)[3]
row = {"final_state": "COMPLETED", "response_s": 1.0}
nd2.queue = deque([{"row": row, "start": 0.0, "finish": 5.0, "arrive": 0.0}])
sim4.fail_node(nd2, 1.0)
check(row["final_state"] == "LOST_POWER" and not nd2.online and len(nd2.queue) == 0,
      "battery: when a node hits 0%, it goes offline and the tasks it holds are lost")
cfg_d = copy.deepcopy(cfg)
cfg_d["phase4"]["power"]["fog"].update({"capacity_wh": 0.5, "panel_w": 0, "init_frac": 1.0})
drain = sim4.run_scenario4(cfg_d, pool, split_of, name="t_drain", policy="round_robin", uptime=0.95, level="high", hours=2, start_hour=8)
sd = sim4.summarize4(drain)
check(sd["power_failures"] > 0 and sd["lost_power"] > 0 and sd["offline_min"] > 0,
      "battery: a forced-drain run makes nodes go offline and tasks fail",
      f"({sd['power_failures']} failures, {sd['lost_power']} tasks lost, {sd['offline_min']:.0f} offline minutes)")
off = [n for n in drain["nodes"] if n.cap is not None and not n.online]
if off:
    run_tmp = fresh_run()
    for n in run_tmp.nodes:
        if n.name == off[0].name:
            n.online = False
    ev = sim4.evaluate_x(cfg, run_tmp, run_tmp.nodes[0], make_task(1, "U2", work=1.0, entry=run_tmp.nodes[0]), 0.0)
    check(dict(ev["why"])[off[0].name] == "offline" and (ev["best"] is None or ev["best"][0].name != off[0].name),
          "battery: a node at 0% (offline) accepts no tasks")
else:
    check(False, "battery: a node at 0% (offline) accepts no tasks", "(no node was offline in the drain run)")

# ================================================================ RoD: deterministic versus probabilistic
run_x = fresh_run()
fog = run_x.nodes[3]
vals = {"prob": [], "det": []}
for backlog in (0, 2, 4, 5, 6, 8, 20):
    fog.est_until = backlog
    t_task = make_task(1, "U1", work=0.2, entry=run_x.nodes[0], size=2)
    for mode in ("prob", "det"):
        run_x.flags = dict(sim4.POLICIES["proposed"], rod=mode, battery=False, link=False)
        tr = []
        sim4.evaluate_x(cfg, run_x, run_x.nodes[0], t_task, 0.0, trace=tr)
        vals[mode].append([x["rod"] for x in tr if x["node"] == "Fog1"][0])
check(set(vals["det"]) <= {0.0, 1.0} and any(0 < v < 1 for v in vals["prob"]) and vals["prob"] == sorted(vals["prob"]),
      "RoD: the deterministic variant only gives 0 or 1, the probabilistic one grows smoothly with the backlog",
      f"(prob {[round(v, 2) for v in vals['prob']]}, det {vals['det']})")

# ================================================================ ablations change exactly one thing
base = sim4.POLICIES["proposed"]
diffs = {k: sorted(f for f in base if base[f] != v[f]) for k, v in sim4.POLICIES.items() if k.startswith("abl_")}
check(diffs == {"abl_det_rod": ["rod"], "abl_no_battery": ["battery"], "abl_no_migration": ["migration"],
                "abl_hard_trust": ["hard_all"]},
      "ablations: each one differs from the proposed method in exactly one setting", diffs)
v1 = sim4.POLICIES["v1_design"]
check(sorted(f for f in base if base[f] != v1[f]) == ["battery", "hard_all", "link", "migration", "rod"],
      "the v1 design baseline is the five-change urban-assumption baseline, kept separate from the ablations")

# ================================================================ migration: counts, triggers, at most once
mig_rows = [r for r in res["rows"] if r["migrations"]]
check(max([r["migrations"] for r in res["rows"]] + [0]) <= 1 and len(mig_rows) == sum(res["mig"].values())
      and sum(r["migrations"] for r in res["rows"]) == sum(res["mig"].values()),
      "migration: the counter increments, at most one move per task, and the logged moves equal the migrated tasks",
      f"({sum(res['mig'].values())} moves, {len(mig_rows)} migrated tasks)")
check(S["round_robin"]["migrations"] == 0, "migration: it is switched off for the methods that do not use it")

# battery trigger: a node about to run out of battery hands its waiting tasks to other nodes
run = fresh_run()
node = run.nodes[3]
tasks = queue_tasks(run, node, 5)
node.soc = 0.04 * node.cap                                      # below the battery_low_frac of 8%
heap, seq = [], [0]
sim4.scan_migrations(cfg, run, 1.0, heap, seq)
moved = [t for t in tasks if t["row"]["migrations"] == 1]
check(run.mig["battery"] == 4 and len(moved) == 4 and all(t["row"]["node"] != node.name for t in moved)
      and len(node.queue) == 1 and all(t["row"]["mig_reason"] == "battery" for t in moved),
      "migration: the battery trigger fires, moves the waiting tasks (not the running one) to other nodes",
      f"({run.mig['battery']} tasks moved off {node.name})")
# the same node state with the battery term switched off does not trigger
run = fresh_run("abl_no_battery")
node = run.nodes[3]
queue_tasks(run, node, 5)
node.soc = 0.04 * node.cap
sim4.scan_migrations(cfg, run, 1.0, [], [0])
check(run.mig["battery"] == 0, "migration: the battery trigger is off when the battery term is switched off")
# a task is moved at most once, even if the node it was moved to also gets into trouble
run = fresh_run()
node, other = run.nodes[3], run.nodes[4]
tasks = queue_tasks(run, node, 4)
node.soc = 0.04 * node.cap
for n in run.nodes:                                              # force the moved tasks onto one known node
    if n.name not in (other.name, node.name):
        n.online = False
sim4.scan_migrations(cfg, run, 1.0, [], [0])
first = run.mig["battery"]
other.soc = 0.04 * other.cap                                     # now the receiving node is low too
sim4.scan_migrations(cfg, run, 2.0, [], [0])
check(first > 0 and run.mig["battery"] == first and all(t["row"]["migrations"] <= 1 for t in tasks),
      "migration: a task that was already moved is not moved again", f"({first} moves, none repeated)")
# trust trigger
run = fresh_run()
node = run.nodes[3]
tasks = queue_tasks(run, node, 4)
node.trust, node.trust_t = 0.3, 1.0                              # below the trust threshold, no drift yet
sim4.scan_migrations(cfg, run, 1.0, [], [0])
check(run.mig["unsafe"] == 3 and all(t["row"]["mig_reason"] == "unsafe" for t in tasks[1:]),
      "migration: the trust trigger fires and moves the waiting tasks off an untrusted node", f"({run.mig['unsafe']} tasks)")
# link trigger
run = fresh_run(link=p3.Link([[0, 100]]))
cloud = run.nodes[6]
tasks = []
for i in range(3):
    task = make_task(i + 1, work=1.0, entry=run.nodes[0])
    sim4.place(cfg, run, task, cloud, 0.0, None, False, 0)       # in flight to the Cloud
    tasks.append(task)
sim4.scan_migrations(cfg, run, 0.05, [], [0])
check(run.mig["link"] == 3 and all(t["row"]["node"] != cloud.name for t in tasks),
      "migration: a link drop moves the tasks waiting at the Cloud to local nodes", f"({run.mig['link']} tasks)")
# integration: in the full day with outages the link trigger fired
check(S["proposed"]["mig_link"] > 0, "migration: link drops moved tasks in the full-day run too", f"({S['proposed']['mig_link']} tasks)")

# ================================================================ stranded Cloud tasks
strand = sim4.run_scenario4(cfg, pool, split_of, name="t_strand", policy="v1_design", link=p3.Link([[1800, 3600]]), hours=2, start_hour=12)
late_cloud = [r for r in strand["rows"] if r["tier"] == "cloud" and r["final_state"] == "COMPLETED_LATE"]
check(len(late_cloud) > 0 and max(float(r["response_s"]) for r in late_cloud) > 60,
      "stranded tasks: Cloud tasks in flight when the link drops finish late if nothing moves them",
      f"({len(late_cloud)} late Cloud tasks, worst {max([float(r['response_s']) for r in late_cloud] + [0]):.0f} s)")

# ================================================================ warm-up, seeds, load levels, utilisation per tier
short = {u: sim4.run_scenario4(cfg, pool, split_of, name="t_short", policy="proposed", uptime=u, hours=6, start_hour=12) for u in (0.95, 0.80, 0.60)}
sh = {u: sim4.summarize4(r) for u, r in short.items()}
shares = [sh[u]["on_cloud"] / max(1, sh[u]["on_edge"] + sh[u]["on_fog"] + sh[u]["on_cloud"]) for u in (0.95, 0.80, 0.60)]
check(shares[0] > shares[1] > shares[2], "link: the Cloud-bound task share drops as uptime drops",
      f"(Cloud share {shares[0]:.1%} at 95%, {shares[1]:.1%} at 80%, {shares[2]:.1%} at 60%)")
w = sim4.run_scenario4(cfg, pool, split_of, name="t_warm", policy="proposed", uptime=0.80, hours=3, start_hour=12, warm_s=3600.0)
sw_ = sim4.summarize4(w)
check(sw_["tasks"] == sum(1 for r in w["rows"] if r["arrival_s"] >= 3600.0) and sw_["tasks"] < len(w["rows"]),
      "warm-up: tasks that arrive during the warm-up hour are left out of the results",
      f"({len(w['rows'])} tasks simulated, {sw_['tasks']} measured)")
cfg_a, cfg_b = dict(cfg, seed=11), dict(cfg, seed=12)
ra = sim4.run_scenario4(cfg_a, pool, split_of, name="t_seed", policy="proposed", uptime=0.80, hours=3, start_hour=12)
rb = sim4.run_scenario4(cfg_b, pool, split_of, name="t_seed", policy="proposed", uptime=0.80, hours=3, start_hour=12)
ra2 = sim4.run_scenario4(cfg_a, pool, split_of, name="t_seed", policy="proposed", uptime=0.80, hours=3, start_hour=12)
check(ra["rows"] == ra2["rows"] and [r["arrival_s"] for r in ra["rows"][:50]] != [r["arrival_s"] for r in rb["rows"][:50]]
      and ra["link"].states != rb["link"].states,
      "seeds: the same seed repeats exactly, and a different seed gives a different workload and link")
lv = {}
for level in ("medium", "high", "stress"):
    r = sim4.run_scenario4(cfg, pool, split_of, name="t_level", policy="proposed", uptime=0.60, level=level, hours=4, start_hour=10)
    lv[level] = sim4.summarize4(r)
check(lv["medium"]["util_fog"] < lv["high"]["util_fog"] < lv["stress"]["util_fog"]
      and all(lv[k]["util_fog_outage"] != "" and lv[k]["util_edge"] != "" and lv[k]["util_cloud"] != "" for k in lv)
      and lv["stress"]["util_fog_outage"] > lv["medium"]["util_fog_outage"] * 1.5,
      "load levels: the high and stress levels put much more load on the Fog, and utilisation is reported per tier",
      {k: (lv[k]["util_edge"], lv[k]["util_fog"], lv[k]["util_cloud"], lv[k]["util_fog_outage"]) for k in lv})
check(sh[0.60]["util_fog_outage"] > sh[0.60]["util_fog"], "utilisation: the Fog is busier during outages than on average",
      f"(outage {sh[0.60]['util_fog_outage']:.2f}, average {sh[0.60]['util_fog']:.2f})")

# ================================================================ Hedgi profiles, placeholders, mean and standard error
check("PLACEHOLDER" in cfg["speeds_status"] or "Hedgi" in cfg["speeds_status"], "speeds: the status of the node speeds is stated",
      f"({cfg['speeds_status']})")
tmp = os.path.join(sim4.BASE, "data", "tmp_profiles_cfg.json")
c2 = json.load(open(os.path.join(sim4.BASE, "config.json")))
c2["phase4"]["device_profiles"] = {"source": "test source", "edge": {"device": "E", "mips": 1000},
                                   "fog": {"device": "F", "mips": 4000}, "cloud": {"device": "C", "mips": 50000}}
os.makedirs(os.path.dirname(tmp), exist_ok=True)
json.dump(c2, open(tmp, "w"))
cp = sim4.load_cfg4(tmp)
os.remove(tmp)
check(cp["speed_work_units_per_s"] == {"edge": 1.0, "fog": 4.0, "cloud": 50.0} and "Hedgi device profiles: test source" in cp["speeds_status"],
      "speeds: entering the device profiles sets the node speeds (relative to the Edge) and the status")
mu, se = sim4.mean_se([1, 2, 3, 4])
check(abs(mu - 2.5) < 1e-9 and abs(se - statistics.stdev([1, 2, 3, 4]) / 2) < 1e-9 and sim4.mean_se([5]) == (5.0, ""),
      "mean and standard error over seeds are calculated correctly", f"(mean {mu}, SE {se:.4f})")

print("\nSummary:", sum(results), "of", len(results), "checks passed")
