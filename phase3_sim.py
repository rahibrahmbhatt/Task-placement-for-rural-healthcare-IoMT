import copy
import csv
import heapq
import math
import os
import random
from collections import Counter

import phase2_tasks as p2

BASE = os.path.dirname(os.path.abspath(__file__))
FINAL_STATES = ("COMPLETED", "COMPLETED_LATE", "WRONG_RESULT", "DENIED_AUTH", "DENIED_RBAC", "UNPLACED")


def cdf(z):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ------------------------------------------------------------------ world
class Node:
    def __init__(self, name, tier, speed, trust0):
        self.name, self.tier, self.speed = name, tier, speed
        self.trust = trust0          # EWMA trust
        self.trust_t = 0.0           # time of the last trust update (for drift)
        self.busy_until = 0.0        # one task at a time (first decided, first served)
        self.busy_time = 0.0
        self.n_tasks = 0
        self.wrong_results = 0
        self.rules = None            # Edge nodes keep a saved copy of the access rules
        self.rules_version = None


def build_nodes(cfg):
    sp = cfg["speed_work_units_per_s"]
    t0 = cfg["phase3"]["trust"]["init"]
    nodes = ([Node(f"Edge{i + 1}", "edge", sp["edge"], t0) for i in range(cfg["edge_nodes"])]
             + [Node(f"Fog{i + 1}", "fog", sp["fog"], t0) for i in range(cfg["fog_nodes"])]
             + [Node(f"Cloud{i + 1}", "cloud", sp["cloud"], t0) for i in range(cfg["cloud_nodes"])])
    ar = cfg["phase3"]["access_rules"]
    for n in nodes:
        if n.tier == "edge":            # saved copy of the rules: works with the link down
            n.rules = {role: set(types) for role, types in ar["roles"].items()}
            n.rules_version = ar["version"]
    return nodes


class Link:
    """Link between the Fog and the Cloud: UP except inside the 'down' intervals (seconds)."""
    def __init__(self, down):
        self.down = [tuple(d) for d in down]

    def up(self, t):
        return not any(a <= t < b for a, b in self.down)


# ---------------------------------------------------------- paths and delays
def hops_for(entry, node):
    if node is entry:
        return []
    if node.tier == "edge":
        return ["edge_fog", "edge_fog"]
    if node.tier == "fog":
        return ["edge_fog"]
    return ["edge_fog", "fog_cloud"]


def hop_stats(cfg, hops, size_kb):
    ld, bw = cfg["link_delay_s"], cfg["phase3"]["bandwidth_kb_per_s"]
    mean = var = 0.0
    for h in hops:
        lo, hi = ld[h]
        mean += (lo + hi) / 2.0 + size_kb / bw[h]
        var += (hi - lo) ** 2 / 12.0
    return mean, math.sqrt(var)


def hop_sample(cfg, rng, hops, size_kb):
    ld, bw = cfg["link_delay_s"], cfg["phase3"]["bandwidth_kb_per_s"]
    return sum(rng.uniform(*ld[h]) + size_kb / bw[h] for h in hops)


# ----------------------------------------------------------- the two estimates
def analytic_rod(cfg, now, task, node, entry):
    """Analytic risk of delay: probability that the task misses its deadline on this node.
       T_est = path delay + queue wait + work / speed;  sigma = kappa*(wait + service) + path jitter + sigma_min
       RoD = 1 - Phi((time left - T_est) / sigma).  Once the deadline has passed, RoD = 1 for every node."""
    r = cfg["phase3"]["rod"]
    d_mean, d_sd = hop_stats(cfg, hops_for(entry, node), task["size_kb"])
    wait = max(0.0, node.busy_until - (now + d_mean))
    service = task["work_units"] / node.speed
    t_est = d_mean + wait + service
    sigma = r["kappa"] * (wait + service) + d_sd + r["sigma_min_s"]
    left = task["deadline_s"] - (now - task["t_arr"])
    return 1.0 - cdf((left - t_est) / sigma), wait


def ewma_update(trust, ok, alpha):
    """EWMA trust: T(t+1) = alpha * o(t) + (1 - alpha) * T(t)."""
    return alpha * ok + (1.0 - alpha) * trust


def current_trust(node, t, tau, target):
    """A node with no recent observations drifts toward full trust (benefit of the doubt), so that being
       unused is not penalised and a penalised node gets re-tested after a while:
       T(t) = target + (T_last - target) * exp(-(t - t_last) / tau)."""
    if tau and t > node.trust_t:
        node.trust = target + (node.trust - target) * math.exp(-(t - node.trust_t) / tau)
        node.trust_t = t
    return node.trust


# -------------------------------------------------------- workload and requests
def window_tasks(cfg, pool, split_of, split, level, start_hour, hours):
    """Phase 2 workload for the time window [start_hour, start_hour + hours), re-based to t = 0."""
    cfg2 = copy.deepcopy(cfg)
    wl = cfg2["phase2"]["workload"]
    wl["hours"] = start_hour + hours
    wl["levels"].update(cfg["phase3"].get("extra_levels", {}))
    t0 = start_hour * 3600.0
    for t in p2.iter_workload(cfg2, pool, split_of, split, level):
        if t["arrival_s"] < t0:
            continue
        t["arrival_s"] = round(t["arrival_s"] - t0, 3)
        yield t


def draw_requester(cfg, task):
    """Who sent the request, and is its identity valid? Depends only on the task, never on the link."""
    p3 = cfg["phase3"]
    r = random.Random(f"{cfg['seed']}-req-{task['task_id']}")
    ident_ok = r.random() >= p3["auth_fail_share"]
    roles = list(p3["requester_mix"].keys())
    role = r.choices(roles, weights=[p3["requester_mix"][k] for k in roles])[0]
    return role, ident_ok


def authorize(edge, role, ident_ok, ttype):
    """Steps 2 and 3: authenticate, then RBAC check against the Edge's saved rules."""
    if not ident_ok:
        return "DENIED_AUTH"
    if ttype not in edge.rules.get(role, ()):
        return "DENIED_RBAC"
    return "OK"


# --------------------------------------------------------------- the placement
def evaluate(cfg, nodes, entry, task, t, link, rng_tie, trace=None, excl=None):
    """Steps 5 to 7. Returns {'best': (node, rod) or None, 'fallback': (node, rod) or None, 'why': [...]}.
       'best' passes every filter. 'fallback' is the least risky node that passes the HARD rules
       (privacy, link, trust) but fails only the risk filter. Ties are broken by least load, then at random."""
    p3 = cfg["phase3"]
    need = p3["required_on_time_prob"][task["urgency"]]
    tiers = p3["privacy_allowed_tiers"][task["privacy"]]
    w, tau, prior = p3["score_weights"], p3["trust"]["drift_tau_s"], p3["trust"]["drift_to"]
    max_speed = max(n.speed for n in nodes)
    cands, risky, why = [], [], []
    for n in nodes:
        tr = current_trust(n, t, tau, prior)
        rod, wait = analytic_rod(cfg, t, task, n, entry)
        if n.tier not in tiers:
            reason = "privacy"
        elif n.tier == "cloud" and not link.up(t):
            reason = "link_down"
        elif tr < p3["trust"]["threshold"]:
            reason = "untrusted"
        elif rod > 1.0 - need:
            reason = "too_risky"
        else:
            reason = ""
        score = (w["trust"] * tr + w["speed"] * n.speed / max_speed
                 + w["load"] * (1.0 - min(1.0, wait / task["deadline_s"])) + w["deadline"] * (1.0 - rod))
        why.append((n.name, reason or "ok"))
        if excl is not None and reason:
            excl[reason] += 1
        if trace is not None:
            trace.append({"task_id": task["task_id"], "urgency": task["urgency"], "privacy": task["privacy"],
                          "node": n.name, "tier": n.tier, "excluded_by": reason or "-", "trust": round(tr, 3),
                          "rod": round(rod, 4), "wait_s": round(wait, 3), "score": round(score, 4), "chosen": ""})
        if reason == "":
            cands.append((score, wait, n, rod))
        elif reason == "too_risky":
            risky.append((rod, wait, n))
    best = fallback = None
    if cands:
        top = max(c[0] for c in cands)
        tied = [c for c in cands if c[0] >= top - 1e-9]
        if len(tied) > 1:
            low = min(c[1] for c in tied)
            tied = [c for c in tied if c[1] <= low + 1e-9]
        pick = tied[0] if len(tied) == 1 else rng_tie.choice(tied)
        best = (pick[2], pick[3])
    elif risky:
        low = min(r[0] for r in risky)
        tied = [r for r in risky if r[0] <= low + 1e-9]
        pick = tied[0] if len(tied) == 1 else rng_tie.choice(tied)
        fallback = (pick[2], pick[0])
    return {"best": best, "fallback": fallback, "why": why}


def choose_baseline(policy, cfg, nodes, entry, task, t, link, rng_tie):
    """Two simple methods. Both respect the privacy rule and cannot use the Cloud when the link is down,
       but ignore trust, load and risk."""
    tiers = cfg["phase3"]["privacy_allowed_tiers"][task["privacy"]]
    ok = [n for n in nodes if n.tier in tiers and (n.tier != "cloud" or link.up(t))]
    if policy == "nearest":                     # smallest path delay from the entry Edge
        d = {n.name: hop_stats(cfg, hops_for(entry, n), task["size_kb"])[0] for n in ok}
        low = min(d.values())
        return [n for n in ok if d[n.name] <= low + 1e-12][0]
    top = max(n.speed for n in ok)              # "fastest": highest speed, ties at random
    return rng_tie.choice([n for n in ok if n.speed >= top - 1e-12])


def run_scenario(cfg, pool, split_of, name, level, start_hour, hours, down=(), policy="proposed",
                 compromised=(), p_wrong=0.0, trace_limit=0, trace_from_s=0.0):
    p3 = cfg["phase3"]
    nodes = build_nodes(cfg)
    edges = [n for n in nodes if n.tier == "edge"]
    link = Link(down)
    seed = cfg["seed"]
    rng_tie = random.Random(f"{seed}-tie-{name}-{policy}")
    rng_obs = random.Random(f"{seed}-obs-{name}-{policy}")
    alpha, tau, prior = p3["trust"]["alpha"], p3["trust"]["drift_tau_s"], p3["trust"]["drift_to"]
    fb_urg = set(p3["fallback_urgencies"])
    gen = window_tasks(cfg, pool, split_of, p3["split"], level, start_hour, hours)
    heap, seq, rows, trace, excl, n_traced = [], 0, [], [], Counter(), 0
    nxt = next(gen, None)

    while nxt is not None or heap:
        if heap and (nxt is None or heap[0][0] <= nxt["arrival_s"]):
            t, _, kind, payload = heapq.heappop(heap)
            if kind == "obs":                                   # trust is updated when a task finishes
                node, ok = payload
                node.trust = ewma_update(current_trust(node, t, tau, prior), ok, alpha)
                node.trust_t = max(node.trust_t, t)
                continue
            task, attempt = payload                             # a retry of a waiting task
        else:
            task, attempt = nxt, 0
            nxt = next(gen, None)
            task["t_arr"] = task["arrival_s"]
            task["rng"] = random.Random(f"{seed}-net-{task['task_id']}")   # same delays for every policy
            entry = edges[(int(task["sim_patient"][2:]) - 1) % len(edges)]
            task["entry"] = entry
            role, ident_ok = draw_requester(cfg, task)
            task["role"] = role
            t = task["t_arr"] + task["rng"].uniform(*cfg["link_delay_s"]["sensor_edge"]) \
                + task["size_kb"] / p3["bandwidth_kb_per_s"]["sensor_edge"]
            task["auth"] = authorize(entry, role, ident_ok, task["task_type"])
            t += p3["auth_time_s"]
            if task["auth"] != "OK":                            # denied: logged, stops at the Edge
                rows.append(make_row(task, None, None, task["auth"], 0))
                continue
        entry = task["entry"]
        node = rod = None
        fallback = False
        why = []
        if policy == "proposed":
            want = trace if (trace_limit and n_traced < trace_limit and attempt == 0
                             and task["t_arr"] >= trace_from_s) else None
            ev = evaluate(cfg, nodes, entry, task, t, link, rng_tie, want, excl if attempt == 0 else None)
            why = ev["why"]
            if ev["best"]:
                node, rod = ev["best"]
            elif ev["fallback"] and task["urgency"] in fb_urg:
                node, rod = ev["fallback"]
                fallback = True
            if want is not None:
                n_traced += 1
                for tr in trace[-len(nodes):]:
                    if node is not None and tr["node"] == node.name:
                        tr["chosen"] = "FALLBACK" if fallback else "YES"
        else:
            node = choose_baseline(policy, cfg, nodes, entry, task, t, link, rng_tie)
        if node is None:                                        # nothing qualifies: wait and retry
            if t - task["t_arr"] >= p3["max_wait_s"]:
                rows.append(make_row(task, None, None, "UNPLACED", attempt,
                                     why=";".join(f"{a}:{b}" for a, b in why)))
            else:
                seq += 1
                heapq.heappush(heap, (t + p3["retry_s"], seq, "retry", (task, attempt + 1)))
            continue
        arrive = t + hop_sample(cfg, task["rng"], hops_for(entry, node), task["size_kb"])
        start = max(arrive, node.busy_until)
        service = task["work_units"] / node.speed
        finish = start + service
        node.busy_until, node.busy_time, node.n_tasks = finish, node.busy_time + service, node.n_tasks + 1
        response = finish - task["t_arr"]
        ok = 1
        if node.name in compromised and rng_obs.random() < p_wrong:
            ok = 0
            node.wrong_results += 1
        if ok == 0:
            state = "WRONG_RESULT"
        else:
            state = "COMPLETED" if response <= task["deadline_s"] else "COMPLETED_LATE"
        rows.append(make_row(task, node, response, state, attempt,
                             rod=rod if policy == "proposed" else None, fallback=fallback))
        seq += 1
        heapq.heappush(heap, (finish, seq, "obs", (node, ok)))
    return {"rows": rows, "nodes": nodes, "trace": trace, "hours": hours, "name": name, "level": level,
            "policy": policy, "excl": excl}


def make_row(task, node, response, state, attempts, rod=None, fallback=False, why=""):
    return {"task_id": task["task_id"], "arrival_s": task["t_arr"], "sim_patient": task["sim_patient"],
            "entry_edge": task["entry"].name, "urgency": task["urgency"], "privacy": task["privacy"],
            "task_type": task["task_type"], "requester": task["role"], "auth": task["auth"],
            "node": node.name if node else "", "tier": node.tier if node else "",
            "trust_at_placement": round(node.trust, 3) if node else "",
            "pred_rod": round(rod, 4) if rod is not None else "",
            "fallback": "yes" if fallback else "",
            "response_s": round(response, 3) if response is not None else "",
            "deadline_s": task["deadline_s"], "final_state": state, "attempts": attempts, "why": why}


# ------------------------------------------------------------------ summaries
LOG_COLS = ["task_id", "arrival_s", "sim_patient", "entry_edge", "urgency", "privacy", "task_type",
            "requester", "auth", "node", "tier", "trust_at_placement", "pred_rod", "fallback",
            "response_s", "deadline_s", "final_state", "attempts", "why"]
TRACE_COLS = ["task_id", "urgency", "privacy", "node", "tier", "excluded_by", "trust", "rod",
              "wait_s", "score", "chosen"]


def jain(xs):
    """Jain's fairness index: (sum x)^2 / (n * sum x^2); 1 = perfectly balanced, 1/n = one node does everything."""
    s, q = sum(xs), sum(x * x for x in xs)
    return round(s * s / (len(xs) * q), 3) if q > 0 else 1.0


def summarize(res):
    rows, nodes = res["rows"], res["nodes"]
    c = Counter(r["final_state"] for r in rows)
    placed = [r for r in rows if r["node"]]
    tiers = Counter(r["tier"] for r in placed)
    resp = [float(r["response_s"]) for r in placed]
    out = {"scenario": res["name"], "policy": res["policy"], "level": res["level"], "tasks": len(rows),
           "denied_auth": c["DENIED_AUTH"], "denied_rbac": c["DENIED_RBAC"], "on_time": c["COMPLETED"],
           "late": c["COMPLETED_LATE"], "wrong_result": c["WRONG_RESULT"], "unplaced": c["UNPLACED"],
           "fallback": sum(1 for r in placed if r["fallback"]),
           "on_edge": tiers["edge"], "on_fog": tiers["fog"], "on_cloud": tiers["cloud"],
           "P1_on_cloud": sum(1 for r in placed if r["privacy"] == "P1" and r["tier"] == "cloud"),
           "mean_response_s": round(sum(resp) / len(resp), 3) if resp else 0}
    for u in ("U1", "U2", "U3"):
        allowed = [r for r in rows if r["urgency"] == u and r["auth"] == "OK"]
        missed = sum(1 for r in allowed if r["final_state"] in ("COMPLETED_LATE", "UNPLACED"))
        out[f"{u}_tasks"], out[f"{u}_missed"] = len(allowed), missed
        out[f"{u}_miss_rate"] = round(missed / len(allowed), 4) if allowed else 0
    dur = res["hours"] * 3600.0
    util = {n.name: n.busy_time / dur for n in nodes}
    local = [util[n.name] for n in nodes if n.tier != "cloud"]
    fogs = [util[n.name] for n in nodes if n.tier == "fog"]
    out["jain_local"], out["jain_fog"] = jain(local), jain(fogs)
    for n in nodes:
        out[f"util_{n.name}"] = round(util[n.name], 3)
    for r_ in ("privacy", "link_down", "untrusted", "too_risky"):
        out[f"excl_{r_}"] = res["excl"][r_]
    return out


BINS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0000001)


def calibration(res):
    """Predicted delay risk (of the chosen node, at decision time) versus the late rate actually observed."""
    pts = [(float(r["pred_rod"]), 1 if r["final_state"] == "COMPLETED_LATE" else 0)
           for r in res["rows"] if r["pred_rod"] != "" and r["final_state"] in ("COMPLETED", "COMPLETED_LATE")]
    out, n_all, ece = [], len(pts), 0.0
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = [p for p in pts if lo <= p[0] < hi]
        if not b:
            continue
        mp, ob = sum(p[0] for p in b) / len(b), sum(p[1] for p in b) / len(b)
        ece += len(b) / n_all * abs(mp - ob)
        out.append({"scenario": res["name"], "pred_bin": f"{lo:.2f}-{min(hi, 1.0):.2f}", "tasks": len(b),
                    "mean_predicted_risk": round(mp, 4), "observed_late_rate": round(ob, 4),
                    "gap": round(mp - ob, 4)})
    brier = sum((p - o) ** 2 for p, o in pts) / n_all if n_all else 0.0
    return out, {"scenario": res["name"], "tasks": n_all,
                 "mean_predicted_risk": round(sum(p for p, _ in pts) / n_all, 4) if n_all else 0,
                 "observed_late_rate": round(sum(o for _, o in pts) / n_all, 4) if n_all else 0,
                 "brier": round(brier, 5), "ece": round(ece, 5)}


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r.get(c, "") for c in cols} for r in rows])


def prepare(cfg):
    pool, stats = p2.build_pool(cfg)
    u1 = Counter(x["patient"] for x in pool if x["urgency"] == "U1")
    split_of = p2.split_patients(cfg, list(stats.keys()), u1)
    return pool, split_of


def run_all(cfg, out_dir):
    p3 = cfg["phase3"]
    pool, split_of = prepare(cfg)
    summaries, cal_rows, cal_tot, un_rows = [], [], [], []
    for sc in p3["scenarios"]:
        for pol in p3["policies"]:
            tl = p3["trace_tasks"] if (pol == "proposed" and sc["name"] == p3["trace_scenario"]) else 0
            res = run_scenario(cfg, pool, split_of, sc["name"], sc["level"], sc["start_hour"], sc["hours"],
                               down=sc["down"], policy=pol, trace_limit=tl, trace_from_s=p3["trace_from_s"])
            if pol == "proposed" or p3["write_baseline_logs"]:
                write_csv(os.path.join(out_dir, f"phase3_{sc['name']}_{pol}_log.csv"), LOG_COLS, res["rows"])
            if res["trace"]:
                write_csv(os.path.join(out_dir, "phase3_decision_trace.csv"), TRACE_COLS, res["trace"])
            summaries.append(summarize(res))
            if pol == "proposed":
                cr, ct = calibration(res)
                cal_rows += cr
                cal_tot.append(ct)
                un_rows += [r for r in res["rows"] if r["final_state"] == "UNPLACED"]
    write_csv(os.path.join(out_dir, "phase3_summary.csv"), list(summaries[0].keys()), summaries)
    write_csv(os.path.join(out_dir, "phase3_calibration.csv"),
              ["scenario", "pred_bin", "tasks", "mean_predicted_risk", "observed_late_rate", "gap"], cal_rows)
    write_csv(os.path.join(out_dir, "phase3_calibration_totals.csv"),
              ["scenario", "tasks", "mean_predicted_risk", "observed_late_rate", "brier", "ece"], cal_tot)
    if un_rows:
        write_csv(os.path.join(out_dir, "phase3_unplaced_tasks.csv"), LOG_COLS, un_rows)
    return summaries, cal_rows, cal_tot


if __name__ == "__main__":
    cfg = p2.load_cfg()
    out = os.path.join(BASE, cfg["phase2"]["data_dir"], "phase3")
    print("NOTE:", cfg.get("speeds_status", ""))
    summaries, cal_rows, cal_tot = run_all(cfg, out)
    for sc in cfg["phase3"]["scenarios"]:
        print(f"\n=== {sc['name']} (level {sc['level']}, {sc['hours']} h, link down {sc['down'] or 'never'}) ===")
        print("policy     tasks  denied  late  wrong  unplaced  fallback  U1 miss   U2 miss   U3 miss   "
              "mean resp  Jain(6 local)  Jain(Fog)  Edge/Fog/Cloud tasks")
        for s in [x for x in summaries if x["scenario"] == sc["name"]]:
            print(f"{s['policy']:<9} {s['tasks']:>6} {s['denied_auth'] + s['denied_rbac']:>7} {s['late']:>5} "
                  f"{s['wrong_result']:>6} {s['unplaced']:>8} {s['fallback']:>9}  {s['U1_miss_rate']:>7.1%}  "
                  f"{s['U2_miss_rate']:>7.1%}  {s['U3_miss_rate']:>7.1%}  {s['mean_response_s']:>9.2f}  "
                  f"{s['jain_local']:>13}  {s['jain_fog']:>9}  {s['on_edge']}/{s['on_fog']}/{s['on_cloud']}")
        p = [x for x in summaries if x["scenario"] == sc["name"] and x["policy"] == "proposed"][0]
        print("proposed: utilisation", {k[5:]: v for k, v in p.items() if k.startswith("util_")},
              "| nodes excluded by: privacy", p["excl_privacy"], ", link_down", p["excl_link_down"],
              ", untrusted", p["excl_untrusted"], ", too_risky", p["excl_too_risky"])
    print("\nPREDICTED RISK vs OBSERVED LATE RATE (proposed method)")
    for t in cal_tot:
        print(f"{t['scenario']}: {t['tasks']} tasks, mean predicted {t['mean_predicted_risk']}, "
              f"observed late {t['observed_late_rate']}, Brier {t['brier']}, ECE {t['ece']}")
    for r in cal_rows:
        print(f"   {r['scenario']:<14} predicted {r['pred_bin']:<10} n={r['tasks']:<7} mean pred {r['mean_predicted_risk']:<7} "
              f"observed {r['observed_late_rate']}")
    print("\nFiles written to:", out)
