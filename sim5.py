import copy
import csv
import heapq
import itertools
import math
import os
import random
import statistics
import sys
from collections import Counter, deque

import phase2_tasks as p2
import phase3_sim as p3
from models import LinkModel, solar_w

BASE = os.path.dirname(os.path.abspath(__file__))
FINAL_STATES = ("COMPLETED", "COMPLETED_LATE", "LOST_POWER", "DENIED_AUTH", "DENIED_RBAC", "UNPLACED")

_PROPOSED = {"mode": "score", "rod": "prob", "battery": True, "link": True, "migration": True, "hard_all": False}
POLICIES = {
    "proposed": dict(_PROPOSED),
    # one-change ablations of the proposed method
    "abl_det_rod": dict(_PROPOSED, rod="det"),                 # tests C1: deterministic instead of probabilistic RoD
    "abl_no_battery": dict(_PROPOSED, battery=False),          # no battery term (RoD, reserve, score, battery trigger)
    "abl_no_migration": dict(_PROPOSED, migration=False),      # no migration
    "abl_hard_trust": dict(_PROPOSED, hard_all=True),          # tests C2: hard trust threshold for all tasks
    "abl_no_link": dict(_PROPOSED, link=False),                # no link term in the RoD (isolates the link part of C1)
    # baselines
    "v1_design": {"mode": "score", "rod": "det", "battery": False, "link": False, "migration": False, "hard_all": True},
    "round_robin": {"mode": "rr", "rod": None, "battery": False, "link": False, "migration": False, "hard_all": False},
    # latency-greedy: the allowed node with the earliest estimated completion time; no trust, no battery,
    # no link term, no migration (a deterministic RoD: it only asks "which node finishes first?")
    "latency_greedy": {"mode": "greedy", "rod": "det", "battery": False, "link": False, "migration": False, "hard_all": False},
}
PRIO = {"U1": 0, "U2": 1, "U3": 2}        # priority queues: a smaller number is served first
QUEUES = ("fcfs", "priority")


def load_cfg4(path=None):
    """Config, with the node speeds taken from the Hedgi device profiles when they have been entered."""
    cfg = p2.load_cfg(path)
    prof = cfg["phase4"].get("device_profiles", {})
    if prof and all(prof.get(t, {}).get("mips") for t in ("edge", "fog", "cloud")):
        base = prof["edge"]["mips"]
        cfg["speed_work_units_per_s"] = {t: prof[t]["mips"] / base for t in ("edge", "fog", "cloud")}
        cfg["speeds_status"] = "Hedgi device profiles: " + (prof.get("source") or "source not stated")
    else:
        cfg["speeds_status"] = "PLACEHOLDER speeds (Hedgi device profiles not entered)"
    return cfg


# ------------------------------------------------------------------ rows
ROW_KEYS = ("task_id", "arrival_s", "sim_patient", "entry_edge", "urgency", "privacy", "task_type", "requester",
            "auth", "node", "tier", "pred_rod", "fallback", "response_s", "deadline_s", "final_state", "attempts",
            "migrations", "mig_reason", "why", "t_place", "pred_wait_s", "queue_wait_s", "service_s", "stranded", "ahead_u3")


class TaskRow:
    """One row per task. Slots keep memory small, and it behaves like a dict for reading and writing."""
    __slots__ = ROW_KEYS

    def __init__(self, task):
        self.task_id, self.arrival_s, self.sim_patient = task["task_id"], task["t_arr"], task["sim_patient"]
        self.entry_edge, self.urgency, self.privacy = task["entry"].name, task["urgency"], task["privacy"]
        self.task_type, self.requester, self.auth = task["task_type"], task["role"], task["auth"]
        self.node = self.tier = self.pred_rod = self.fallback = self.response_s = ""
        self.deadline_s, self.final_state, self.attempts, self.migrations = task["deadline_s"], "", 0, 0
        self.mig_reason = self.why = ""
        self.t_place = self.pred_wait_s = self.queue_wait_s = self.service_s = self.stranded = self.ahead_u3 = ""

    def __getitem__(self, k):
        return getattr(self, k)

    def __setitem__(self, k, v):
        setattr(self, k, v)

    def get(self, k, default=""):
        return getattr(self, k, default)

    def __eq__(self, o):
        return all(getattr(self, k) == getattr(o, k) for k in ROW_KEYS)


# ------------------------------------------------------------------ nodes
class NodeX:
    def __init__(self, name, tier, speed, trust0, pw):
        self.name, self.tier, self.speed = name, tier, speed
        self.trust, self.trust_t = trust0, 0.0
        self.queue = deque()             # scheduled entries in order: running first, then waiting
        self.busy_until, self.busy_time, self.busy_down, self.n_tasks = 0.0, 0.0, 0.0, 0
        self.est_until = 0.0             # the scheduler's view of when the queue ends (from estimates)
        self.online, self.last_t = True, 0.0
        self.rules = self.rules_version = None
        self.cap = pw["capacity_wh"] if pw else None            # the Cloud has no battery
        self.soc = pw["capacity_wh"] * pw["init_frac"] if pw else None
        self.p_idle = pw["p_idle_w"] if pw else 0.0
        self.p_busy = pw["p_busy_w"] if pw else 0.0
        self.panel_w = pw["panel_w"] if pw else 0.0
        self.min_soc = self.max_soc = self.soc
        self.failures, self.offline_s = 0, 0.0


def build_nodes(cfg):
    sp, pw, t0 = cfg["speed_work_units_per_s"], cfg["phase4"]["power"], cfg["phase3"]["trust"]["init"]
    nodes = []
    for tier, count, key in (("edge", cfg["edge_nodes"], "edge"), ("fog", cfg["fog_nodes"], "fog"),
                             ("cloud", cfg["cloud_nodes"], None)):
        for i in range(count):
            nodes.append(NodeX(f"{tier.capitalize()}{i + 1}", tier, sp[tier], t0, pw[key] if key else None))
    ar = cfg["phase3"]["access_rules"]
    for n in nodes:
        if n.tier == "edge":
            n.rules = {role: set(types) for role, types in ar["roles"].items()}
            n.rules_version = ar["version"]
    return nodes


class Run:
    def __init__(self, cfg, name, policy, flags, link):
        self.cfg, self.name, self.policy, self.flags, self.link = cfg, name, policy, flags, link
        self.nodes = build_nodes(cfg)
        self.rows, self.ts, self.mig = [], [], Counter()
        self.drops, self.up_s, self.prev_up, self.rr = 0, 0.0, True, 0
        self.excl = Counter()
        self.down_s = 0.0                 # seconds the link has been down so far
        self.snap = None                  # state at the end of the warm-up
        self.hp = {}
        self.rng_tie = random.Random(0)
        self.queue = "fcfs"               # queue discipline on every node: "fcfs" or "priority"
        self.strand = Counter()           # Cloud tasks caught by a link drop: in service / in transit or waiting
        self.diag = Counter()             # check (a): probabilistic versus deterministic RoD on the same decision
        self.warm_s = 0.0

    def link_rate(self):
        pr = self.cfg["phase4"]["link_prior"]
        return (self.drops + pr["drops"]) / (self.up_s + pr["up_s"])

    def hop_params(self, entry, node, size_kb):
        """Mean and spread of the delay on the path entry -> node, for a task of this size."""
        key = (entry.name, node.name)
        if key not in self.hp:
            ld, bw = self.cfg["link_delay_s"], self.cfg["phase3"]["bandwidth_kb_per_s"]
            a = b = var = 0.0
            for h in p3.hops_for(entry, node):
                lo, hi = ld[h]
                a, b, var = a + (lo + hi) / 2.0, b + 1.0 / bw[h], var + (hi - lo) ** 2 / 12.0
            self.hp[key] = (a, b, math.sqrt(var))
        a, b, sd = self.hp[key]
        return a + size_kb * b, sd


# ------------------------------------------------------------- power model
def solar_now(cfg, t, panel_w):
    so = cfg["phase4"]["solar"]
    return solar_w(t, cfg["phase4"]["run"]["start_hour"], so["sunrise_h"], so["sunset_h"], panel_w)


def advance(cfg, node, t):
    """Advance a node's energy and busy time from its last update to t."""
    if t <= node.last_t:
        return
    t0, dt, busy = node.last_t, t - node.last_t, 0.0
    if node.online:
        for e in node.queue:
            if e["start"] >= t:
                break
            lo, hi = max(e["start"], t0), min(e["finish"], t)
            if hi > lo:
                busy += hi - lo
    node.busy_time += busy
    if node.cap is not None:
        use = (node.p_idle * dt + (node.p_busy - node.p_idle) * busy) / 3600.0 if node.online else 0.0
        gain = cfg["phase4"]["solar"]["eta"] * solar_now(cfg, (t0 + t) / 2.0, node.panel_w) * dt / 3600.0
        node.soc = max(0.0, min(node.cap, node.soc + gain - use))
        node.min_soc, node.max_soc = min(node.min_soc, node.soc), max(node.max_soc, node.soc)
    if not node.online:
        node.offline_s += dt
    q = node.queue
    while q and q[0]["finish"] <= t and not q[0].get("stranded"):
        q.popleft()
    node.last_t = t


def fail_node(node, t):
    """Battery at 0%: the node goes offline and every task it still holds is lost."""
    node.online = False
    node.failures += 1
    for e in node.queue:
        row = e["row"]
        row["final_state"], row["response_s"] = "LOST_POWER", ""
    node.queue = deque()
    node.busy_until = node.est_until = t


def power_risk(cfg, n, t, t_local, service):
    """Probability that the node's battery runs out before this task would finish."""
    pw = cfg["phase4"]["power"]
    horizon = (t - n.last_t) + t_local
    busy = max(0.0, n.est_until - t) + service
    use = (n.p_idle * horizon + (n.p_busy - n.p_idle) * busy) / 3600.0
    gain = cfg["phase4"]["solar"]["eta"] * solar_now(cfg, t + t_local / 2.0, n.panel_w) * horizon / 3600.0
    sigma = max(pw["sigma_floor_wh"], pw["sigma_frac"] * use)
    return 1.0 - p3.cdf((n.soc + gain - use) / sigma)


# --------------------------------------------------------------- placement
def est_wait(run, n, t_arrive, prio):
    """The scheduler's estimate of how long a task arriving at node n at time t_arrive waits before it starts.
       FCFS: everything already queued goes first.  Priority (non-preemptive): the task jumps every queued
       task of lower priority that has not started by the time it arrives, so their estimated run times are
       taken off the backlog. The task in service is never interrupted."""
    if not n.online:
        return 0.0
    backlog = n.est_until
    if run.queue == "priority" and prio < 2:
        for e in n.queue:
            if e["start"] > t_arrive and e.get("prio", 2) > prio:
                backlog -= e["service_est"]
    return max(0.0, backlog - t_arrive)


def evaluate_x(cfg, run, entry, task, t, exclude=(), trace=None, flags=None, dry=False):
    """Filter and score. Returns {'best': (node, rod) | None, 'fallback': (node, rod) | None, 'why': [...]}.
       flags / dry: a side-effect-free 'shadow' evaluation under other flags (used for check (a)); it also
       returns the names of every node tied for first place, so ties broken at random do not count as a
       disagreement."""
    P3, P4 = cfg["phase3"], cfg["phase4"]
    fl = flags or run.flags
    prio = PRIO[task["urgency"]]
    grey = False
    need = P3["required_on_time_prob"][task["urgency"]]
    tiers = P3["privacy_allowed_tiers"][task["privacy"]]
    sw = P4["score_weights"]
    wsum = sw["speed"] + sw["load"] + sw["deadline"] + sw["battery"]
    gamma, th = P4["trust_rule"]["gamma"], P3["trust"]["threshold"]
    hard = fl["hard_all"] or task["privacy"] in P4["trust_rule"]["hard_for"] or task["urgency"] in P4["trust_rule"]["hard_for"]
    tau, drift = P3["trust"]["drift_tau_s"], P3["trust"]["drift_to"]
    rc, pw = P3["rod"], P4["power"]
    max_speed = max(n.speed for n in run.nodes)
    left = task["deadline_s"] - (t - task["t_arr"])
    cands, risky, why = [], [], []
    for n in run.nodes:
        if n.name in exclude:
            continue
        tr = p3.current_trust(n, t, tau, drift)
        d_mean, d_sd = run.hop_params(entry, n, task["size_kb"])
        wait = est_wait(run, n, t + d_mean, prio)
        service = task["work_units"] / n.speed
        t_est = d_mean + wait + service
        if fl["rod"] == "prob":
            sigma = rc["kappa"] * (wait + service) + d_sd + rc["sigma_min_s"]
            rod_t = 1.0 - p3.cdf((left - t_est) / sigma)
            if 1e-3 < rod_t < 1.0 - 1e-3 and n.tier in tiers and n.online:
                grey = True                 # here the two RoD forms can disagree about this node
        else:
            rod_t = 1.0 if t_est > left else 0.0
        rod_p = power_risk(cfg, n, t, d_mean + wait + service, service) if (fl["battery"] and n.cap is not None and n.online) else 0.0
        rod_l = (1.0 - math.exp(-run.link_rate() * (t_est + d_mean))) if (fl["link"] and n.tier == "cloud") else 0.0
        rod = 1.0 - (1.0 - rod_t) * (1.0 - rod_p) * (1.0 - rod_l)
        soc_frac = n.soc / n.cap if n.cap else 1.0
        if n.tier not in tiers:
            reason = "privacy"
        elif not n.online:
            reason = "offline"
        elif n.tier == "cloud" and not run.link.up(t):
            reason = "link_down"
        elif fl["battery"] and n.cap is not None and soc_frac < pw["reserve_frac"]:
            reason = "low_battery"
        elif hard and tr < th:
            reason = "untrusted"
        elif rod > 1.0 - need:
            reason = "too_risky"
        else:
            reason = ""
        base = (sw["speed"] * n.speed / max_speed + sw["load"] * (1.0 - min(1.0, wait / task["deadline_s"]))
                + sw["deadline"] * (1.0 - rod) + (sw["battery"] * soc_frac if fl["battery"] else 0.0)) / wsum
        score = base * tr ** gamma
        why.append((n.name, reason or "ok"))
        if reason and not dry:
            run.excl[reason] += 1
        if trace is not None and not dry:
            trace.append({"task_id": task["task_id"], "urgency": task["urgency"], "privacy": task["privacy"],
                          "node": n.name, "tier": n.tier, "excluded_by": reason or "-", "trust": round(tr, 3),
                          "rod": round(rod, 4), "wait_s": round(wait, 3), "soc_frac": round(soc_frac, 3),
                          "score": round(score, 4), "chosen": ""})
        if reason == "":
            cands.append((score, wait, n, rod))
        elif reason == "too_risky":
            risky.append((rod, wait, n))
    best = fallback = None
    best_wait, top_names = "", set()
    if cands:
        top = max(c[0] for c in cands)
        tied = [c for c in cands if c[0] >= top - 1e-9]
        if len(tied) > 1:
            low = min(c[1] for c in tied)
            tied = [c for c in tied if c[1] <= low + 1e-9]
        top_names = {c[2].name for c in tied}
        if not dry:
            pick = tied[0] if len(tied) == 1 else run.rng_tie.choice(tied)
            best, best_wait = (pick[2], pick[3]), pick[1]
    elif risky:
        low = min(r[0] for r in risky)
        tied = [r for r in risky if r[0] <= low + 1e-9]
        top_names = {r[2].name for r in tied}
        if not dry:
            pick = tied[0] if len(tied) == 1 else run.rng_tie.choice(tied)
            fallback, best_wait = (pick[2], pick[0]), pick[1]
    return {"best": best, "fallback": fallback, "why": why, "wait": best_wait, "top": top_names,
            "top_is_fallback": not cands and bool(risky), "grey": grey}


def choose_greedy(cfg, run, task, t):
    """Latency-greedy baseline: the allowed node (privacy, online, Cloud only with the link up) with the
       earliest estimated completion time = path delay + queue wait + run time. Ties: least wait, then random."""
    tiers = cfg["phase3"]["privacy_allowed_tiers"][task["privacy"]]
    prio = PRIO[task["urgency"]]
    best, best_key = [], None
    for n in run.nodes:
        if n.tier not in tiers or not n.online or (n.tier == "cloud" and not run.link.up(t)):
            continue
        d_mean, _ = run.hop_params(task["entry"], n, task["size_kb"])
        wait = est_wait(run, n, t + d_mean, prio)
        key = (round(d_mean + wait + task["work_units"] / n.speed, 9), round(wait, 9))
        if best_key is None or key < best_key:
            best, best_key = [(n, wait)], key
        elif key == best_key:
            best.append((n, wait))
    if not best:
        return None, ""
    return best[0] if len(best) == 1 else run.rng_tie.choice(best)


def choose_rr(cfg, run, task, t):
    tiers = cfg["phase3"]["privacy_allowed_tiers"][task["privacy"]]
    n = len(run.nodes)
    for k in range(n):
        node = run.nodes[(run.rr + k) % n]
        if node.tier in tiers and node.online and (node.tier != "cloud" or run.link.up(t)):
            run.rr = (run.rr + k + 1) % n
            return node
    return None


def set_row(row, e, node, rod=None, fallback=False, attempt=None):
    task = e["task"]
    resp = e["finish"] - task["t_arr"]
    row["node"], row["tier"], row["response_s"] = node.name, node.tier, round(resp, 3)
    row["final_state"] = "COMPLETED" if resp <= task["deadline_s"] else "COMPLETED_LATE"
    row["queue_wait_s"], row["service_s"] = round(e["start"] - e["arrive"], 3), round(e["service"], 3)
    if rod is not None:
        row["pred_rod"] = round(rod, 4)
    if fallback:
        row["fallback"] = "yes"
    if attempt is not None:
        row["attempts"] = attempt


def place(cfg, run, task, node, t, rod, fallback, attempt, pred_wait=""):
    entry = task["entry"]
    arrive = t + p3.hop_sample(cfg, task["rng"], p3.hops_for(entry, node), task["size_kb"])
    est = task["work_units"] / node.speed
    sg = cfg["phase4"]["exec_noise_sigma"]
    service = est * math.exp(sg * task["rng"].gauss(0.0, 1.0) - sg * sg / 2.0)      # the scheduler only knew `est`
    prio = PRIO[task["urgency"]]
    e = {"task": task, "arrive": arrive, "service": service, "service_est": est, "prio": prio}
    row = task.get("row")
    if row is None:
        row = task["row"] = TaskRow(task)
        run.rows.append(row)
    e["row"] = row
    row["t_place"] = round(t, 3)
    row["pred_wait_s"] = round(pred_wait, 3) if pred_wait != "" else ""
    q = node.queue
    pos = len(q)
    if run.queue == "priority" and prio < 2 and not any(x.get("stranded") for x in q):
        # non-preemptive priority: go ahead of every queued task of lower priority that has not started
        # by the time this one arrives; tasks of equal priority keep their order
        for i, x in enumerate(q):
            if x["start"] > arrive and x.get("prio", 2) > prio:
                pos = i
                break
    if prio == 0:          # U1: how many U3 tasks are still ahead of it (in service or waiting) when it arrives?
        row["ahead_u3"] = sum(1 for x in itertools.islice(q, 0, pos) if x["finish"] > arrive and x.get("prio", 2) == 2)
    if pos == len(q):
        e["start"] = max(arrive, node.busy_until)
        e["finish"] = e["start"] + service
        q.append(e)
        node.busy_until = e["finish"]
        set_row(row, e, node, rod, fallback, attempt)
    else:
        prev = q[pos - 1]["finish"] if pos > 0 else None
        q.insert(pos, e)
        for j in range(pos, len(q)):                      # re-time this task and everything behind it
            x = q[j]
            x["start"] = max(x["arrive"], prev) if prev is not None else x["arrive"]
            x["finish"] = x["start"] + x["service"]
            prev = x["finish"]
            if x is e:
                set_row(row, e, node, rod, fallback, attempt)
            elif not x.get("stranded"):
                set_row(x["row"], x, node)
        node.busy_until = max(node.busy_until, prev)
    node.n_tasks += 1
    node.est_until = max(node.est_until, arrive) + est


def reschedule(node, t):
    """Re-time the tasks that still wait on a node after others have been moved away."""
    prev = None
    for e in node.queue:
        if e["start"] <= t:
            prev = e["finish"]
            continue
        e["start"] = max(e["arrive"], prev if prev is not None else t)
        e["finish"] = e["start"] + e["service"]
        prev = e["finish"]
        set_row(e["row"], e, node)
    node.busy_until = prev if prev is not None else t
    node.est_until = node.busy_until


def strand_and_release(cfg, run, t, was_up, is_up):
    """A task sent to the Cloud needs the link until its result is back. When the link drops, every
       unfinished Cloud task is stranded; when it returns, waiting tasks are sent again and results held
       back are delivered."""
    ld = cfg["link_delay_s"]
    fwd = sum((ld[h][0] + ld[h][1]) / 2.0 for h in ("edge_fog", "fog_cloud"))
    for n in run.nodes:
        if n.tier != "cloud":
            continue
        if was_up and not is_up:
            for e in n.queue:
                if e["finish"] > t:
                    e["stranded"], e["strand_t"] = True, t
                    e["row"]["final_state"], e["row"]["response_s"] = "COMPLETED_LATE", ""
                    # 'running': already in service (cannot be moved); 'waiting': in transit or queued (can be)
                    e["row"]["stranded"] = "running" if e["start"] <= t else "waiting"
        elif (not was_up) and is_up and any(e.get("stranded") for e in n.queue):
            prev = None
            for e in n.queue:
                if e.get("stranded"):
                    if e["start"] <= e["strand_t"]:
                        e["finish"] = max(e["finish"], t + fwd)
                    else:
                        e["arrive"] = t + fwd
                        e["start"] = max(e["arrive"], prev if prev is not None else t)
                        e["finish"] = e["start"] + e["service"]
                    e["stranded"] = False
                    set_row(e["row"], e, n)
                prev = e["finish"] if prev is None else max(prev, e["finish"])
            n.busy_until = n.est_until = prev if prev is not None else t


# --------------------------------------------------------------- migration
def scan_migrations(cfg, run, t, heap, seq_ref):
    P3, P4 = cfg["phase3"], cfg["phase4"]
    th, low = P3["trust"]["threshold"], P4["power"]["battery_low_frac"]
    tau, drift = P3["trust"]["drift_tau_s"], P3["trust"]["drift_to"]
    for n in run.nodes:
        if not n.online or not n.queue or n.queue[-1]["start"] <= t:
            continue                                      # nothing is waiting on this node
        reason = None
        if n.tier == "cloud" and not run.link.up(t):
            reason = "link"
        elif run.flags["battery"] and n.cap is not None:
            horizon = max(0.0, n.est_until - t)
            use = (n.p_idle * horizon + (n.p_busy - n.p_idle) * horizon) / 3600.0
            gain = P4["solar"]["eta"] * solar_now(cfg, t + horizon / 2.0, n.panel_w) * horizon / 3600.0
            if n.soc < low * n.cap or n.soc + gain - use < low * n.cap:
                reason = "battery"
        if reason is None and p3.current_trust(n, t, tau, drift) < th:
            reason = "unsafe"
        if reason is None:
            continue
        waiting = [e for e in n.queue if e["start"] > t and not e["task"].get("migrated")]
        for e in waiting:
            n.queue.remove(e)
        reschedule(n, t)
        for e in waiting:
            task, row = e["task"], e["row"]
            task["migrated"] = True
            row["migrations"] += 1
            row["mig_reason"] = reason
            run.mig[reason] += 1
            ev = evaluate_x(cfg, run, task["entry"], task, t, exclude={n.name})
            pick, fb = ev["best"], False
            if pick is None and ev["fallback"] and task["urgency"] in P3["fallback_urgencies"]:
                pick, fb = ev["fallback"], True
            if pick:
                place(cfg, run, task, pick[0], t, pick[1], fb, row["attempts"], ev["wait"])
            else:
                row["final_state"], row["node"], row["tier"], row["response_s"] = "UNPLACED", "", "", ""
                seq_ref[0] += 1
                heapq.heappush(heap, (t + P3["retry_s"], seq_ref[0], "retry", (task, row["attempts"] + 1)))


# ------------------------------------------------------------------- the run
def draw_requester(cfg, task):
    """Who sent the request, and is the identity valid? Depends only on the task, never on the method or link."""
    p3c = cfg["phase3"]
    r = random.Random(cfg["seed"] * 999983 + int(task["task_id"][1:]) * 31 + 7)
    ident_ok = r.random() >= p3c["auth_fail_share"]
    roles = list(p3c["requester_mix"].keys())
    return r.choices(roles, weights=[p3c["requester_mix"][k] for k in roles])[0], ident_ok


def run_scenario4(cfg, pool, split_of, name="run", policy="proposed", flags=None, uptime=0.95, link=None,
                  level=None, hours=None, start_hour=None, warm_s=0.0, warm_days=None, days=None, trace_limit=0,
                  queue="fcfs", shadow=False):
    """One run. By default it simulates warm_days + days days and measures only the last `days` days.
       queue: "fcfs" or "priority" on every node.  shadow: also evaluate every placement decision with the
       other RoD form (probabilistic <-> deterministic), without acting on it, and count disagreements."""
    P3, P4 = cfg["phase3"], cfg["phase4"]
    flags = dict(POLICIES[policy], **(flags or {}))
    assert queue in QUEUES, queue
    level = level or P4["run"]["level"]
    if hours is None:
        wd = P4["run"]["warmup_days"] if warm_days is None else warm_days
        nd = P4["run"]["days"] if days is None else days
        hours, warm_s = int(round((wd + nd) * 24)), wd * 86400.0      # the warm-up may be part of a day
    start_hour = start_hour if start_hour is not None else P4["run"]["start_hour"]
    lk = P4["link"]
    if link is None:
        link = LinkModel(uptime, cfg["seed"], hours + 2, lk["step_s"], lk["mean_down_s"], lk["tod_factor"], start_hour, name)
    run = Run(cfg, name, policy, flags, link)
    run.rng_tie = random.Random(cfg["seed"] * 7919 + len(name) * 13 + sum(map(ord, policy)))
    run.queue, run.warm_s = queue, warm_s
    shadow_flags = dict(flags, rod="det" if flags["rod"] == "prob" else "prob") if (shadow and flags["mode"] == "score") else None
    seed, monitor, sample = cfg["seed"], P4["monitor_s"], P4["sample_s"]
    end_ticks = hours * 3600.0 + 600.0
    fb_urg = set(P3["fallback_urgencies"])
    edges = [n for n in run.nodes if n.tier == "edge"]
    local = [n for n in run.nodes if n.cap is not None]
    gen = p3.window_tasks(cfg, pool, split_of, P3["split"], level, start_hour, hours)
    heap, seq_ref, trace, n_traced = [], [0], [], 0
    heapq.heappush(heap, (monitor, 0, "tick", None))
    nxt = next(gen, None)
    pw = P4["power"]
    while nxt is not None or heap:
        if heap and (nxt is None or heap[0][0] <= nxt["arrival_s"]):
            t, _, kind, payload = heapq.heappop(heap)
            if kind == "tick":
                down_mid = not run.link.up(t - monitor / 2.0)
                for n in run.nodes:
                    b0 = n.busy_time
                    advance(cfg, n, t)
                    if down_mid:
                        n.busy_down += n.busy_time - b0
                if down_mid:
                    run.down_s += monitor
                now_up = run.link.up(t)
                if now_up:
                    run.up_s += monitor
                elif run.prev_up:
                    run.drops += 1
                strand_and_release(cfg, run, t, run.prev_up, now_up)
                run.prev_up = now_up
                for n in run.nodes:                                  # monitoring re-syncs the scheduler's queue view
                    n.est_until = max(t, n.busy_until) if n.queue else t
                if run.snap is None and t >= warm_s:
                    run.snap = {"nodes": {n.name: (n.busy_time, n.busy_down, n.failures, n.offline_s) for n in run.nodes},
                                "down_s": run.down_s, "t": t}
                if flags["migration"]:
                    scan_migrations(cfg, run, t, heap, seq_ref)
                for n in local:
                    if n.online and n.soc <= 0.0:
                        fail_node(n, t)
                    elif (not n.online) and n.soc >= pw["restart_frac"] * n.cap:
                        n.online, n.busy_until, n.est_until = True, t, t
                if int(t) % sample < monitor:
                    run.ts.append({"t_s": int(t), "link_up": int(run.link.up(t)),
                                   **{f"soc_{n.name}": round(n.soc / n.cap, 4) for n in local},
                                   **{f"online_{n.name}": int(n.online) for n in local},
                                   **{f"queue_{n.name}": len(n.queue) for n in run.nodes},
                                   "solar_fog_w": round(solar_now(cfg, t, run.nodes[3].panel_w), 2)})
                if t < end_ticks:
                    seq_ref[0] += 1
                    heapq.heappush(heap, (t + monitor, seq_ref[0], "tick", None))
                continue
            task, attempt = payload
        else:
            task, attempt = nxt, 0
            nxt = next(gen, None)
            task["t_arr"] = task["arrival_s"]
            task["rng"] = random.Random(seed * 1000003 + int(task["task_id"][1:]))
            entry = edges[(int(task["sim_patient"][2:]) - 1) % len(edges)]
            task["entry"] = entry
            role, ident_ok = draw_requester(cfg, task)
            task["role"] = role
            t = task["t_arr"] + task["rng"].uniform(*cfg["link_delay_s"]["sensor_edge"]) \
                + task["size_kb"] / P3["bandwidth_kb_per_s"]["sensor_edge"]
            task["auth"] = p3.authorize(entry, role, ident_ok, task["task_type"])
            t += P3["auth_time_s"]
            if task["auth"] != "OK":
                row = task["row"] = TaskRow(task)
                row["final_state"] = task["auth"]
                run.rows.append(row)
                continue
            if not entry.online:                      # the Edge the sensor talks to is out of power
                row = task["row"] = TaskRow(task)
                row["final_state"], row["why"] = "LOST_POWER", "entry_edge_offline"
                run.rows.append(row)
                continue
        entry = task["entry"]
        node = rod = None
        fallback, why, pred_wait = False, [], ""
        if flags["mode"] == "score":
            want = trace if (trace_limit and n_traced < trace_limit and attempt == 0) else None
            ev = evaluate_x(cfg, run, entry, task, t, trace=want)
            why = ev["why"]
            if ev["best"]:
                node, rod = ev["best"]
            elif ev["fallback"] and task["urgency"] in fb_urg:
                node, rod = ev["fallback"]
                fallback = True
            pred_wait = ev["wait"] if node is not None else ""
            if want is not None:
                n_traced += 1
                for tr in trace[-len(run.nodes):]:
                    if node is not None and tr["node"] == node.name:
                        tr["chosen"] = "FALLBACK" if fallback else "YES"
            if shadow_flags is not None and task["t_arr"] >= warm_s:
                # check (a): would the other RoD form have chosen a different node for this same decision?
                sh = evaluate_x(cfg, run, entry, task, t, flags=shadow_flags, dry=True)
                sh_top = sh["top"] if (not sh["top_is_fallback"] or task["urgency"] in fb_urg) else set()
                own = (ev["grey"] if flags["rod"] == "prob" else sh["grey"])
                u = task["urgency"]
                run.diag["decisions"] += 1
                run.diag[f"decisions_{u}"] += 1
                if own:
                    run.diag["grey"] += 1
                    run.diag[f"grey_{u}"] += 1
                if (node.name if node is not None else None) not in (sh_top or {None}):
                    run.diag["differ"] += 1
                    run.diag[f"differ_{u}"] += 1
        elif flags["mode"] == "greedy":
            node, pred_wait = choose_greedy(cfg, run, task, t)
        else:
            node = choose_rr(cfg, run, task, t)
        if node is None:
            if t - task["t_arr"] >= P3["max_wait_s"]:
                row = task.get("row")
                if row is None:
                    row = task["row"] = TaskRow(task)
                    run.rows.append(row)
                row["final_state"], row["attempts"] = "UNPLACED", attempt
                row["why"] = ";".join(f"{a}:{b}" for a, b in why)
            else:
                seq_ref[0] += 1
                heapq.heappush(heap, (t + P3["retry_s"], seq_ref[0], "retry", (task, attempt + 1)))
            continue
        place(cfg, run, task, node, t, rod, fallback, attempt, pred_wait)
    if run.snap is None:
        run.snap = {"nodes": {n.name: (0.0, 0.0, 0, 0.0) for n in run.nodes}, "down_s": 0.0, "t": 0.0}
    return {"rows": run.rows, "nodes": run.nodes, "ts": run.ts, "link": link, "mig": run.mig, "excl": run.excl,
            "name": name, "policy": policy, "hours": hours, "level": level, "trace": trace, "uptime": uptime,
            "flags": flags, "warm_s": warm_s, "snap": run.snap, "down_s": run.down_s, "cfg": cfg,
            "queue": queue, "diag": run.diag}


# --------------------------------------------------------------- summaries
def summarize4(res):
    """Metrics over the measured period only (the warm-up is left out)."""
    cfg, nodes, snap, warm = res["cfg"], res["nodes"], res["snap"], res["warm_s"]
    rows = [r for r in res["rows"] if r["arrival_s"] >= warm]
    c = Counter(r["final_state"] for r in rows)
    placed = [r for r in rows if r["node"] and r["final_state"] in ("COMPLETED", "COMPLETED_LATE")]
    tiers = Counter(r["tier"] for r in placed)
    measure_s = res["hours"] * 3600.0 - snap["t"]
    link = res["link"]
    if hasattr(link, "states"):
        a, b = int(snap["t"] // link.step), int(res["hours"] * 3600 // link.step)
        real_up = sum(link.states[a:b]) / max(1, b - a)
    else:
        real_up = ""
    out = {"policy": res["policy"], "target_uptime": res["uptime"], "realised_uptime": round(real_up, 4) if real_up != "" else "",
           "level": res["level"], "speeds_status": cfg.get("speeds_status", ""),
           "tasks": len(rows), "denied": c["DENIED_AUTH"] + c["DENIED_RBAC"], "on_time": c["COMPLETED"],
           "late": c["COMPLETED_LATE"], "lost_power": c["LOST_POWER"], "unplaced": c["UNPLACED"],
           "on_edge": tiers["edge"], "on_fog": tiers["fog"], "on_cloud": tiers["cloud"],
           "P1_on_cloud": sum(1 for r in placed if r["privacy"] == "P1" and r["tier"] == "cloud"),
           "migrations": sum(r["migrations"] for r in rows),
           "mig_link": sum(1 for r in rows if r["mig_reason"] == "link"),
           "mig_battery": sum(1 for r in rows if r["mig_reason"] == "battery"),
           "mig_unsafe": sum(1 for r in rows if r["mig_reason"] == "unsafe")}
    out["migrations_per_task"] = round(out["migrations"] / max(1, len(rows)), 5)
    for u in ("U1", "U2", "U3"):
        allowed = [r for r in rows if r["urgency"] == u and r["auth"] == "OK"]
        missed = sum(1 for r in allowed if r["final_state"] in ("COMPLETED_LATE", "UNPLACED", "LOST_POWER"))
        out[f"{u}_tasks"], out[f"{u}_missed"] = len(allowed), missed
        out[f"{u}_miss_rate"] = round(missed / len(allowed), 5) if allowed else 0
    local = [n for n in nodes if n.cap is not None]
    out["power_failures"] = sum(n.failures - snap["nodes"][n.name][2] for n in local)
    out["offline_min"] = round(sum(n.offline_s - snap["nodes"][n.name][3] for n in local) / 60.0, 1)
    out["min_soc_frac"] = round(min(n.min_soc / n.cap for n in local), 3)
    down = res["down_s"] - snap["down_s"]
    for tier in ("edge", "fog", "cloud"):
        ns = [n for n in nodes if n.tier == tier]
        out[f"util_{tier}"] = round(statistics.mean((n.busy_time - snap["nodes"][n.name][0]) / measure_s for n in ns), 4)
        out[f"util_{tier}_outage"] = round(statistics.mean((n.busy_down - snap["nodes"][n.name][1]) / down for n in ns), 4) if down > 0 else ""
    out.update(diagnostics(res, rows))
    return out


def _pct(v, q):
    if not v:
        return ""
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def miss_cause(r):
    """Why a missed task missed: the largest part of its response time, or what happened to it."""
    fs = r["final_state"]
    if fs in ("UNPLACED", "LOST_POWER"):
        return fs.lower()
    if r["stranded"]:
        return "stranded"
    if r["response_s"] == "" or r["t_place"] == "":
        return "other"
    resp, pre = float(r["response_s"]), float(r["t_place"]) - float(r["arrival_s"])
    wait, serv = float(r["queue_wait_s"]), float(r["service_s"])
    parts = {"placement_delay": pre, "queue_wait": wait, "service": serv, "transfer": max(0.0, resp - pre - wait - serv)}
    return max(parts, key=parts.get)


CAUSES = ("queue_wait", "service", "placement_delay", "transfer", "stranded", "unplaced", "lost_power", "other")


def diagnostics(res, rows):
    """The extra measurements asked for after the pilot (all over the measured days only)."""
    out = {"queue": res.get("queue", "fcfs")}
    # (b) privacy of U1 tasks: P1 tasks can never use the Cloud, so the link term cannot touch them
    u1 = [r for r in rows if r["urgency"] == "U1" and r["auth"] == "OK"]
    miss = lambda r: r["final_state"] in ("COMPLETED_LATE", "UNPLACED", "LOST_POWER")
    for p in ("P1", "P2"):
        sub = [r for r in u1 if r["privacy"] == p]
        out[f"U1_{p}_share"] = round(len(sub) / len(u1), 5) if u1 else ""
        out[f"U1_{p}_miss_rate"] = round(sum(map(miss, sub)) / len(sub), 5) if sub else ""
    out["U1_on_cloud"] = sum(1 for r in u1 if r["tier"] == "cloud")
    # queue wait of U1 tasks that missed versus met their deadline
    met = [float(r["queue_wait_s"]) for r in u1 if r["final_state"] == "COMPLETED" and r["queue_wait_s"] != ""]
    mis = [float(r["queue_wait_s"]) for r in u1 if r["final_state"] == "COMPLETED_LATE" and r["queue_wait_s"] != ""]
    out["U1_wait_met_mean"] = round(statistics.mean(met), 4) if met else ""
    out["U1_wait_met_p95"] = round(_pct(met, 0.95), 4) if met else ""
    out["U1_wait_missed_mean"] = round(statistics.mean(mis), 4) if mis else ""
    out["U1_wait_missed_median"] = round(_pct(mis, 0.5), 4) if mis else ""
    out["U1_late_n"] = len(mis)
    pw = [(float(r["pred_wait_s"]), float(r["queue_wait_s"])) for r in u1
          if r["pred_wait_s"] != "" and r["queue_wait_s"] != "" and r["final_state"] in ("COMPLETED", "COMPLETED_LATE")]
    out["U1_wait_pred_mean"] = round(statistics.mean(p for p, _ in pw), 4) if pw else ""
    out["U1_wait_actual_mean"] = round(statistics.mean(a for _, a in pw), 4) if pw else ""
    c = Counter(miss_cause(r) for r in u1 if miss(r))
    for k in CAUSES:
        out[f"U1_cause_{k}"] = c[k]
    tiers = Counter(r["tier"] or "none" for r in u1 if miss(r))
    for k in ("edge", "fog", "cloud", "none"):
        out[f"U1_missed_on_{k}"] = tiers[k]
    # was a long U3 task ahead of the U1 task (in service or waiting) when it reached its node?
    late_u1 = [r for r in u1 if r["final_state"] == "COMPLETED_LATE" and r["ahead_u3"] != ""]
    met_u1 = [r for r in u1 if r["final_state"] == "COMPLETED" and r["ahead_u3"] != ""]
    out["U1_late_behind_U3_share"] = round(sum(1 for r in late_u1 if r["ahead_u3"] > 0) / len(late_u1), 4) if late_u1 else ""
    out["U1_met_behind_U3_share"] = round(sum(1 for r in met_u1 if r["ahead_u3"] > 0) / len(met_u1), 4) if met_u1 else ""
    # all late tasks: why were they late? (for the migration explanation)
    late = [r for r in rows if r["final_state"] == "COMPLETED_LATE"]
    lc = Counter(miss_cause(r) for r in late)
    for k in ("queue_wait", "stranded", "placement_delay", "service", "transfer"):
        out[f"late_cause_{k}"] = lc[k]
    out["stranded_running"] = sum(1 for r in rows if r["stranded"] == "running")
    out["stranded_waiting"] = sum(1 for r in rows if r["stranded"] == "waiting")
    out["stranded_late"] = sum(1 for r in late if r["stranded"])
    resp = [float(r["response_s"]) for r in u1 if r["response_s"] != ""]
    out["U1_resp_mean"] = round(statistics.mean(resp), 4) if resp else ""
    # (a) probabilistic versus deterministic RoD on the same decisions (shadow runs only)
    d = res.get("diag") or {}
    if d.get("decisions"):
        out["rod_decisions"], out["rod_differ"], out["rod_grey"] = d["decisions"], d.get("differ", 0), d.get("grey", 0)
        for u in ("U1", "U2", "U3"):
            out[f"rod_decisions_{u}"] = d.get(f"decisions_{u}", 0)
            out[f"rod_differ_{u}"] = d.get(f"differ_{u}", 0)
            out[f"rod_grey_{u}"] = d.get(f"grey_{u}", 0)
    return out


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r.get(c, "") for c in cols} for r in rows])


def mean_se(values):
    """Mean and standard error of the mean (sample standard deviation divided by the square root of n)."""
    v = [float(x) for x in values if x != ""]
    if not v:
        return "", ""
    if len(v) == 1:
        return v[0], ""
    return statistics.mean(v), statistics.stdev(v) / math.sqrt(len(v))


METRICS = ["realised_uptime", "U1_miss_rate", "U2_miss_rate", "U3_miss_rate", "late", "lost_power", "unplaced",
           "migrations_per_task", "power_failures", "offline_min", "util_edge", "util_fog", "util_cloud",
           "util_edge_outage", "util_fog_outage", "on_edge", "on_fog", "on_cloud", "tasks", "U1_tasks", "U1_missed"]


def aggregate(runs):
    """Mean and standard error over the seeds, for every (load level, uptime, method)."""
    groups = {}
    for r in runs:
        groups.setdefault((r["level"], r["target_uptime"], r["policy"]), []).append(r)
    out = []
    for (level, up, pol), rs in groups.items():
        row = {"level": level, "target_uptime": up, "policy": pol, "seeds": len(rs), "speeds_status": rs[0]["speeds_status"],
               "P1_on_cloud_total": sum(r["P1_on_cloud"] for r in rs)}
        for m in METRICS:
            mu, se = mean_se([r[m] for r in rs])
            row[m + "_mean"] = round(mu, 5) if mu != "" else ""
            row[m + "_se"] = round(se, 5) if se != "" else ""
        out.append(row)
    return out


# ------------------------------------------------------------ parallel runner
_G = {}


def _init_worker():
    cfg = load_cfg4()
    pool, split_of = p3.prepare(cfg)
    _G.update(cfg=cfg, pool=pool, split_of=split_of)


def _job(args):
    (level, uptime), policy, seed, warm_days, days, save_ts = args
    cfg_s = dict(_G["cfg"])
    cfg_s["seed"] = seed
    res = run_scenario4(cfg_s, _G["pool"], _G["split_of"], name=f"{level}-{int(round(uptime * 100))}-s{seed}", policy=policy,
                        uptime=uptime, level=level, warm_days=warm_days, days=days)
    s = summarize4(res)
    s["seed"] = seed
    return s, (res["ts"] if save_ts else None)


def main(quick=False):
    import concurrent.futures
    import multiprocessing
    cfg = load_cfg4()
    P4 = cfg["phase4"]
    g = P4["grid"]
    seeds = P4["seed_sets"][P4["seed_set"]]
    cells, policies = [tuple(c) for c in g["cells"]], g["policies"]
    warm, days = P4["run"]["warmup_days"], P4["run"]["days"]
    if quick:
        seeds, cells, policies, warm, days = seeds[:1], [("medium", 0.60)], ["proposed", "abl_det_rod", "round_robin"], 1, 1
    jobs = [(c, p, s, warm, days, (p == "proposed" and c == ("medium", 0.60) and s == seeds[0]))
            for c in cells for p in policies for s in seeds]
    workers = g["workers"] or max(1, (os.cpu_count() or 2) - 1)
    workers = min(workers, len(jobs))
    out = os.path.join(BASE, cfg["phase2"]["data_dir"], "phase4")
    print("NOTE:", cfg["speeds_status"])
    print(f"{len(jobs)} runs ({len(cells)} cells x {len(policies)} methods x {len(seeds)} seeds), each {warm} warm-up + {days} measured days, "
          f"on {workers} worker(s). Results are written to {out}")
    runs, ts = [], None
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for i, (s, t) in enumerate(ex.map(_job, jobs), 1):
            runs.append(s)
            if t:
                ts = t
            print(f"  [{i}/{len(jobs)}] {s['level']} {s['target_uptime']:.2f} {s['policy']:<17} seed {s['seed']}: "
                  f"U1 miss {s['U1_miss_rate']:.2%}, late {s['late']}, lost {s['lost_power']}", flush=True)
    write_csv(os.path.join(out, "phase4_runs.csv"), list(runs[0].keys()), runs)
    agg = aggregate(runs)
    write_csv(os.path.join(out, "phase4_summary_mean_se.csv"), list(agg[0].keys()), agg)
    if ts:
        write_csv(os.path.join(out, "phase4_timeseries_uptime60.csv"), list(ts[0].keys()), ts)
    print("\nMEAN +/- STANDARD ERROR OVER SEEDS (measured days only)")
    for cell in cells:
        print(f"\n--- load {cell[0]}, link uptime {cell[1]:.0%} ---")
        print(f"{'method':<17} {'realised uptime':<16} {'U1 miss':<16} {'U2 miss':<16} {'lost power':<12} {'util Edge/Fog/Cloud':<22} {'util in outage (Fog)':<20}")
        for a in [x for x in agg if (x["level"], x["target_uptime"]) == cell]:
            f = lambda m, pct=False: (f"{a[m + '_mean']:.2%} +/-{a[m + '_se']:.2%}" if pct else f"{a[m + '_mean']:.3f} +/-{a[m + '_se']}") \
                if a[m + "_se"] != "" else f"{a[m + '_mean']}"
            print(f"{a['policy']:<17} {f('realised_uptime', True):<16} {f('U1_miss_rate', True):<16} {f('U2_miss_rate', True):<16} "
                  f"{a['lost_power_mean']:<12} {a['util_edge_mean']:.2f}/{a['util_fog_mean']:.2f}/{a['util_cloud_mean']:.2f}      "
                  f"{a['util_fog_outage_mean']}")
    print("\nFiles written to:", out)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
