"""sim6: sim5 plus attacks on nodes and trust that reacts to them (for testing C2).

What is new (everything else is sim5, unchanged and imported from it):
  - Attack injector: on each seed 0, 1 or 2 of the 6 local nodes (Edge1-3, Fog1-3) are compromised. From the start
    of the measured day they misbehave in one of three ways:
        wrong   a share of their results is wrong (a plausibility check catches most of them, not all)
        drop    a share of their tasks is dropped (no result comes back)
        onoff   they behave well, then return wrong results for a while, then behave well again, in a cycle
    The Cloud is never compromised. Which nodes are compromised, and which of their tasks go wrong, depend only on
    the seed and the task, so every method faces the same attack on a seed (paired).
  - Observations: when a task finishes, the monitor (every 30 s) records whether its result came back and passed
    the check. A detected wrong result or a dropped task is a bad observation; a late but correct result is not.
  - Trust models (policy key "trust"):
        none    trust stays 1 (latency-greedy, round-robin, and the no-trust ablation)
        ewma    EWMA trust as in Phase 3 (alpha 0.1, drift back to 1 with tau 600 s when a node gets no work)
        rf      Random Forest: trust = 1 - P(compromised), recomputed every 30 s from the node's recent behaviour;
                a node that gets no work drifts back toward full trust as with EWMA (tau 600 s), so it is tried again
    The placement pipeline uses trust exactly as before: a hard threshold (0.6) for U1 and P1 tasks, the score is
    multiplied by trust^gamma, and waiting tasks are migrated off a node whose trust is below the threshold.
  - Ordinary faults: every local node, honest or not, loses 1% of its results (benign_fault_rate), so a trust
    model has to tell an attack apart from normal glitches.
  - Outcomes: a wrong or dropped result counts as a failed task (a missed deadline) in the U1/U2/U3 miss rates.

With no compromised node and benign_fault_rate 0, sim6 gives exactly sim5's result for every task (checked in
test_phase6.py).
"""
import heapq
import math
import random
from collections import Counter, deque

import phase3_sim as p3
import rf_trust
import sim5
from models import LinkModel
from sim5 import (POLICIES as _P5, QUEUES, TaskRow, Run, advance, evaluate_x, choose_greedy, choose_rr, place,
                  strand_and_release, scan_migrations, fail_node, solar_now, draw_requester, load_cfg4, summarize4)

POLICIES = {k: dict(v, trust=("ewma" if v["mode"] == "score" else "none")) for k, v in _P5.items()}
POLICIES["proposed_rf"] = dict(POLICIES["proposed"], trust="rf")              # the full method with RF trust
POLICIES["proposed_no_trust"] = dict(POLICIES["proposed"], trust="none")      # ablation: trust switched off
POLICIES["abl_hard_trust_rf"] = dict(POLICIES["abl_hard_trust"], trust="rf")
ATTACKS = ("none", "wrong", "drop", "onoff")
BAD_STATES = ("WRONG_RESULT", "DROPPED")
MISS_STATES = ("COMPLETED_LATE", "UNPLACED", "LOST_POWER") + BAD_STATES
_RF = {}


def rf_model(cfg):
    path = cfg["phase6"]["rf"]["model_file"]
    if path not in _RF:
        import os
        _RF[path] = rf_trust.load(os.path.join(sim5.BASE, path))
    return _RF[path]


def compromised_nodes(cfg, n_comp):
    """Which local nodes are compromised on this seed (the same for every method and attack type)."""
    names = [f"Edge{i + 1}" for i in range(cfg["edge_nodes"])] + [f"Fog{i + 1}" for i in range(cfg["fog_nodes"])]
    return sorted(random.Random(cfg["seed"] * 7349 + 11).sample(names, n_comp))


def n_compromised_for(cfg, seed, seeds):
    """0, 1 or 2 compromised nodes, in turn over the seed list (the counts are spread evenly over the seeds)."""
    return cfg["phase6"]["n_compromised_cycle"][sorted(seeds).index(seed) % len(cfg["phase6"]["n_compromised_cycle"])]


class History:
    """What the monitor has seen of one local node (the input of the RF trust model). Only behaviour is used,
       as rates, so a busy node and a quiet node are judged the same way."""
    __slots__ = ("obs", "hour", "hour_fails", "last_fail", "ewma", "n", "last_t")

    def __init__(self):
        self.obs = deque(maxlen=50)          # (bad, kind): kind 1 = detected wrong result, 2 = no result (dropped)
        self.hour = deque()                  # (time, bad) of the observations in the last hour
        self.hour_fails = 0
        self.last_fail = None
        self.ewma = 1.0
        self.n = 0
        self.last_t = None

    def add(self, t, bad, kind, alpha):
        self.obs.append((bad, kind))
        self.hour.append((t, bad))
        self.hour_fails += bad
        self.n += 1
        self.last_t = t
        self.ewma = alpha * (1 - bad) + (1.0 - alpha) * self.ewma
        if bad:
            self.last_fail = t

    def features(self, t):
        h = self.hour
        while h and h[0][0] < t - 3600.0:
            self.hour_fails -= h.popleft()[1]
        o = self.obs
        n = len(o)
        since = 1.0 if self.last_fail is None else min(t - self.last_fail, 3600.0) / 3600.0
        if n == 0:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, since, self.ewma]
        bads = [b for b, _ in o]
        last10 = bads[-10:]
        run = best = 0
        for b in bads:
            run = run + 1 if b else 0
            best = max(best, run)
        sw = sum(1 for a, b in zip(bads, bads[1:]) if a != b)
        return [sum(last10) / len(last10), sum(bads) / n, sum(1 for _, k in o if k == 1) / n,
                sum(1 for _, k in o if k == 2) / n, sw / max(1, n - 1), best / 50.0,
                self.hour_fails / len(h) if h else 0.0, since, self.ewma]


class Attack:
    def __init__(self, cfg, kind, comp, start):
        A = cfg["phase6"]["attacks"]
        self.kind, self.comp, self.start = kind, set(comp), start
        self.p_bad = A[kind]["p_bad"] if kind in A else 0.0
        self.p_detect = cfg["phase6"]["p_detect_wrong"]
        if kind == "onoff":
            self.period, self.on_s = A["onoff"]["period_s"], A["onoff"]["on_s"]
            self.offset = {n: random.Random(cfg["seed"] * 104729 + sum(map(ord, n))).uniform(0, self.period) for n in comp}

    def active(self, node_name, t):
        if node_name not in self.comp or t < self.start or self.kind == "none":
            return False
        if self.kind == "onoff":
            return ((t - self.start + self.offset[node_name]) % self.period) < self.on_s
        return True

    def outcome(self, seed, task_id, node_idx):
        """'ok', 'wrong_detected', 'wrong_silent' or 'dropped' for a task that finished on an active attacker."""
        r = random.Random(seed * 1000003 + int(task_id[1:]) * 17 + node_idx * 7919 + 1)
        if r.random() >= self.p_bad:
            return "ok"
        if self.kind == "drop":
            return "dropped"
        return "wrong_detected" if r.random() < self.p_detect else "wrong_silent"

    @staticmethod
    def benign_fault(seed, task_id, node_idx, rate):
        """An ordinary glitch on any local node (no result comes back), the same for every method."""
        return random.Random(seed * 1000003 + int(task_id[1:]) * 17 + node_idx * 7919 + 2).random() < rate


def run_scenario6(cfg, pool, split_of, name="run", policy="proposed", flags=None, uptime=0.95, link=None,
                  level=None, hours=None, start_hour=None, warm_s=0.0, warm_days=None, days=None,
                  queue="priority", attack="none", n_comp=0, comp=None, collect_every=0):
    """One run with an attack. comp: names of the compromised nodes (default: drawn from the seed).
       collect_every: every k-th monitor tick after the attack starts, record each local node's RF features and
       label (for training and evaluating the RF model)."""
    P3, P4, P6 = cfg["phase3"], cfg["phase4"], cfg["phase6"]
    flags = dict(POLICIES[policy], **(flags or {}))
    assert queue in QUEUES and attack in ATTACKS, (queue, attack)
    level = level or P4["run"]["level"]
    if hours is None:
        wd = P4["run"]["warmup_days"] if warm_days is None else warm_days
        nd = P4["run"]["days"] if days is None else days
        hours, warm_s = int(round((wd + nd) * 24)), wd * 86400.0
    start_hour = start_hour if start_hour is not None else P4["run"]["start_hour"]
    lk = P4["link"]
    if link is None:
        link = LinkModel(uptime, cfg["seed"], hours + 2, lk["step_s"], lk["mean_down_s"], lk["tod_factor"], start_hour, name)
    run = Run(cfg, name, policy, flags, link)
    run.rng_tie = random.Random(cfg["seed"] * 7919 + len(name) * 13 + sum(map(ord, policy)))
    run.queue, run.warm_s = queue, warm_s
    if comp is None:
        comp = compromised_nodes(cfg, n_comp) if attack != "none" else []
    att = Attack(cfg, attack, comp, warm_s)
    tmode = flags["trust"]
    alpha, tau, prior, th = P3["trust"]["alpha"], P3["trust"]["drift_tau_s"], P3["trust"]["drift_to"], P3["trust"]["threshold"]
    model = rf_model(cfg) if tmode == "rf" else None
    seed, monitor, sample = cfg["seed"], P4["monitor_s"], P4["sample_s"]
    end_ticks = hours * 3600.0 + 600.0
    fb_urg = set(P3["fallback_urgencies"])
    edges = [n for n in run.nodes if n.tier == "edge"]
    local = [n for n in run.nodes if n.cap is not None]
    idx = {n.name: i for i, n in enumerate(run.nodes)}
    hist = {n.name: History() for n in local}
    if tmode == "rf":
        for n in local:
            n.trust_t = float("inf")              # RF trust does not drift; it is recomputed every tick
    A = Counter()                                 # attack bookkeeping (measured period only)
    detect = {}                                   # compromised node -> seconds from attack start to first flag
    flag_ticks = Counter()
    samples = []
    revealed = {}                                 # compromised node -> time of its first bad observation
    benign = P6["benign_fault_rate"]
    tick_no = 0
    gen = p3.window_tasks(cfg, pool, split_of, P3["split"], level, start_hour, hours)
    heap, seq_ref = [], [0]
    heapq.heappush(heap, (monitor, 0, "tick", None))
    nxt = next(gen, None)
    pw = P4["power"]
    while nxt is not None or heap:
        if heap and (nxt is None or heap[0][0] <= nxt["arrival_s"]):
            t, _, kind, payload = heapq.heappop(heap)
            if kind == "tick":
                tick_no += 1
                down_mid = not run.link.up(t - monitor / 2.0)
                finished = []
                for n in run.nodes:
                    b0 = n.busy_time
                    if n.cap is not None and t > n.last_t:
                        for e in n.queue:                     # the tasks advance() is about to retire
                            if e["finish"] <= t and not e.get("stranded"):
                                finished.append((n, e))
                            else:
                                break
                    advance(cfg, n, t)
                    if down_mid:
                        n.busy_down += n.busy_time - b0
                # ---- observations of the tasks that finished on local nodes since the last tick
                for n, e in finished:
                    row, task = e["row"], e["task"]
                    bad, okind, res = 0, 0, "ok"
                    if att.active(n.name, e["finish"]):
                        res = att.outcome(seed, task["task_id"], idx[n.name])
                        if task["arrival_s"] >= warm_s:
                            A["on_attacker"] += 1
                            A[f"on_attacker_{task['urgency']}"] += 1
                        if res != "ok":
                            row["final_state"] = "DROPPED" if res == "dropped" else "WRONG_RESULT"
                            row["why"] = "attack:" + res
                            if res in ("dropped", "wrong_detected"):
                                bad, okind = 1, (2 if res == "dropped" else 1)
                                revealed.setdefault(n.name, t)
                    elif n.name in att.comp and t >= warm_s and task["arrival_s"] >= warm_s:
                        A["on_attacker_quiet"] += 1
                    if res == "ok" and benign > 0.0 and att.benign_fault(seed, task["task_id"], idx[n.name], benign):
                        row["final_state"], row["why"] = "DROPPED", "fault:benign"     # an ordinary glitch, no attack
                        bad, okind = 1, 2
                    hist[n.name].add(t, bad, okind, alpha)
                    if tmode == "ewma":
                        n.trust = p3.ewma_update(p3.current_trust(n, t, tau, prior), 1 - bad, alpha)
                        n.trust_t = max(n.trust_t, t)
                if tmode == "rf":
                    for n in local:
                        # the same forgiveness as EWMA: a node that gets no work drifts back toward full trust
                        # (tau 600 s), so it is tried again; without it a flagged honest node would never recover
                        hn = hist[n.name]
                        p_bad = rf_trust.predict(model, hn.features(t))
                        idle = 0.0 if hn.last_t is None else t - hn.last_t
                        n.trust = 1.0 - p_bad * math.exp(-idle / tau)
                if t >= warm_s:
                    for n in local:
                        tr = p3.current_trust(n, t, tau, prior)
                        if n.name in att.comp:
                            if tr < th and n.name not in detect:
                                detect[n.name] = t - warm_s
                        elif tr < th:
                            flag_ticks[n.name] += 1
                    flag_ticks["_ticks"] += 1
                    if collect_every and tick_no % collect_every == 0:
                        for n in local:
                            # label: 1 once a compromised node has shown a bad result, 0 for honest nodes; a
                            # compromised node that has not misbehaved yet cannot be told apart, so it is left out
                            y = (1 if n.name in revealed else -1) if n.name in att.comp else 0
                            if y < 0:
                                continue
                            samples.append({"x": hist[n.name].features(t), "y": y,
                                            "trust": round(p3.current_trust(n, t, tau, prior), 4),
                                            "ewma": round(hist[n.name].ewma, 4), "node": n.name,
                                            "active": int(att.active(n.name, t)), "t": t})
                if down_mid:
                    run.down_s += monitor
                now_up = run.link.up(t)
                if now_up:
                    run.up_s += monitor
                elif run.prev_up:
                    run.drops += 1
                strand_and_release(cfg, run, t, run.prev_up, now_up)
                run.prev_up = now_up
                for n in run.nodes:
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
            if not entry.online:
                row = task["row"] = TaskRow(task)
                row["final_state"], row["why"] = "LOST_POWER", "entry_edge_offline"
                run.rows.append(row)
                continue
        entry = task["entry"]
        node = rod = None
        fallback, why, pred_wait = False, [], ""
        if flags["mode"] == "score":
            ev = evaluate_x(cfg, run, entry, task, t)
            why = ev["why"]
            if ev["best"]:
                node, rod = ev["best"]
            elif ev["fallback"] and task["urgency"] in fb_urg:
                node, rod = ev["fallback"]
                fallback = True
            pred_wait = ev["wait"] if node is not None else ""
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
            "name": name, "policy": policy, "hours": hours, "level": level, "trace": [], "uptime": uptime,
            "flags": flags, "warm_s": warm_s, "snap": run.snap, "down_s": run.down_s, "cfg": cfg,
            "queue": queue, "diag": run.diag, "attack": attack, "comp": sorted(att.comp), "A": A,
            "detect": detect, "flag_ticks": flag_ticks, "samples": samples}


def summarize6(res):
    """sim5's measurements, with wrong and dropped results counted as missed, plus the attack measurements."""
    out = summarize4(res)
    warm = res["warm_s"]
    rows = [r for r in res["rows"] if r["arrival_s"] >= warm]
    for u in ("U1", "U2", "U3"):
        allowed = [r for r in rows if r["urgency"] == u and r["auth"] == "OK"]
        bad = sum(1 for r in allowed if r["final_state"] in BAD_STATES)
        missed = sum(1 for r in allowed if r["final_state"] in MISS_STATES)
        out[f"{u}_deadline_missed"] = out[f"{u}_missed"]          # sim5's count (late, unplaced, lost)
        out[f"{u}_bad"] = bad
        out[f"{u}_missed"] = missed
        out[f"{u}_miss_rate"] = round(missed / len(allowed), 5) if allowed else 0
    why = Counter(r["why"] for r in rows if r["final_state"] in BAD_STATES)
    out["wrong_detected"] = why["attack:wrong_detected"]
    out["wrong_silent"] = why["attack:wrong_silent"]
    out["dropped"] = why["attack:dropped"]
    out["bad_total"] = out["wrong_detected"] + out["wrong_silent"] + out["dropped"]          # caused by the attack
    out["benign_faults"] = why["fault:benign"]
    A, comp = res["A"], res["comp"]
    out["attack"], out["n_comp"], out["comp_nodes"] = res["attack"], len(comp), "+".join(comp)
    out["trust_model"] = res["flags"]["trust"]
    out["on_attacker"] = A["on_attacker"]
    out["on_attacker_U1"] = A["on_attacker_U1"]
    out["on_attacker_quiet"] = A["on_attacker_quiet"]
    placed_local = out["on_edge"] + out["on_fog"] + out["bad_total"] + out["benign_faults"]
    out["on_attacker_share"] = round(A["on_attacker"] / placed_local, 5) if placed_local else 0
    measure = res["hours"] * 3600.0 - res["warm_s"]
    det = res["detect"]
    out["detected_nodes"] = len(det)
    out["detect_mean_s"] = round(sum(det.values()) / len(det), 1) if det else ""
    # a compromised node never flagged counts as detected at the end of the run (an upper bound is not known)
    out["detect_time_capped_s"] = round(sum(det.get(n, measure) for n in comp) / len(comp), 1) if comp else ""
    ft = res["flag_ticks"]
    honest = [n for n in ("Edge1", "Edge2", "Edge3", "Fog1", "Fog2", "Fog3") if n not in comp]
    out["false_flag_share"] = round(sum(ft[n] for n in honest) / (len(honest) * ft["_ticks"]), 5) if ft["_ticks"] else 0
    return out
