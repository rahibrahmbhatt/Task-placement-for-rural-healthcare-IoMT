"""Runs the checks asked for after the pilot (config: "phase5").

   python run_checks.py                 all experiments: main, then u1_link, then speed_sweep
   python run_checks.py main            one experiment only
   python run_checks.py --quick         a 2-seed, 1-day trial of 'main' (a few minutes), written to a separate file

Every finished run is appended at once to data/phase5/runs.jsonl, so the script can be stopped and started
again: runs already in the file are skipped. Then run analyse_checks.py to build the tables.
"""
import concurrent.futures
import copy
import json
import os
import sys
import time

import phase3_sim as p3
import sim5

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "phase5")
_G = {}


def apply_variant(cfg, var):
    """A copy of the config with one experiment variant applied."""
    c = copy.deepcopy(cfg)
    if "speeds" in var:
        e, f, cl = var["speeds"]
        c["speed_work_units_per_s"] = {"edge": e, "fog": f, "cloud": cl}
    if "alert_check_privacy" in var:
        c["phase2"]["privacy_by_type"]["alert_check"] = dict(var["alert_check_privacy"])
    if "mean_down_s" in var:
        c["phase4"]["link"]["mean_down_s"] = var["mean_down_s"]
    return c


def job_key(j):
    return "|".join(str(j[k]) for k in ("exp", "variant", "level", "uptime", "policy", "queue", "seed"))


def build_jobs(cfg, exps, quick=False):
    P5 = cfg["phase5"]
    seeds = P5["seeds"][:2] if quick else P5["seeds"]
    jobs = []
    for name in exps:
        ex = P5["experiments"][name]
        days = 1 if quick else ex.get("days", P5["run"]["days"])
        for vname, var in ex["variants"].items():
            for level, up in ex["cells"]:
                for pol in ex["policies"]:
                    if level in ex.get("limit_policies", {}) and pol not in ex["limit_policies"][level]:
                        continue
                    for q in ex["queues"]:
                        if q != "fcfs" and pol in ex.get("fcfs_only", []):
                            continue
                        for s in seeds:
                            jobs.append({"exp": name, "variant": vname, "var": var, "level": level, "uptime": up,
                                         "policy": pol, "queue": q, "seed": s, "warm_days": P5["run"]["warmup_days"],
                                         "days": days})
    return jobs


def _init_worker():
    cfg = sim5.load_cfg4()
    pool, split_of = p3.prepare(cfg)
    _G.update(cfg=cfg, pool=pool, split_of=split_of)


def _job(j):
    t0 = time.time()
    cfg = apply_variant(_G["cfg"], j["var"])
    cfg["seed"] = j["seed"]
    # the run name seeds the link, so it is the same for every method and queue of a cell: runs are paired
    name = f"{j['level']}-{int(round(j['uptime'] * 100))}-s{j['seed']}"
    res = sim5.run_scenario4(cfg, _G["pool"], _G["split_of"], name=name, policy=j["policy"], uptime=j["uptime"],
                             level=j["level"], warm_days=j["warm_days"], days=j["days"], queue=j["queue"],
                             shadow=(j["policy"] == "proposed"))
    s = sim5.summarize4(res)
    s.update({k: j[k] for k in ("exp", "variant", "seed", "days")})
    s["speeds"] = "{edge}:{fog}:{cloud}".format(**cfg["speed_work_units_per_s"])
    s["key"] = job_key(j)
    s["run_s"] = round(time.time() - t0, 1)
    return s


def main():
    cfg = sim5.load_cfg4()
    quick = "--quick" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(cfg["phase5"]["experiments"])
    if quick:
        names = ["main"]
    jobs = build_jobs(cfg, names, quick)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "runs_quick.jsonl" if quick else "runs.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}
    todo = [j for j in jobs if job_key(j) not in done]
    # long runs first, so the last minutes are not spent waiting for one stress run
    weight = {"stress": 3, "high": 2}
    todo.sort(key=lambda j: -weight.get(j["level"], 1) * j["days"])
    workers = min(cfg["phase5"]["workers"] or max(1, (os.cpu_count() or 2) - 1), max(1, len(todo)))
    print("NOTE:", cfg["speeds_status"])
    print(f"{len(jobs)} runs in {names}; {len(jobs) - len(todo)} already done; running {len(todo)} on {workers} workers")
    print("Results are appended to", path, flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex, open(path, "a") as f:
        futs = [ex.submit(_job, j) for j in todo]
        for i, fu in enumerate(concurrent.futures.as_completed(futs), 1):
            s = fu.result()
            f.write(json.dumps(s) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] {s['exp']:<11} {s['variant']:<24} {s['level']:<6} {s['target_uptime']:.2f} "
                  f"{s['policy']:<16} {s['queue']:<8} seed {s['seed']}: U1 miss {s['U1_miss_rate']:.2%} "
                  f"({s['run_s']:.0f} s; about {el / i * (len(todo) - i) / 60:.0f} min left)", flush=True)
    print("Done. Now run: python analyse_checks.py")


if __name__ == "__main__":
    main()
