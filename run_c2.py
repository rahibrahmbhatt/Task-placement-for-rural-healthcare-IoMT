"""Runs the C2 experiment: placement under attack (config: "phase6" -> "c2").

    python train_rf.py           first (makes data/phase6/rf_model.json)
    python run_c2.py             all runs (about 1 to 1.5 hours)
    python run_c2.py --quick     a short trial: 3 seeds, a few minutes, written to a separate file

On each seed 0, 1 or 2 local nodes are compromised (in turn over the 20 seeds). Seeds with 0 compromised nodes are
run once (no attack); the others once per attack type (wrong, drop, onoff). Every method runs on every seed with
priority queues, so all comparisons are paired. Each finished run is appended to data/phase6/c2_runs.jsonl at
once, so the script can be stopped and started again. Then run analyse_c2.py.
"""
import concurrent.futures
import json
import os
import sys
import time

import phase3_sim as p3
import sim5
import sim6

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "phase6")
_G = {}


def job_key(j):
    return "|".join(str(j[k]) for k in ("attack", "n_comp", "level", "uptime", "policy", "seed", "days"))


def build_jobs(cfg, quick=False):
    P6 = cfg["phase6"]
    c2 = P6["c2"]
    seeds = P6["seeds"]
    jobs = []
    for s in seeds:
        n = sim6.n_compromised_for(cfg, s, seeds)
        if quick and s not in seeds[:3]:
            continue
        for att in (["none"] if n == 0 else c2["attacks"]):
            for level, up in c2["cells"] + c2.get("extra_cells", []):     # extra: medium load at 60%, so load
                                                                             # and link uptime can be compared apart
                for pol in c2["policies"]:
                    jobs.append({"attack": att, "n_comp": n, "level": level, "uptime": up, "policy": pol, "seed": s,
                                 "warm_days": P6["run"]["warmup_days"], "days": 0.5 if quick else P6["run"]["days"]})
    return jobs


def _init_worker():
    cfg = sim5.load_cfg4()
    pool, split_of = p3.prepare(cfg)
    _G.update(cfg=cfg, pool=pool, split_of=split_of)


def _job(j):
    t0 = time.time()
    cfg = dict(_G["cfg"])
    cfg["seed"] = j["seed"]
    name = f"{j['level']}-{int(round(j['uptime'] * 100))}-s{j['seed']}"       # same link for every method: paired
    res = sim6.run_scenario6(cfg, _G["pool"], _G["split_of"], name=name, policy=j["policy"], uptime=j["uptime"],
                             level=j["level"], warm_days=j["warm_days"], days=j["days"], queue=cfg["phase6"]["c2"]["queue"],
                             attack=j["attack"], n_comp=j["n_comp"])
    s = sim6.summarize6(res)
    s.update(seed=j["seed"], days=j["days"], key=job_key(j), run_s=round(time.time() - t0, 1))
    return s


def main():
    cfg = sim5.load_cfg4()
    quick = "--quick" in sys.argv
    if not os.path.exists(os.path.join(BASE, cfg["phase6"]["rf"]["model_file"])):
        print("No RF model yet: run  python train_rf.py  first.")
        return
    jobs = build_jobs(cfg, quick)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "c2_runs_quick.jsonl" if quick else "c2_runs.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}
    todo = [j for j in jobs if job_key(j) not in done]
    todo.sort(key=lambda j: j["level"] != "high")                  # long runs first
    workers = min(cfg["phase6"]["workers"] or max(1, (os.cpu_count() or 2) - 1), max(1, len(todo)))
    print("NOTE:", cfg["speeds_status"])
    print(f"{len(jobs)} runs; {len(jobs) - len(todo)} already done; running {len(todo)} on {workers} workers")
    print("Results are appended to", path, flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex, open(path, "a") as f:
        futs = [ex.submit(_job, j) for j in todo]
        for i, fu in enumerate(concurrent.futures.as_completed(futs), 1):
            s = fu.result()
            f.write(json.dumps(s) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] {s['attack']:<6} {s['n_comp']} bad nodes  {s['level']:<6} {s['target_uptime']:.2f} "
                  f"{s['policy']:<18} seed {s['seed']}: U1 failed {s['U1_miss_rate']:.2%}, bad results {s['bad_total']} "
                  f"({s['run_s']:.0f} s; about {el / i * (len(todo) - i) / 60:.0f} min left)", flush=True)
    print("Done. Now run: python analyse_c2.py" + (" c2_runs_quick.jsonl" if quick else ""))


if __name__ == "__main__":
    main()
