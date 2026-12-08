"""Trains the Random Forest trust model and checks it on held-out seeds (config: "phase6" -> "rf").

    python train_rf.py            about 15-20 minutes

1. Runs the simulator with attacks on the training seeds (101-105) and the validation seeds (201-205), with the
   proposed method using EWMA trust and with trust switched off, and records every local node's behaviour features
   every 2 minutes, labelled compromised or not.
2. Trains the forest on the training seeds only.
3. Checks it on the validation seeds (never seen in training), next to EWMA trust used as a detector.
Writes data/phase6/rf_model.json (used by sim6 for the 'proposed_rf' method), rf_validation.csv,
rf_feature_importance.csv and rf_training_rows.csv.
"""
import concurrent.futures
import csv
import os
import random
import time

import phase3_sim as p3
import rf_trust
import sim5
import sim6

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "phase6")
_G = {}


def _init_worker():
    cfg = sim5.load_cfg4()
    pool, split_of = p3.prepare(cfg)
    _G.update(cfg=cfg, pool=pool, split_of=split_of)


def _job(j):
    cfg = dict(_G["cfg"])
    cfg["seed"] = j["seed"]
    R = cfg["phase6"]["run"]
    name = f"{j['level']}-{int(round(j['uptime'] * 100))}-s{j['seed']}"
    res = sim6.run_scenario6(cfg, _G["pool"], _G["split_of"], name=name, policy=j["policy"], uptime=j["uptime"],
                             level=j["level"], warm_days=R["warmup_days"], days=R["days"], queue=cfg["phase6"]["c2"]["queue"],
                             attack=j["attack"], n_comp=j["n_comp"], collect_every=cfg["phase6"]["rf"]["collect_every_ticks"])
    for s in res["samples"]:
        s.update(seed=j["seed"], attack=j["attack"], policy=j["policy"], level=j["level"])
    return j, res["samples"]


def jobs_for(cfg, seeds):
    P6, rf = cfg["phase6"], cfg["phase6"]["rf"]
    cyc = rf["n_compromised_train"]
    return [{"seed": s, "n_comp": cyc[i % len(cyc)], "attack": a, "level": lv, "uptime": up, "policy": pol}
            for i, s in enumerate(seeds) for a in P6["c2"]["attacks"] for lv, up in P6["c2"]["cells"]
            for pol in rf["data_policies"]]


def collect(cfg, jobs, label):
    workers = min(cfg["phase6"]["workers"] or max(1, (os.cpu_count() or 2) - 1), len(jobs))
    print(f"{label}: {len(jobs)} runs on {workers} workers", flush=True)
    rows, t0 = [], time.time()
    jobs = sorted(jobs, key=lambda j: j["level"] != "high")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for i, (j, smp) in enumerate(ex.map(_job, jobs), 1):
            rows += smp
            el = time.time() - t0
            print(f"  [{i}/{len(jobs)}] seed {j['seed']} {j['attack']:<6} {j['level']:<6} {j['policy']:<18} "
                  f"{len(smp)} rows (about {el / i * (len(jobs) - i) / 60:.0f} min left)", flush=True)
    return rows


def evaluate(model, rows, thr_p):
    """RF and EWMA as detectors of compromised nodes, on the same rows."""
    y = [r["y"] for r in rows]
    p_rf = [rf_trust.predict(model, r["x"]) for r in rows]
    p_ew = [1.0 - r["ewma"] for r in rows]
    out = []
    for name, sc in (("RF", p_rf), ("EWMA", p_ew)):
        c = rf_trust.confusion(y, sc, thr_p)
        out.append({"detector": name, "rows": len(y), "positives": sum(y), "pr_auc": rf_trust.average_precision(y, sc),
                    "recall": c["recall"], "precision": c["precision"], "false_positive_rate": c["fpr"]})
    return out, p_rf


def main():
    cfg = sim5.load_cfg4()
    rf = cfg["phase6"]["rf"]
    os.makedirs(OUT, exist_ok=True)
    thr_p = 1.0 - cfg["phase3"]["trust"]["threshold"]           # trust below 0.6 <=> P(compromised) above 0.4
    train_rows = collect(cfg, jobs_for(cfg, rf["train_seeds"]), "training seeds")
    rng = random.Random(rf["seed"])
    pos = [r for r in train_rows if r["y"] == 1]
    neg = [r for r in train_rows if r["y"] == 0]
    k = rf["max_rows_per_class"]
    pos, neg = rng.sample(pos, min(k, len(pos))), rng.sample(neg, min(k, len(neg)))
    data = pos + neg
    del train_rows
    rng.shuffle(data)
    print(f"training on {len(data)} rows ({len(pos)} compromised, {len(neg)} honest) ...", flush=True)
    t0 = time.time()
    model = rf_trust.train([r["x"] for r in data], [r["y"] for r in data], n_trees=rf["n_trees"], max_depth=rf["max_depth"],
                           min_leaf=rf["min_leaf"], seed=rf["seed"])
    rf_trust.save(model, os.path.join(BASE, rf["model_file"]))
    print(f"trained in {time.time() - t0:.0f} s; saved {rf['model_file']}", flush=True)
    with open(os.path.join(OUT, "rf_training_rows.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rf_trust.FEATURES + ["compromised", "seed", "attack", "policy", "level", "node"])
        for r in data:
            w.writerow([round(v, 5) for v in r["x"]] + [r["y"], r["seed"], r["attack"], r["policy"], r["level"], r["node"]])
    val_rows = collect(cfg, jobs_for(cfg, rf["val_seeds"]), "validation seeds")
    res = []
    for att in ["all"] + cfg["phase6"]["c2"]["attacks"]:
        sub = val_rows if att == "all" else [r for r in val_rows if r["attack"] == att]
        ev, _ = evaluate(model, sub, thr_p)
        for e in ev:
            res.append(dict(attack=att, threshold_p=thr_p, **e))
    with open(os.path.join(OUT, "rf_validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    imp = rf_trust.importance(model)
    with open(os.path.join(OUT, "rf_feature_importance.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "share_of_splits"])
        for k_, v in sorted(imp.items(), key=lambda x: -x[1]):
            w.writerow([k_, round(v, 4)])
    print("\nVALIDATION SEEDS (never used in training): detecting compromised nodes")
    print(f"{'attack':<7} {'detector':<6} {'PR-AUC':>7} {'recall':>7} {'precision':>9} {'false pos.':>10}")
    for r in res:
        print(f"{r['attack']:<7} {r['detector']:<6} {r['pr_auc']:7.3f} {r['recall']:7.3f} {r['precision']:9.3f} {r['false_positive_rate']:10.4f}")
    print("\nMost used features:", ", ".join(f"{k_} {v:.0%}" for k_, v in sorted(imp.items(), key=lambda x: -x[1])[:5]))
    print("Files written to", OUT)


if __name__ == "__main__":
    main()
