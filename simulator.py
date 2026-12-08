import csv
import json
import os
import random

BASE = os.path.dirname(os.path.abspath(__file__))


class Logger:
    """Stores every event; written to a CSV file at the end."""
    def __init__(self):
        self.rows = []

    def log(self, t, task_id, event, node, detail=""):
        self.rows.append([f"{t:.6f}", task_id, event, node, detail])

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sim_time_s", "task_id", "event", "node", "detail"])
            w.writerows(self.rows)


class Node:
    def __init__(self, name, tier, speed):
        self.name = name
        self.tier = tier
        self.speed = speed          # work units per second
        self.busy_until = 0.0       # simple one-task-at-a-time queue

    def process(self, arrive_t, work_units):
        start = max(arrive_t, self.busy_until)
        finish = start + work_units / self.speed
        self.busy_until = finish
        return start, finish


def build_world(cfg):
    sp = cfg["speed_work_units_per_s"]
    edges = [Node(f"Edge{i+1}", "edge", sp["edge"]) for i in range(cfg["edge_nodes"])]
    fogs = [Node(f"Fog{i+1}", "fog", sp["fog"]) for i in range(cfg["fog_nodes"])]
    clouds = [Node(f"Cloud{i+1}", "cloud", sp["cloud"]) for i in range(cfg["cloud_nodes"])]
    # sensors: S1, S2, ... assigned to edges in order
    sensors = {}
    n = 1
    for e in edges:
        for _ in range(cfg["sensors_per_edge"]):
            sensors[f"S{n}"] = e
            n += 1
    return edges, fogs, clouds, sensors


def run(config_path=None, log_path=None):
    config_path = config_path or os.path.join(BASE, "config.json")
    log_path = log_path or os.path.join(BASE, "logs", "phase1_run.csv")

    with open(config_path) as f:
        cfg = json.load(f)

    rng = random.Random(cfg["seed"])          # ALL randomness uses this
    edges, fogs, clouds, sensors = build_world(cfg)
    log = Logger()
    ft = cfg["fake_task"]
    tid = ft["task_id"]
    d = cfg["link_delay_s"]

    log.log(0.0, "-", "WORLD_BUILT", "-",
            f"edges={len(edges)} fogs={len(fogs)} clouds={len(clouds)} "
            f"sensors={len(sensors)} roles={'|'.join(cfg['roles'])} seed={cfg['seed']}")

    # 1) Task created at the sensor
    t = 0.0
    edge = sensors[ft["sensor"]]
    log.log(t, tid, "CREATED", ft["sensor"],
            f"role={ft['role']} urgency={ft['urgency']} privacy={ft['privacy']} size_kb={ft['size_kb']}")

    # 2) Sensor -> Edge
    t += rng.uniform(*d["sensor_edge"])
    log.log(t, tid, "ARRIVED", edge.name)

    # 3) Edge: identity check (placeholder in Phase 1) + processing
    ok = ft["role"] in cfg["roles"]
    log.log(t, tid, "AUTH_CHECK", edge.name, "allowed" if ok else "denied")
    if not ok:
        log.log(t, tid, "DROPPED", edge.name, "unknown role")
        log.save(log_path)
        return log_path
    start, t = edge.process(t, ft["work_units_edge"])
    log.log(start, tid, "START", edge.name)
    log.log(t, tid, "FINISH", edge.name)

    # 4) Edge -> Fog (placeholder decision: Fog1)
    fog = fogs[0]
    log.log(t, tid, "PLACEMENT_DECISION", edge.name, f"send to {fog.name} (Phase 1 placeholder)")
    t += rng.uniform(*d["edge_fog"])
    log.log(t, tid, "ARRIVED", fog.name)
    start, t = fog.process(t, ft["work_units_fog"])
    log.log(start, tid, "START", fog.name)
    log.log(t, tid, "FINISH", fog.name)

    # 5) Fog -> Cloud
    cloud = clouds[0]
    log.log(t, tid, "PLACEMENT_DECISION", fog.name, f"send to {cloud.name} (Phase 1 placeholder)")
    t += rng.uniform(*d["fog_cloud"])
    log.log(t, tid, "ARRIVED", cloud.name)
    start, t = cloud.process(t, ft["work_units_cloud"])
    log.log(start, tid, "START", cloud.name)
    log.log(t, tid, "FINISH", cloud.name)
    log.log(t, tid, "COMPLETED", cloud.name, f"end_to_end_s={t:.6f}")

    log.save(log_path)
    return log_path


if __name__ == "__main__":
    path = run()
    print("Log written to:", path)
    with open(path) as f:
        print(f.read())