import hashlib
import os
import simulator

BASE = os.path.dirname(os.path.abspath(__file__))


def digest(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


a = simulator.run(log_path=os.path.join(BASE, "logs", "run_a.csv"))
b = simulator.run(log_path=os.path.join(BASE, "logs", "run_b.csv"))

with open(a) as f:
    text = f.read()

checks = {
    "same seed gives identical log": digest(a) == digest(b),
    "task CREATED logged": "CREATED" in text,
    "task passed Edge, Fog and Cloud": all(n in text for n in ["Edge1", "Fog1", "Cloud1"]),
    "task COMPLETED logged": "COMPLETED" in text,
}
for name, ok in checks.items():
    print("PASS" if ok else "FAIL", "-", name)