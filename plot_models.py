import csv
import os

import matplotlib
matplotlib.use("Agg")                       # only save the pictures, do not open a window
import matplotlib.pyplot as plt

import sim4
from models import LinkModel

BASE = os.path.dirname(os.path.abspath(__file__))
cfg = sim4.load_cfg4()
P4 = cfg["phase4"]
out = os.path.join(BASE, cfg["phase2"]["data_dir"], "phase4")
os.makedirs(os.path.join(out, "plots"), exist_ok=True)
lk, start = P4["link"], P4["run"]["start_hour"]

# ---- Plot 1: the link over one simulated day, for the three uptime levels (seed 1)
fig, axes = plt.subplots(len(lk["uptimes"]), 1, figsize=(10, 5), sharex=True)
for ax, u in zip(axes, lk["uptimes"]):
    link = LinkModel(u, 1, 26, lk["step_s"], lk["mean_down_s"], lk["tod_factor"], start, "plot")
    n = int(24 * 3600 // lk["step_s"])
    xs = [k * lk["step_s"] / 3600.0 for k in range(n)]
    ys = [1 if link.states[k] else 0 for k in range(n)]
    ax.fill_between(xs, ys, step="post", color="#2F4B5C", alpha=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["DOWN", "UP"])
    ax.set_ylabel(f"{u:.0%} target")
    ax.text(0.99, 0.55, f"this day: {sum(ys) / len(ys):.0%} up", transform=ax.transAxes, ha="right", fontsize=9)
axes[-1].set_xlabel("Hour of the simulated day")
axes[0].set_title("Link state over one simulated day (two-state Markov model with a time-of-day pattern)")
axes[-1].set_xlim(0, 24)
plt.tight_layout()
plt.savefig(os.path.join(out, "plots", "plot_link_state.png"), dpi=150)
plt.close()

# ---- Plot 2: solar curve and battery charge of every local node over one day (proposed method, 60% uptime)
path = os.path.join(out, "phase4_timeseries_uptime60.csv")
if not os.path.exists(path):
    raise SystemExit("Run sim4.py (or run_quick.py) first: it writes the time series that this plot needs.")
rows = [r for r in csv.DictReader(open(path))]
day0 = 86400 if max(int(r["t_s"]) for r in rows) >= 172800 else 0           # the day after the warm-up day
rows = [r for r in rows if day0 <= int(r["t_s"]) < day0 + 86400]
t = [(int(r["t_s"]) - day0) / 3600.0 for r in rows]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
a1.plot(t, [float(r["solar_fog_w"]) for r in rows], color="#C77D0A")
a1.set_ylabel("Solar power of a Fog panel (W)")
a1.set_title("Solar curve and battery charge over one simulated day (proposed method, 60% uptime)")
for name in ("Edge1", "Edge2", "Edge3", "Fog1", "Fog2", "Fog3"):
    a2.plot(t, [100 * float(r[f"soc_{name}"]) for r in rows], label=name)
a2.set_ylabel("Battery charge (%)")
a2.set_xlabel("Hour of the simulated day")
a2.set_ylim(0, 105)
a2.legend(ncol=6, fontsize=8, loc="lower center")
a2.set_xlim(0, 24)
plt.tight_layout()
plt.savefig(os.path.join(out, "plots", "plot_solar_battery.png"), dpi=150)
plt.close()
print("Plots saved in", os.path.join(out, "plots"))
