# Secure, Connectivity- and Energy-Aware Task Placement for Rural Healthcare IoMT

Rahi Brahmbhatt (2023A7PS0329U), Hana Rawther (2023A7PS0356U) · BITS Pilani Dubai Campus

Decides where each health-monitoring task runs (Edge, Fog or Cloud) so urgent alerts finish on time, private data
stays local and hacked nodes are avoided, even when the rural Cloud link keeps dropping.
Network, battery and attacks are **simulated**; patient data is from PhysioNet BIDMC.

## Model

    t̂ = d + Ŵ + w/s                                    expected finish time
    RoD_t = 1 − Φ((D_left − t̂)/σ),  σ = κ(Ŵ + w/s) + σ_d + σ_min
    RoD_l = 1 − e^(−λ(t̂ + d))                          Cloud link drop risk
    RoD   = 1 − (1 − RoD_t)(1 − RoD_p)(1 − RoD_l)      node allowed if RoD ≤ 1 − p_U (0.9 / 0.8 / 0.5 for U1 / U2 / U3)
    S = T^γ · [w_s·s/s_max + w_l(1 − min(1, Ŵ/D)) + w_d(1 − RoD) + w_b·b] / Σw    placement score, γ = 2
    P1 or U1 task: node excluded if T < 0.6             hard trust rule
    T_(k+1) = α·o_k + (1 − α)·T_k,  α = 0.1             EWMA trust
    T_RF = 1 − p_RF·e^(−t_idle/τ)                        Random Forest trust (9 behaviour features)

## Main results (20 paired seeds per setting)

| Result | Value |
|---|---|
| U1 failures under attack, no trust → RF trust (60% uptime, medium / high load) | 7.3% → 1.4% / 7.7% → 1.5% |
| Privacy violations | 0 |
| Attacker time caught by RF trust (EWMA) | 93% (52%) |
| Tasks lost to flat batteries, with / without battery term | 0 / about 3 a day |

## Files

- `config.json`: all parameters and seeds
- `phase2_tasks.py`: tasks from BIDMC · `models.py`: link and solar models
- `sim5.py`, `sim6.py`: simulator (`sim6` adds attacks and trust) · `rf_trust.py`: Random Forest
- `data/phase5`, `data/phase6`: runs, summaries and `results*.md`
- `poster/`: poster

## Run (plain Python 3)

```
python download_numerics.py
python phase2_tasks.py
python run_checks.py
python analyse_checks.py
python train_rf.py
python run_c2.py
python analyse_c2.py
