# Adaptive Anxiety Intervention Recommender — DSW-UCB

Reproduces Tables 2-4 and Figures 2-7 of the manuscript.

## Proposed model
DSW-UCB (Discounted Sliding Window UCB) — window + discounting, NO relevance filtering.
Relevance filtering (soft and hard) is included ONLY as an ablation baseline, not as the proposed model:
it did not improve performance in this simulator, so it was demoted from the proposed method to a baseline.

## Baselines
FH-UCB, SW-UCB, DUCB, Epsilon-Greedy, DSW-RF (soft, ablation), DSW-HardRF (ablation).

## Key finding (honest)
- DSW-UCB beats FH-UCB: +8.7% reward, -29.9% regret (single shift, N=750).
- Epsilon-Greedy beats DSW-UCB in this low-noise, single-flip simulator (818.55 vs 766.58 reward).
  Epsilon-Greedy achieved the highest reward in this low-noise, single-flip simulator.
  DSW-UCB was the best among the UCB-family models, and it was substantially better than
  full-history UCB. The simulator favours heavy exploitation, which explains Epsilon-Greedy's advantage.

## Configuration (identical in manuscript, code, and figure captions)
- 100 runs x 1,000 steps, seed 42, shared context sequence per run
- Reporting / optimal window: N = 750 (minimum regret in sweep N = 50,100,200,300,400,500,750,1000; plateau 500-1000)
- gamma = 0.99, C = 1.0, R_prior = 5, N_prior = 10
- Relevance (ablation baselines only): alpha=0.5, beta=0.3, gamma_w=0.2, tau=0.3, w_min=0.15
- SW-UCB baseline window: N = 100 (original specification; disclosed in manuscript Sec. 2.4.2)

## Run
```
python run_full_experiment.py   # Tables 2-4
python generate_figures.py     # Figures 2-7
python DSW_UCB_RF_FIXED.py     # single-file demo
```

## Files
- DSW_UCB_RF_FIXED.py — fixed model (soft gating, own-regret path, measured T80/T95)
- run_full_experiment.py — full experiment, Tables 2-4
- generate_figures.py — Figures 2-7
- figures/ — Figures 2-7 (N=750)
- data/ — trajectories.npz, per_shift.json
