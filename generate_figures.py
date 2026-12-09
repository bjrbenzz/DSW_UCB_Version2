
import numpy as np, random, math, time, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque
import sys
sys.path.insert(0, "/mnt/data")
# Import helpers from run_full_experiment without running main
import importlib.util
spec = importlib.util.spec_from_file_location("exp", "/mnt/data/run_full_experiment.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)
Agent = exp.Agent
SUGGESTIONS = exp.SUGGESTIONS
CONTEXTS = exp.CONTEXTS
CTX_TO_IDX = exp.CTX_TO_IDX
NS_CTX = exp.NS_CTX
simulate_feedback = exp.simulate_feedback
optimal_name_and_reward = exp.optimal_name_and_reward

os.makedirs("/mnt/data/figures_fixed", exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.grid':True,'grid.alpha':0.3,'figure.dpi':300,'savefig.dpi':300})

MODELS = ['FH-UCB','SW-UCB','DUCB','Epsilon-Greedy','DSW-noRF','DSW-hardRF','DSW-RF']
COLORS = {'FH-UCB':'#1f4e79','SW-UCB':'#7f7f7f','DUCB':'#9467bd','Epsilon-Greedy':'#d62728','DSW-noRF':'#2ca02c','DSW-hardRF':'#ff7f0e','DSW-RF':'#111111'}
STYLES = {'FH-UCB':'-','SW-UCB':'--','DUCB':':','Epsilon-Greedy':'-.','DSW-noRF':'--','DSW-hardRF':'-','DSW-RF':'-'}

def run_with_trajectories(mode, num_runs=100, steps=1000, window=100):
    random.seed(42); np.random.seed(42)
    shifts=[250] if mode=='single' else [250,500,750]
    # trajectories: mean per step
    cum_reward_path={m:np.zeros(steps) for m in MODELS}
    regret_path={m:np.zeros(steps) for m in MODELS}
    opt_path={m:np.zeros(steps) for m in MODELS}
    per_run_cum={m:[] for m in MODELS}
    recovery={m:{'T80':[],'T95':[]} for m in MODELS}
    # per-shift recovery for bar plots
    per_shift_T80={m:{s:[] for s in shifts} for m in MODELS}
    per_shift_T95={m:{s:[] for s in shifts} for m in MODELS}
    for run in range(num_runs):
        agents={m:Agent(m, window=window if 'DSW' in m else 100) for m in MODELS}
        ctx_seq=[random.choice(CONTEXTS) for _ in range(steps)]
        cum={m:0.0 for m in MODELS}; reg={m:0.0 for m in MODELS}
        cum_arr={m:np.zeros(steps) for m in MODELS}; reg_arr={m:np.zeros(steps) for m in MODELS}; opt_arr={m:np.zeros(steps) for m in MODELS}
        track={m:{s:{'buf':deque(maxlen=20),'T80':None,'T95':None} for s in shifts} for m in MODELS}
        for step in range(1, steps+1):
            ctx=ctx_seq[step-1]; ci=CTX_TO_IDX[ctx]
            opt_name, opt_reward = optimal_name_and_reward(ctx, step, mode)
            for m in MODELS:
                ag=agents[m]
                rec=ag.recommend(ci, step)
                rec_name=SUGGESTIONS[rec]
                reward, expf, eng, imp = simulate_feedback(rec_name, ctx, step, mode)
                ag.update(rec, ci, reward, expf, eng, imp, step)
                cum[m]+=reward; reg[m]+=(opt_reward-reward)
                cum_arr[m][step-1]=cum[m]; reg_arr[m][step-1]=reg[m]
                opt_arr[m][step-1]= 1.0 if rec_name==opt_name else 0.0
                for s in shifts:
                    if step>s and ctx==NS_CTX:
                        if mode=='single': new_opt='Progressive_Muscle_Relaxation'
                        else:
                            idx=shifts.index(s); new_opt='Progressive_Muscle_Relaxation' if idx%2==0 else 'Deep_Breathing'
                        buf=track[m][s]['buf']; buf.append(1.0 if rec_name==new_opt else 0.0)
                        if len(buf)==20:
                            rate=sum(buf)/20
                            if rate>=0.80 and track[m][s]['T80'] is None: track[m][s]['T80']=step-s
                            if rate>=0.95 and track[m][s]['T95'] is None: track[m][s]['T95']=step-s
        for m in MODELS:
            cum_reward_path[m]+=cum_arr[m]/num_runs
            regret_path[m]+=reg_arr[m]/num_runs
            opt_path[m]+=opt_arr[m]/num_runs
            per_run_cum[m].append(cum[m])
            for s in shifts:
                per_shift_T80[m][s].append(track[m][s]['T80'] if track[m][s]['T80'] is not None else steps-s)
                per_shift_T95[m][s].append(track[m][s]['T95'] if track[m][s]['T95'] is not None else steps-s)
        if (run+1)%20==0: print(f"  {mode} run {run+1}/{num_runs}", flush=True)
    # average per-shift
    avg_shift_T80={m:{s:float(np.mean(v)) for s,v in per_shift_T80[m].items()} for m in MODELS}
    avg_shift_T95={m:{s:float(np.mean(v)) for s,v in per_shift_T95[m].items()} for m in MODELS}
    return {'cum':cum_reward_path,'reg':regret_path,'opt':opt_path,'per_run':per_run_cum,'shift_T80':avg_shift_T80,'shift_T95':avg_shift_T95}

print("Running SINGLE-SHIFT trajectories (100 runs)...", flush=True)
single = run_with_trajectories('single', 100, 1000, 750)
print("Running MULTI-SHIFT trajectories (100 runs)...", flush=True)
multi = run_with_trajectories('multi', 100, 1000, 750)

# Save numeric data for reproducibility
np.savez("/mnt/data/figures_fixed/trajectories.npz",
  steps=np.arange(1,1001),
  **{f"single_cum_{m}":single['cum'][m] for m in MODELS},
  **{f"single_reg_{m}":single['reg'][m] for m in MODELS},
  **{f"single_opt_{m}":single['opt'][m] for m in MODELS},
  **{f"multi_cum_{m}":multi['cum'][m] for m in MODELS},
  **{f"multi_reg_{m}":multi['reg'][m] for m in MODELS},
)
with open("/mnt/data/figures_fixed/per_shift.json","w") as f: json.dump({'single_T80':single['shift_T80'],'single_T95':single['shift_T95'],'multi_T80':multi['shift_T80'],'multi_T95':multi['shift_T95'],'per_run_single':{m:single['per_run'][m] for m in MODELS}}, f, indent=2)

steps=np.arange(1,1001)
# Figure 2 - Cumulative Reward (single-shift, main)
plt.figure(figsize=(10,6))
for m in MODELS:
    plt.plot(steps, single['cum'][m], label=m, color=COLORS[m], linestyle=STYLES[m], linewidth=1.8 if m in ('DSW-RF','FH-UCB','Epsilon-Greedy') else 1.2)
plt.axvline(250, color='red', linestyle=':', linewidth=1.2, label='Shift t=250')
plt.xlabel('Time steps'); plt.ylabel('Mean cumulative reward'); plt.title('Figure 2. Cumulative Reward Trend — Single Abrupt Shift (t=250), 100 runs, N=750')
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure2_Cumulative_Reward.png'); plt.close()

# Figure 3 - Cumulative Regret
plt.figure(figsize=(10,6))
for m in MODELS:
    plt.plot(steps, single['reg'][m], label=m, color=COLORS[m], linestyle=STYLES[m], linewidth=1.8 if m in ('DSW-RF','FH-UCB','Epsilon-Greedy') else 1.2)
plt.axvline(250, color='red', linestyle=':', linewidth=1.2, label='Shift t=250')
plt.xlabel('Time steps'); plt.ylabel('Mean cumulative dynamic regret (lower = better)'); plt.title('Figure 3. Cumulative Dynamic Regret Trend — Single Shift (t=250), 100 runs')
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure3_Cumulative_Regret.png'); plt.close()

# Figure 4 - Optimal Action Rate (smoothed 50)
plt.figure(figsize=(10,6))
for m in MODELS:
    s=np.convolve(single['opt'][m], np.ones(50)/50, mode='same')
    plt.plot(steps[25:-25], s[25:-25], label=m, color=COLORS[m], linestyle=STYLES[m], linewidth=1.8 if m in ('DSW-RF','FH-UCB','Epsilon-Greedy') else 1.2)
plt.axvline(250, color='red', linestyle=':', linewidth=1.2, label='Shift t=250')
plt.ylim(0,1); plt.xlabel('Time steps'); plt.ylabel('Optimal action rate (50-step smoothed)'); plt.title('Figure 4. Optimal Action Rate — Non-Stationary Context, Single Shift')
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure4_Optimal_Action_Rate.png'); plt.close()

# Figure 5 - Stability Boxplot (per-run cum rewards, single)
plt.figure(figsize=(10,6))
data=[single['per_run'][m] for m in MODELS]
bp=plt.boxplot(data, labels=MODELS, patch_artist=True)
for patch, m in zip(bp['boxes'], MODELS):
    patch.set_facecolor(COLORS[m]); patch.set_alpha(0.35)
plt.ylabel('Total cumulative reward per run (100 runs)'); plt.title('Figure 5. Stability Boxplot — Distribution of Total Reward (Single Shift)')
plt.xticks(rotation=20, ha='right'); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure5_Stability_Boxplot.png'); plt.close()

# Figure 6 - Per-shift T95 bars (multi-shift)
plt.figure(figsize=(10,6))
x=np.arange(len([250,500,750])); w=0.11
for i,m in enumerate(MODELS):
    vals=[multi['shift_T95'][m][s] for s in [250,500,750]]
    plt.bar(x+(i-3)*w, vals, width=w, label=m, color=COLORS[m])
plt.xticks(x, ['Shift 1 (t=250)','Shift 2 (t=500)','Shift 3 (t=750)']); plt.ylabel('Mean T95 (steps to 95% recovery)')
plt.title('Figure 6. Per-Shift Recovery — T95 (Multi-Shift, 100 runs)')
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure6_PerShift_T95.png'); plt.close()

# Figure 7 - Per-shift T80 bars
plt.figure(figsize=(10,6))
for i,m in enumerate(MODELS):
    vals=[multi['shift_T80'][m][s] for s in [250,500,750]]
    plt.bar(x+(i-3)*w, vals, width=w, label=m, color=COLORS[m])
plt.xticks(x, ['Shift 1 (t=250)','Shift 2 (t=500)','Shift 3 (t=750)']); plt.ylabel('Mean T80 (steps to 80% recovery)')
plt.title('Figure 7. Per-Shift Recovery — T80 (Multi-Shift, 100 runs)')
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure7_PerShift_T80.png'); plt.close()

# Also multi-shift cumulative reward/regret as supplementary
plt.figure(figsize=(10,6))
for m in MODELS:
    plt.plot(steps, multi['cum'][m], label=m, color=COLORS[m], linestyle=STYLES[m], linewidth=1.8 if m in ('DSW-RF','FH-UCB','Epsilon-Greedy') else 1.2)
for s in [250,500,750]: plt.axvline(s, color='red', linestyle=':', linewidth=1.0)
plt.xlabel('Time steps'); plt.ylabel('Mean cumulative reward'); plt.title('Figure 2b. Cumulative Reward — Multi-Shift (250, 500, 750), 100 runs')
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig('/mnt/data/figures_fixed/Figure2b_Cumulative_Reward_Multi.png'); plt.close()

print("ALL FIGURES DONE")
print("Single final cum rewards:", {m: float(single['cum'][m][-1]) for m in MODELS})
print("Single final regrets:", {m: float(single['reg'][m][-1]) for m in MODELS})
