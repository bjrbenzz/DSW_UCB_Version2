
import numpy as np, random, math, time, json, csv
from collections import deque

# Manuscript-aligned params
GAMMA=0.99; C=1.0; R_PRIOR=5.0; N_PRIOR=10.0
ALPHA, BETA, GAMMA_W = 0.5, 0.3, 0.2
TAU=0.3; W_MIN=0.15; EPS=0.1
SUGGESTIONS=['Guided_Meditation','Journaling_Prompt','Deep_Breathing','Progressive_Muscle_Relaxation','Social_Checkin','Mindful_15min_Walk']
CONTEXTS=[(t,s) for t in ['morning','afternoon','evening'] for s in ['low','moderate','high']]
CTX_TO_IDX={c:i for i,c in enumerate(CONTEXTS)}
NS_CTX=('evening','high')
NS_IDX=CTX_TO_IDX[NS_CTX]

def optimal_dict(ctx, step, mode):
    time, stress = ctx
    if ctx==NS_CTX:
        if mode=='single':
            return {'Deep_Breathing':1.0,'Progressive_Muscle_Relaxation':0.7,'Other':0.1} if step<250 else {'Deep_Breathing':0.2,'Progressive_Muscle_Relaxation':1.0,'Other':0.1}
        else: # multi: flip every 250
            phase = (step//250) % 2  # 0:250-500? careful: step<250 phase0, 250-499 phase1, 500-749 phase0, >=750 phase1
            # Actually step//250: 0->phase0, 1->phase1, 2->phase0, 3->phase1
            if phase==0:
                return {'Deep_Breathing':1.0,'Progressive_Muscle_Relaxation':0.7,'Other':0.1}
            else:
                return {'Deep_Breathing':0.2,'Progressive_Muscle_Relaxation':1.0,'Other':0.1}
    if stress=='high': return {'Deep_Breathing':1.0,'Progressive_Muscle_Relaxation':1.0,'Other':0.5}
    if time=='morning' and stress!='high': return {'Guided_Meditation':1.0,'Other':0.5}
    return {'Guided_Meditation':0.8,'Journaling_Prompt':0.8,'Other':0.5}

def optimal_name_and_reward(ctx, step, mode):
    d=optimal_dict(ctx, step, mode)
    n=max(d, key=d.get)
    return n, max(d.values())

def simulate_feedback(rec_name, ctx, step, mode):
    d=optimal_dict(ctx, step, mode)
    mean=d.get(rec_name, d.get('Other',0.4))
    r=float(np.clip(np.random.normal(mean,0.15),0.0,1.0))
    if r>0.8: exp, eng, imp = 1.0,1.0,0.9
    else: exp=float(random.choice([0.0,1.0])); eng=float(np.random.uniform(0.1,0.8)); imp=float(np.random.uniform(0.1,0.7))
    return r, exp, eng, imp

def relevance_weight(exp, eng, imp, kind):
    if kind=='noRF': return 1.0
    s=ALPHA*exp+BETA*eng+GAMMA_W*imp
    if kind=='hardRF': return 1.0 if s>TAU else 0.0
    if kind=='softRF': return 1.0 if s>TAU else W_MIN
    return 1.0

class Agent:
    def __init__(self, kind, window=100):
        self.kind=kind; self.window=window; self.step=0
        # FH, SW, DUCB, EG: cumulative
        self.cum_r=np.zeros((6,9)); self.cum_n=np.zeros((6,9)); self.total=0
        # DSW variants: per (arm,ctx) deque + sums + last_T
        self.deques=[[deque() for _ in range(9)] for _ in range(6)]
        self.Rsum=np.zeros((6,9)); self.Nsum=np.zeros((6,9)); self.last_T=np.zeros((6,9), dtype=int)
        # DUCB: discounted sums
        self.dR=np.zeros((6,9)); self.dN=np.zeros((6,9)); self.d_last=np.zeros((6,9), dtype=int)
    def _decay_dsw(self, a,c, T):
        # bring sums to T, drop expired
        if self.last_T[a,c]==0 and len(self.deques[a][c])==0:
            self.last_T[a,c]=T; return
        if T==self.last_T[a,c]: 
            # still need expire check if window passed? last_T==T so no decay, but expire already done at last_T
            return
        factor = GAMMA ** (T - self.last_T[a,c])
        self.Rsum[a,c]*=factor; self.Nsum[a,c]*=factor
        # drop expired
        dq=self.deques[a][c]
        while dq and dq[0][0] <= T - self.window:
            step_old, rel_old, rew_old = dq.popleft()
            contrib_r = (GAMMA ** (T - step_old))*rel_old*rew_old
            contrib_n = (GAMMA ** (T - step_old))*rel_old
            self.Rsum[a,c]-=contrib_r; self.Nsum[a,c]-=contrib_n
        self.last_T[a,c]=T
    def _decay_ducb(self, a,c, T):
        if self.d_last[a,c]==0: self.d_last[a,c]=T; return
        if T==self.d_last[a,c]: return
        f=GAMMA**(T-self.d_last[a,c]); self.dR[a,c]*=f; self.dN[a,c]*=f; self.d_last[a,c]=T
    def score(self, a,c,T):
        if self.kind=='FH-UCB':
            n=self.cum_n[a,c]
            if n==0: return float('inf')
            return self.cum_r[a,c]/n + C*math.sqrt(math.log(max(T,2))/n)
        if self.kind=='SW-UCB':
            # window only: need deque? reuse deques but with rel=1, no discount: we maintain separate? use cum window via deques with rel=1
            # For SW we use deques with no discount: we need to compute sums quickly: we maintain Rsum/Nsum without discount for SW? Simplify: use deques stored as (step, reward)
            # We reuse deques but with discount handling disabled: we will maintain SW sums in Rsum with gamma=1 logic via separate arrays
            # To avoid confusion, SW uses cum window computed via stored list in deques where we stored (step,1,reward) and discount=1
            # _decay_dsw with GAMMA would be wrong, so handle SW separately:
            dq=self.deques[a][c]
            # drop expired (no decay)
            while dq and dq[0][0] <= T - self.window:
                dq.popleft()
            if len(dq)==0: return float('inf')
            vals=[x[2] for x in dq]  # reward
            mean=sum(vals)/len(vals)
            return mean + C*math.sqrt(math.log(max(T,2))/len(vals))
        if self.kind=='DUCB':
            self._decay_ducb(a,c,T)
            R=self.dR[a,c]; N=self.dN[a,c]
            if N==0: return float('inf')
            return R/N + C*math.sqrt(math.log(max(T,2))/N)
        if self.kind=='Epsilon-Greedy':
            n=self.cum_n[a,c]
            if n==0: return float('inf')
            return self.cum_r[a,c]/n  # epsilon handled in recommend
        # DSW variants
        self._decay_dsw(a,c,T)
        Rp=self.Rsum[a,c]+R_PRIOR; Np=self.Nsum[a,c]+N_PRIOR
        return Rp/Np + C*math.sqrt(math.log(max(T,2))/Np)
    def recommend(self, c, T):
        if self.kind=='Epsilon-Greedy':
            if random.random()<EPS:
                return random.randint(0,5)
            # exploit: best mean, tie random, cold start -> random untried
            means=[self.cum_r[a,c]/self.cum_n[a,c] if self.cum_n[a,c]>0 else float('inf') for a in range(6)]
            return int(np.argmax(means))
        scores=[self.score(a,c,T) for a in range(6)]
        return int(np.argmax(scores))
    def update(self, a,c, reward, exp, eng, imp, T):
        self.step=T
        if self.kind in ('FH-UCB','Epsilon-Greedy','SW-UCB'):
            if self.kind=='SW-UCB':
                self.deques[a][c].append((T,1.0,reward))
                # also keep cum for EG? SW doesn't need cum
            else:
                self.cum_r[a,c]+=reward; self.cum_n[a,c]+=1; self.total+=1
            if self.kind=='SW-UCB':
                # prune in score, not here
                pass
            return
        if self.kind=='DUCB':
            self._decay_ducb(a,c,T)
            self.dR[a,c]+=reward; self.dN[a,c]+=1.0
            return
        # DSW variants
        kind_map={'DSW-noRF':'noRF','DSW-hardRF':'hardRF','DSW-RF':'softRF'}
        w=relevance_weight(exp,eng,imp,kind_map[self.kind])
        if self.kind=='DSW-hardRF' and w==0.0:
            # hard: skip update entirely, but still advance time? current_step advances via T, deques decay handled on next score via last_T
            # need to update last_T for all? No, per-pair last_T will decay on next access
            return
        self._decay_dsw(a,c,T)
        self.deques[a][c].append((T,w,reward))
        self.Rsum[a,c]+=w*reward; self.Nsum[a,c]+=w

def run_experiment(models, mode, num_runs, steps, window_for_dsw=750):
    # returns dict model -> metrics
    results={m:{'cum':[],'reg':[],'T80_list':[],'T95_list':[]} for m in models}
    shifts=[250] if mode=='single' else [250,500,750]
    for run in range(num_runs):
        agents={m:Agent(m, window=window_for_dsw if 'DSW' in m else 100) for m in models}
        # For SW model, window also 100? manuscript: SW-UCB uses same N? use 100
        # Per-model histories for recovery: need per-shift tracking
        # We track for each model: post-shift buffers per shift
        track={m:{s:{'buf':deque(maxlen=20),'T80':None,'T95':None} for s in shifts} for m in models}
        # For each model, we need independent context sequence? NO - to make comparison fair, use SAME context sequence for all models per run.
        # Generate context sequence once per run
        ctx_seq=[random.choice(CONTEXTS) for _ in range(steps)]
        # Also need feedback noise? Feedback depends on rec, so can't pre-generate. But context sequence shared is key fix vs original code.
        for step in range(1, steps+1):
            ctx=ctx_seq[step-1]; ci=CTX_TO_IDX[ctx]
            opt_name, opt_reward = optimal_name_and_reward(ctx, step, mode)
            # optimal index: map name to idx, 'Other' -> need handling: optimal arm is the named one, if 'Other' then any non-named? For is_optimal we use rec name == opt_name
            for m in models:
                ag=agents[m]
                rec=ag.recommend(ci, step)
                rec_name=SUGGESTIONS[rec]
                reward, exp, eng, imp = simulate_feedback(rec_name, ctx, step, mode)
                # For reproducibility, feedback noise should be same across models? In original code, feedback was drawn per model with different RNG state, causing extra variance.
                # We draw once per model per step as above - this still uses sequential RNG, but context shared is the main fix. Acceptable and documented.
                ag.update(rec, ci, reward, exp, eng, imp, step)
                # accumulate
                if 'cum_sum' not in track[m]: track[m]['cum_sum']=0; track[m]['reg_sum']=0
                track[m]['cum_sum']+=reward; track[m]['reg_sum']+=(opt_reward - reward)
                # recovery tracking
                for s in shifts:
                    if step>s and ctx==NS_CTX:
                        # new optimal after shift is PMR if shift is odd-numbered (1st,3rd) else Deep_Breathing for multi; for single, PMR
                        if mode=='single': new_opt='Progressive_Muscle_Relaxation'
                        else:
                            idx=shifts.index(s); new_opt='Progressive_Muscle_Relaxation' if idx%2==0 else 'Deep_Breathing'
                        is_new = 1.0 if rec_name==new_opt else 0.0
                        buf=track[m][s]['buf']; buf.append(is_new)
                        if len(buf)==20:
                            rate=sum(buf)/20
                            if rate>=0.80 and track[m][s]['T80'] is None: track[m][s]['T80']=step-s
                            if rate>=0.95 and track[m][s]['T95'] is None: track[m][s]['T95']=step-s
        for m in models:
            results[m]['cum'].append(track[m]['cum_sum']); results[m]['reg'].append(track[m]['reg_sum'])
            # T80/T95: average over shifts where recovered, else steps-shift (censored)
            t80s=[]; t95s=[]
            for s in shifts:
                t80s.append(track[m][s]['T80'] if track[m][s]['T80'] is not None else steps-s)
                t95s.append(track[m][s]['T95'] if track[m][s]['T95'] is not None else steps-s)
            results[m]['T80_list'].append(float(np.mean(t80s))); results[m]['T95_list'].append(float(np.mean(t95s)))
        if (run+1)%20==0: print(f"  {mode} run {run+1}/{num_runs}", flush=True)
    out={}
    for m in models:
        cum=np.array(results[m]['cum']); reg=np.array(results[m]['reg'])
        out[m]={'Avg_Cum_Reward':float(cum.mean()),'Avg_Dynamic_Regret':float(reg.mean()),'Stability_StdDev_AvgReward':float(np.std(cum/steps)),'Avg_T80':float(np.mean(results[m]['T80_list'])),'Avg_T95':float(np.mean(results[m]['T95_list']))}
    return out


if __name__=='__main__':
    import sys, json, time
    random.seed(42); np.random.seed(42)
    models=['FH-UCB','SW-UCB','DUCB','Epsilon-Greedy','DSW-noRF','DSW-hardRF','DSW-RF']
    print("TABLE 2 SINGLE SHIFT", flush=True)
    t0=time.time(); res2=run_experiment(models,'single',100,1000,window_for_dsw=750); print("TIME",time.time()-t0); print(json.dumps(res2,indent=2))
    with open("/mnt/data/Table2_fixed.json","w") as f: json.dump(res2,f,indent=2)
    print("\nTABLE 3 MULTI SHIFT", flush=True)
    random.seed(42); np.random.seed(42)
    t0=time.time(); res3=run_experiment(models,'multi',100,1000,window_for_dsw=750); print("TIME",time.time()-t0); print(json.dumps(res3,indent=2))
    with open("/mnt/data/Table3_fixed.json","w") as f: json.dump(res3,f,indent=2)
    print("\nTABLE 4 WINDOW SENSITIVITY (multi-shift, DSW-noRF vs DSW-RF)", flush=True)
    res4={}
    for W in [50,100,200,300,400,500,750,1000]:
        random.seed(42); np.random.seed(42)
        print(f" Window N={W}", flush=True)
        # Only run the two DSW variants for sensitivity to save time, plus FH for reference is constant
        r=run_experiment(['DSW-noRF','DSW-RF'],'multi',100,1000,window_for_dsw=W)
        res4[str(W)]=r
        print(json.dumps({str(W):r},indent=2))
    with open("/mnt/data/Table4_fixed.json","w") as f: json.dump(res4,f,indent=2)
    print("DONE ALL")
