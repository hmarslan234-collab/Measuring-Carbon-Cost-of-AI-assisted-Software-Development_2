"""Optimization view of code-generation workflows (CPU only, reads results_v3.csv or results_mbpp.csv).
1) exhaustive search over ALL ordered cascades (every subset, every order) -> energy / solved, Pareto frontier incl. retry policies
2) is ordering by joules per passing solution (the index E_k / p_k) energy-optimal for each subset?
3) cross-validated cascade design: cheapest chain meeting a target solve rate, selected on training folds, evaluated on held-out tasks
4) carbon-aware generalisation: the break-even threshold when the stages run on different grids / facilities"""
import itertools, numpy as np, pandas as pd
import analyze_v3 as A
from extended_analysis import short

def load(csv):
    d = pd.read_csv(csv).drop_duplicates(["model", "precision", "task_id", "policy", "attempt"], keep="last")
    T = A.per_task(d); common = set.intersection(*[set(g.task_id) for _, g in T.groupby(["model", "precision"])])
    T = T[T.task_id.isin(common)].copy(); T["name"] = T.model.map(short) + "/" + T.precision
    names = list(T.groupby("name").E1.mean().sort_values().index); ids = sorted(common)
    G = {n: T[T.name == n].set_index("task_id").loc[ids] for n in names}
    return names, {n: G[n].E1.values for n in names}, {n: G[n].s1.values.astype(bool) for n in names}, {n: (G[n].resample3_E.values, G[n].resample3_s.values.astype(bool)) for n in names}

def chain_eval(chain, E, S, idx=None):
    idx = slice(None) if idx is None else idx
    n = len(E[chain[0]][idx]); alive = np.ones(n, bool); solved = np.zeros(n, bool); energy = 0.0
    for k in chain:
        energy += (E[k][idx] * alive).sum(); solved |= alive & S[k][idx]; alive &= ~S[k][idx]
    return energy, int(solved.sum()), n

def run(csv, seed=0, reps=20, folds=5, targets=(0.60, 0.70, 0.80, 0.85)):
    names, E, S, R = load(csv); n = len(E[names[0]]); K = len(names)
    pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"tasks: {n}; models by energy per attempt: {names}")
    chains = [c for r in range(1, K + 1) for c in itertools.permutations(names, r)]
    rows = [dict(policy=" -> ".join(c), stages=len(c), energy_kJ=chain_eval(c, E, S)[0] / 1e3, solved=chain_eval(c, E, S)[1]) for c in chains]
    for k in names: rows.append(dict(policy=f"{k} (up to 3 attempts)", stages=1, energy_kJ=R[k][0].sum() / 1e3, solved=int(R[k][1].sum())))
    A_ = pd.DataFrame(rows); A_["solved_pct"] = 100 * A_.solved / n; A_["JPP_J"] = 1e3 * A_.energy_kJ / A_.solved
    A_ = A_.sort_values(["energy_kJ", "solved"], ascending=[True, False]).reset_index(drop=True)
    best = -1; pareto = []
    for r in A_.itertuples():
        if r.solved > best: pareto.append(r.Index); best = r.solved
    print("\n=== 1) Pareto-optimal policies (no other policy solves more tasks for less energy), all %d cascades + retry policies ===" % len(A_))
    print(A_.loc[pareto, ["policy", "stages", "energy_kJ", "solved", "solved_pct", "JPP_J"]].to_string(index=False))
    n_c = sum("up to 3 attempts" not in A_.policy[i] for i in pareto); print(f"\n{n_c} of {len(pareto)} Pareto-optimal policies are cascades or single-shot runs; retry policies on the frontier: {len(pareto) - n_c}")
    # 2) index rule: order by joules per passing solution
    jpp = {k: E[k].sum() / S[k].sum() for k in names}; rows = []
    for r in range(2, K + 1):
        for sub in itertools.combinations(names, r):
            es = {c: chain_eval(c, E, S)[0] for c in itertools.permutations(sub)}; bestc = min(es, key=es.get); idxc = tuple(sorted(sub, key=lambda k: jpp[k]))
            rows.append(dict(subset=" + ".join(sub), index_order=" -> ".join(idxc), optimal_order=" -> ".join(bestc), index_is_optimal=es[idxc] <= es[bestc] + 1e-9,
                             regret_pct=100 * (es[idxc] / es[bestc] - 1)))
    I = pd.DataFrame(rows); print("\n=== 2) Is ordering by joules per passing solution (E_k / p_k) energy-optimal? ===")
    print(I.to_string(index=False)); print(f"\nindex order optimal in {int(I.index_is_optimal.sum())} of {len(I)} subsets; largest regret {I.regret_pct.max():.2f}%")
    # 3) cross-validated design
    rng = np.random.default_rng(seed); print("\n=== 3) Cross-validated design: cheapest chain meeting a target solve rate on training tasks, evaluated on held-out tasks ===")
    big = names[-1]; out = []
    for tau in targets:
        te, ts, tb_e, tb_s, picks = [], [], [], [], {}
        for _ in range(reps):
            perm = rng.permutation(n); parts = np.array_split(perm, folds)
            for f in range(folds):
                test = parts[f]; train = np.concatenate([parts[g] for g in range(folds) if g != f]); cand = []
                for c in chains:
                    e, s, m = chain_eval(c, E, S, train)
                    if s / m >= tau: cand.append((e, c))
                if not cand: continue
                c = min(cand)[1]; picks[" -> ".join(c)] = picks.get(" -> ".join(c), 0) + 1
                e, s, m = chain_eval(c, E, S, test); te.append(e / m); ts.append(100 * s / m)
                rb = R[big]; tb_e.append(rb[0][test].mean()); tb_s.append(100 * rb[1][test].mean())
        if te:
            top = max(picks, key=picks.get)
            out.append(dict(target=f"{int(100 * tau)}%", chain_chosen_most_often=f"{top} ({100 * picks[top] / sum(picks.values()):.0f}% of folds)", held_out_J_per_task=np.mean(te), held_out_solved_pct=np.mean(ts),
                            big_model_3_attempts_J_per_task=np.mean(tb_e), big_model_3_attempts_solved_pct=np.mean(tb_s), energy_saving_pct=100 * (1 - np.mean(te) / np.mean(tb_e))))
        else: out.append(dict(target=f"{int(100 * tau)}%", chain_chosen_most_often="no chain reaches the target"))
    print(pd.DataFrame(out).to_string(index=False))
    # 4) carbon-aware generalisation
    print("\n=== 4) Carbon-aware break-even: S runs on grid I_S, L on grid I_L (same PUE). Threshold_C = threshold_exact * I_S / I_L ===")
    sc = {"same grid": (458, 458), "S on EU grid (170), L on India grid (695)": (170, 695), "S on India grid (695), L on EU grid (170)": (695, 170)}; rows = []
    for i, s in enumerate(names):
        for l in names[i + 1:]:
            esol = (E[l] * S[s]).sum() / S[s].sum(); ES = E[s].mean(); pS = S[s].mean(); thr = ES / esol
            r = dict(cascade=f"{s} -> {l}", p_S=pS, thr_energy=thr)
            for lab, (a, b) in sc.items(): r[lab] = f"{thr * a / b:.2f} " + ("saves carbon" if pS > thr * a / b else "costs more")
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    import sys; run(sys.argv[1])
