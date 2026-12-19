"""Cascade (1.5B -> 3B) versus the 3B model alone and with retries, with bootstrap intervals over tasks.
Usage: python code/cascade_analysis.py data/results_v3.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import analyze_v3 as A

def main(csv, seed=0, n_boot=2000):
    d = pd.read_csv(csv).drop_duplicates(["model", "precision", "task_id", "policy", "attempt"], keep="last")
    T = A.per_task(d)
    common = set.intersection(*[set(g.task_id) for _, g in T.groupby(["model", "precision"])])
    T = T[T.task_id.isin(common)]; print("tasks in common:", len(common))
    a = T[T.model.str.contains("1.5B")].set_index("task_id")
    b = T[T.model.str.contains("3B")].set_index("task_id").loc[a.index]
    cE = (a.E1 + (1 - a.s1) * b.E1).values; cs = np.maximum(a.s1, b.s1).values          # cascade
    rE, rs = b.resample3_E.values, b.resample3_s.values                                 # 3B, up to 3 attempts
    sE, ss = b.E1.values, b.s1.values                                                   # 3B, single shot
    def m(i):
        return dict(dE=cE[i].sum() - rE[i].sum(), pct=100 * (cE[i].sum() / rE[i].sum() - 1), dS=cs[i].sum() - rs[i].sum(),
                    per_extra=(cE[i].sum() - sE[i].sum()) / max(cs[i].sum() - ss[i].sum(), 1))
    n = len(cE); full = m(np.arange(n)); rng = np.random.default_rng(seed)
    B = pd.DataFrame([m(rng.integers(0, n, n)) for _ in range(n_boot)])
    print(f"cascade: {cs.sum()} solved, {cE.sum():.0f} J | 3B+resample: {rs.sum()} solved, {rE.sum():.0f} J | 3B alone: {ss.sum()} solved, {sE.sum():.0f} J")
    for k, lab in [("dE", "cascade minus 3B+resample, joules"), ("pct", "  same, in percent"), ("dS", "cascade minus 3B+resample, solved tasks")]:
        lo, hi = B[k].quantile([.025, .975]); print(f"{lab}: {full[k]:+.1f}  95% CI [{lo:+.1f}, {hi:+.1f}]")
    lo, hi = B.per_extra.quantile([.025, .975])
    print(f"energy per extra solution, cascade vs 3B alone: {full['per_extra']:.0f} J [{lo:.0f}, {hi:.0f}]")

if __name__ == "__main__":
    main(sys.argv[1])
