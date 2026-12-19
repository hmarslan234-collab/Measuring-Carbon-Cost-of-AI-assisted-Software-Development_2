"""Robustness of the conclusions to errors in the idle-power estimate (CPU only).
Net energy = gross - idle_estimate * seconds. If the true idle differs by delta watts, the net energy of every attempt
changes by -delta * seconds. We draw an independent idle error per model (Normal(0, sigma)) and recompute the key results."""
import numpy as np, pandas as pd
import analyze_v3 as A
from extended_analysis import short

def run(csv, sigmas=(1.5, 3.0), draws=4000, seed=0):
    d = pd.read_csv(csv).drop_duplicates(["model", "precision", "task_id", "policy", "attempt"], keep="last")
    Te = A.per_task(d); ds = d.copy(); ds["energy_j"] = ds["seconds"]; Ts = A.per_task(ds)   # same aggregation, applied to seconds
    common = set.intersection(*[set(g.task_id) for _, g in Te.groupby(["model", "precision"])])
    Te = Te[Te.task_id.isin(common)].copy(); Ts = Ts[Ts.task_id.isin(common)].copy()
    for T in (Te, Ts): T["name"] = T.model.map(short) + "/" + T.precision
    names = list(Te.groupby("name").E1.mean().sort_values().index)
    M = {}
    for n in names:
        e = Te[Te.name == n].set_index("task_id").loc[sorted(common)]; s = Ts[Ts.name == n].set_index("task_id").loc[sorted(common)]
        M[n] = dict(E1=e.E1.sum(), T1=s.E1.sum(), R=e.resample3_E.sum(), TR=s.resample3_E.sum(), s1=e.s1.sum(), sR=e.resample3_s.sum(),
                    e1=e.E1.values, t1=s.E1.values, p=e.s1.values, n=len(e))
    rng = np.random.default_rng(seed); pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    base_order = sorted(names, key=lambda n: M[n]["E1"] / M[n]["s1"])
    for sigma in sigmas:
        dl = {n: rng.normal(0, sigma, draws) for n in names}
        print(f"\n===== idle-power error ~ Normal(0, {sigma} W) per model, {draws} draws =====")
        rows = []; jpp = {}
        for n in names:
            m = M[n]; E1 = m["E1"] - dl[n] * m["T1"]; R = m["R"] - dl[n] * m["TR"]
            j1 = E1 / m["s1"]; jpp[n] = j1
            extra = m["sR"] - m["s1"]; tax = ((R - E1) / extra) / j1 if extra > 0 else np.full(draws, np.nan)
            lo, hi = np.percentile(j1, [2.5, 97.5]); tlo, thi = np.nanpercentile(tax, [2.5, 97.5]) if extra > 0 else (np.nan, np.nan)
            rows.append(dict(model=n, JPP_base=m["E1"] / m["s1"], JPP_lo=lo, JPP_hi=hi, JPP_rel_width_pct=100 * (hi - lo) / (2 * (m["E1"] / m["s1"])),
                             retry_multiple_base=((m["R"] - m["E1"]) / extra) / (m["E1"] / m["s1"]) if extra > 0 else np.nan, tax_lo=tlo, tax_hi=thi))
        print(pd.DataFrame(rows).to_string(index=False))
        same = np.ones(draws, bool); order_draws = np.argsort(np.vstack([jpp[n] for n in names]), axis=0)
        base_idx = np.argsort([M[n]["E1"] / M[n]["s1"] for n in names])
        same = (order_draws == base_idx[:, None]).all(axis=0)
        print(f"ranking of models by joules per passing solution unchanged in {100 * same.mean():.0f}% of draws")
        rows = []
        for i, s in enumerate(names):
            for l in names[i + 1:]:
                a, b = M[s], M[l]
                ES = a["e1"].sum() - dl[s] * a["t1"].sum()
                ELfail = ((1 - a["p"]) * b["e1"]).sum() - dl[l] * ((1 - a["p"]) * b["t1"]).sum()
                EL = b["e1"].sum() - dl[l] * b["t1"].sum()
                dE = (ES + ELfail - EL) / a["n"]; rel = 100 * (ES + ELfail - EL) / EL
                base = (a["e1"].sum() + ((1 - a["p"]) * b["e1"]).sum() - b["e1"].sum()) / a["n"]
                lo, hi = np.percentile(rel, [2.5, 97.5])
                rows.append(dict(cascade=f"{s} -> {l}", dE_per_task_base=base, rel_change_pct_lo=lo, rel_change_pct_hi=hi,
                                 share_draws_cascade_cheaper=100 * (dE < 0).mean(), verdict_stable=("yes" if ((dE < 0).all() or (dE > 0).all()) else "NO: sign depends on idle error")))
        print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    import sys; run(sys.argv[1])
