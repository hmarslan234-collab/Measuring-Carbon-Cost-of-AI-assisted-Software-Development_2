"""Extended analysis for the journal version (CPU only, reads results_v3.csv).
1) energy model   2) cascade break-even rule over ALL small->large pairs   3) carbon sensitivity   4) paired exact tests"""
import os, math, numpy as np, pandas as pd
import analyze_v3 as A

REGIONS = {"Global avg 2025 (Ember)": 458, "EU 2025 (IEA)": 170, "India 2025 (IEA)": 695}
PUE = 1.09

def short(m):
    s = m.split("/")[-1]
    return s.replace("Qwen2.5-Coder-", "Qwen-").replace("-Instruct", "").replace("deepseek-coder-", "DS-").replace("-instruct", "")

def energy_model(d):
    rows = []
    for (m, p), g in d.groupby(["model", "precision"]):
        X = np.column_stack([np.ones(len(g)), g.in_tokens, g.out_tokens]); y = g.energy_j.values
        coef, *_ = np.linalg.lstsq(X, y, rcond=None); pred = X @ coef
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append(dict(model=short(m) + "/" + p, attempts=len(g), mean_power_W=g.energy_j.sum() / g.seconds.sum(),
                         J_per_out_token=g.energy_j.sum() / g.out_tokens.sum(), tokens_per_s=g.out_tokens.sum() / g.seconds.sum(),
                         a_J=coef[0], b_J_per_in_tok=coef[1], c_J_per_out_tok=coef[2], R2=r2))
    return pd.DataFrame(rows)

def mcnemar_exact(x, y):
    x, y = np.asarray(x).astype(int), np.asarray(y).astype(int)
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum()); n = b + c
    if n == 0: return b, c, 1.0
    k = min(b, c); p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)

def run(csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    d = pd.read_csv(csv).drop_duplicates(["model", "precision", "task_id", "policy", "attempt"], keep="last")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    em = energy_model(d); em.to_csv(os.path.join(outdir, "energy_model.csv"), index=False)
    print("=== 1) Energy of an attempt: power, throughput, linear model E = a + b*in_tokens + c*out_tokens ===")
    print(em.to_string(index=False))
    T = A.per_task(d); common = set.intersection(*[set(g.task_id) for _, g in T.groupby(["model", "precision"])])
    T = T[T.task_id.isin(common)].copy(); T["name"] = T.model.map(short) + "/" + T.precision
    names = list(T.groupby("name").E1.mean().sort_values().index)
    print(f"\n(tasks common to all models: {len(common)}; models by energy per attempt: {names})")
    pairs = [(s, l) for i, s in enumerate(names) for l in names[i + 1:]]
    G = {n: T[T.name == n].set_index("task_id").loc[sorted(common)] for n in names}
    print("\n=== 2) Cascade break-even over every small -> large pair: S then L is cheaper than L alone when p_S > E_S/E_L ===")
    rows = []
    for s, l in pairs:
        a, b = G[s], G[l]
        ES, EL, pS = a.E1.mean(), b.E1.mean(), a.s1.mean(); esc = a.s1 == 0
        ELesc = b.E1[esc].mean()
        ELs = b.E1[~esc].mean()   # large-model energy on the tasks the small model solves
        casc = a.E1 + (1 - a.s1) * b.E1; sc = np.maximum(a.s1, b.s1)
        dE = casc.mean() - b.E1.mean()
        rows.append(dict(cascade=f"{s} -> {l}", E_S=ES, E_L=EL, threshold_simple=ES / EL, E_L_on_S_solved=ELs, threshold_exact=ES / ELs,
                         observed_pS=pS, rule_says_cheaper=pS > ES / EL, dE_per_task=dE, actually_cheaper=dE < 0,
                         rule_correct=(pS > ES / EL) == (dE < 0), exact_identity_check=abs(dE - (ES - pS * ELs)) < 1e-6, extra_solved=int(sc.sum() - b.s1.sum()), escalated=int(esc.sum())))
    BE = pd.DataFrame(rows); BE.to_csv(os.path.join(outdir, "break_even.csv"), index=False); print(BE.to_string(index=False))
    print(f"\nBreak-even rule predicted the sign of the energy difference correctly in {int(BE.rule_correct.sum())} of {len(BE)} cascades.")
    print("\n=== 3) Carbon per passing solution (mg CO2e), PUE %.2f, three grids ===" % PUE)
    rows = []
    for nm in names:
        g = G[nm]
        for pol, (E, S) in {"single-shot": (g.E1.sum(), g.s1.sum()), "resample k=3": (g.resample3_E.sum(), g.resample3_s.sum()),
                            "repair k=3": (g.repair3_E.sum(), g.repair3_s.sum())}.items():
            J = E / S; r = dict(model=nm, policy=pol, JPP_J=J, retry_tax_multiple=np.nan)
            if pol != "single-shot":
                r["retry_tax_multiple"] = ((E - g.E1.sum()) / max(S - g.s1.sum(), 1)) / (g.E1.sum() / g.s1.sum()) if S > g.s1.sum() else np.nan
            for rg, ci in REGIONS.items(): r[rg] = J / 3600 * PUE * ci
            rows.append(r)
    CT = pd.DataFrame(rows); CT.to_csv(os.path.join(outdir, "carbon_sensitivity.csv"), index=False); print(CT.to_string(index=False))
    print("\n=== 4) Paired exact (McNemar) tests on solved tasks ===")
    rows = []
    for s, l in pairs:
        a, b = G[s], G[l]; casc = np.maximum(a.s1, b.s1)
        for lab, x, y in [(f"{l} vs {s} (single-shot)", b.s1, a.s1), (f"cascade {s}->{l} vs {l} alone", casc, b.s1),
                          (f"cascade {s}->{l} vs {l} resample k=3", casc, b.resample3_s)]:
            bb, cc, p = mcnemar_exact(x, y); rows.append(dict(test=lab, only_first=bb, only_second=cc, p_value=p))
    PT = pd.DataFrame(rows); PT.to_csv(os.path.join(outdir, "paired_tests.csv"), index=False); print(PT.to_string(index=False))

if __name__ == "__main__":
    import sys; run(sys.argv[1], sys.argv[2])
