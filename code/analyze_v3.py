"""Analysis of retry / repair / cascade energy from results_v3.csv (runs on CPU)."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARROW = "$\\to$"

def per_task(d):
    """One row per (model, precision, task): single-shot and k-attempt policy outcomes."""
    rows = []
    for (m, p, t), g in d.groupby(["model", "precision", "task_id"]):
        f = g[g.policy == "first"].iloc[0]
        r = dict(model=m, precision=p, task_id=t, E1=f.energy_j, s1=int(f.passed), out1=f.out_tokens)
        for pol in ("resample", "repair"):
            x = g[g.policy == pol].sort_values("attempt")
            for k in (2, 3):
                if f.passed:  # solved on first attempt: no extra cost, stays solved
                    r[f"{pol}{k}_E"], r[f"{pol}{k}_s"] = f.energy_j, 1
                else:
                    xs = x[x.attempt <= k]
                    r[f"{pol}{k}_E"] = f.energy_j + xs.energy_j.sum()
                    r[f"{pol}{k}_s"] = int(xs.passed.max()) if len(xs) else 0
        rows.append(r)
    return pd.DataFrame(rows)

def jpp(E, s): return E.sum() / s.sum() if s.sum() else np.nan

def boot(df, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(df)); out = []
    for _ in range(n):
        out.append(fn(df.iloc[rng.choice(idx, len(idx))]))
    return np.nanpercentile(out, [2.5, 97.5])

def run(csv, outdir, intensity=None, pue=1.0):
    os.makedirs(outdir, exist_ok=True)
    d = pd.read_csv(csv).drop_duplicates(["model", "precision", "task_id", "policy", "attempt"], keep="last")
    T = per_task(d); T["name"] = T.model.str.split("/").str[-1] + " (" + T.precision + ")"
    order = list(T.groupby("name").out1.size().index)
    # ---- main table ----
    main = []
    for nm, g in T.groupby("name"):
        n = len(g); row = dict(Model=nm, n=n, pass1=100 * g.s1.mean(), E_att=g.E1.mean(), tok=g.out1.mean())
        lo, hi = boot(g, lambda x: jpp(x.E1, x.s1))
        row.update(jpp1=jpp(g.E1, g.s1), jpp1_lo=lo, jpp1_hi=hi,
                   jppR=jpp(g.resample3_E, g.resample3_s), jppF=jpp(g.repair3_E, g.repair3_s),
                   solvedR=int(g.resample3_s.sum() - g.s1.sum()), solvedF=int(g.repair3_s.sum() - g.s1.sum()),
                   taxR=(g.resample3_E.sum() - g.E1.sum()) / max(g.resample3_s.sum() - g.s1.sum(), 1),
                   taxF=(g.repair3_E.sum() - g.E1.sum()) / max(g.repair3_s.sum() - g.s1.sum(), 1))
        main.append(row)
    M = pd.DataFrame(main).sort_values("pass1")
    M.to_csv(os.path.join(outdir, "summary_by_model.csv"), index=False)
    with open(os.path.join(outdir, "tab_main.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrrr}\n\\toprule\nModel & Pass@1 (\\%) & Energy/attempt (J) & Tokens/attempt & JPP single (J) & 95\\% CI \\\\\n\\midrule\n")
        for r in M.itertuples():
            f.write(f"{r.Model.replace('_','\\_')} & {r.pass1:.1f} & {r.E_att:.0f} & {r.tok:.0f} & {r.jpp1:.0f} & [{r.jpp1_lo:.0f}, {r.jpp1_hi:.0f}] \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(outdir, "tab_retry.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrr}\n\\toprule\nModel & Extra solved (resample) & J per extra (resample) & Extra solved (repair) & J per extra (repair) \\\\\n\\midrule\n")
        for r in M.itertuples():
            tf = f"{r.taxF:.0f}" if r.solvedF > 0 else "n/a"
            f.write(f"{r.Model.replace('_','\\_')} & {r.solvedR} & {r.taxR:.0f} & {r.solvedF} & {tf} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    # ---- cascades (ordered by size: names must be listed small -> large) ----
    W = T.pivot_table(index="task_id", columns="name", values=["E1", "s1"])
    names = [n for n in order if W["s1"][n].notna().all()]
    names = sorted(names, key=lambda n: M.set_index("Model").loc[n, "E_att"])  # cheap -> expensive per attempt
    casc = []
    def cascade(cols, sub):
        E = sub["E1"][cols[0]].copy(); s = sub["s1"][cols[0]].copy()
        for c in cols[1:]:
            E = E + (1 - s) * sub["E1"][c]; s = np.maximum(s, sub["s1"][c])
        return E, s
    if len(names) >= 2:
        for i in range(2, len(names) + 1):
            for cols in [names[:i]]:
                E, s = cascade(cols, W); big = names[i - 1]
                paired = lambda sub: jpp(cascade(cols, sub)[0], cascade(cols, sub)[1]) - jpp(sub["E1"][big], sub["s1"][big])
                lo, hi = boot(W.reset_index(drop=True), paired, n=1000)
                casc.append(dict(chain=" -> ".join(cols), solved=int(s.sum()), n=len(s), jpp=jpp(E, s),
                                 big_alone_solved=int(W["s1"][big].sum()), big_alone_jpp=jpp(W["E1"][big], W["s1"][big]),
                                 dJPP_vs_big=paired(W), lo=lo, hi=hi, escalated=int((1 - W["s1"][cols[0]]).sum())))
        C = pd.DataFrame(casc); C.to_csv(os.path.join(outdir, "cascades.csv"), index=False)
        with open(os.path.join(outdir, "tab_cascade.tex"), "w") as f:
            f.write("\\begin{tabular}{p{3.6cm}rrrr}\n\\toprule\nCascade & Solved & JPP (J) & Largest alone: solved / JPP & $\\Delta$JPP, 95\\% CI \\\\\n\\midrule\n")
            for r in C.itertuples():
                f.write(f"{r.chain.replace('_','\\_').replace('->', ARROW)} & {r.solved}/{r.n} & {r.jpp:.0f} & {r.big_alone_solved} / {r.big_alone_jpp:.0f} & {r.dJPP_vs_big:+.0f} [{r.lo:+.0f}, {r.hi:+.0f}] \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
    # ---- figures ----
    plt.figure(figsize=(3.4, 2.7)); x = np.arange(len(M)); w = 0.27
    for j, (c, lab) in enumerate([("jpp1", "Single-shot"), ("jppR", "Resample (k=3)"), ("jppF", "Repair (k=3)")]):
        plt.bar(x + (j - 1) * w, M[c], w, label=lab)
    plt.xticks(x, [n.replace(" (", "\n(") for n in M.Model], fontsize=6); plt.ylabel("Joules per passing solution")
    plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(os.path.join(outdir, "fig_jpp.pdf")); plt.close()
    plt.figure(figsize=(3.4, 2.7))
    for nm, g in T.groupby("name"):
        pts = [(g.E1.sum(), g.s1.sum()), (g.resample2_E.sum(), g.resample2_s.sum()), (g.resample3_E.sum(), g.resample3_s.sum())]
        plt.plot([p[0] / 1e3 for p in pts], [100 * p[1] / len(g) for p in pts], "o-", label=nm + " resample")
        pf = [(g.E1.sum(), g.s1.sum()), (g.repair2_E.sum(), g.repair2_s.sum()), (g.repair3_E.sum(), g.repair3_s.sum())]
        plt.plot([p[0] / 1e3 for p in pf], [100 * p[1] / len(g) for p in pf], "x--", label=nm + " repair")
    if casc:
        plt.scatter([C.jpp.iloc[-1] * C.solved.iloc[-1] / 1e3], [100 * C.solved.iloc[-1] / C.n.iloc[-1]], marker="*", s=80, c="k", label="cascade", zorder=5)
    plt.xlabel("Total energy for the benchmark (kJ)"); plt.ylabel("Tasks solved (%)"); plt.legend(fontsize=5)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "fig_frontier.pdf")); plt.close()
    # ---- carbon (optional) ----
    if intensity:
        kwh = lambda J: J / 3.6e6 * pue
        print(f"\nCarbon @ {intensity} gCO2e/kWh, PUE {pue}: 1000 J = {kwh(1000)*intensity:.4f} gCO2e")
    pd.set_option("display.width", 200)
    print(M.round(1).to_string(index=False))
    if casc: print("\n", C.round(1).to_string(index=False))
    return M, (C if casc else None)

if __name__ == "__main__":
    import sys; run(sys.argv[1], sys.argv[2], 450, 1.2)
