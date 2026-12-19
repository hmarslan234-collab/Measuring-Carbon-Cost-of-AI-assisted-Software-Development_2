"""Repeatability of energy readings: the same HumanEval+ tasks, greedy decoding, several repeats (needs an NVIDIA GPU).
Example: python code/run_noise_study.py --models Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-3B-Instruct --out data/results_noise.csv"""
import argparse, os, sys, time, gc
import pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__)); import exp
ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", default="data/results_noise.csv")
ap.add_argument("--ntasks", type=int, default=30); ap.add_argument("--reps", type=int, default=4); a = ap.parse_args()
P = exp.load(); ids = [i for i in P if i not in exp.EXCLUDE][: a.ntasks]
done = set(pd.read_csv(a.out).model) if os.path.exists(a.out) else set(); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for model in a.models:
    if model in done: continue
    g = exp.HFGenerator(model, "fp16", max_new_tokens=768); session = time.strftime("%Y%m%d-%H%M"); rows = []
    for rep in range(a.reps):
        for tid in ids:
            r = g.generate([{"role": "user", "content": exp.first_prompt(P[tid])}], sample=False, seed=0)
            rows.append(dict(model=model, session=session, rep=rep, task_id=tid, energy_j=r["energy_j"], seconds=r["seconds"], out_tokens=r["out_tokens"], idle_w=g.idle_w))
    pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    del g; gc.collect(); torch.cuda.empty_cache()
d = pd.read_csv(a.out)
for m, g in d.groupby("model"):
    tot = g.groupby("rep").energy_j.sum(); per = g.groupby("task_id").energy_j.agg(["mean", "std"]); cv = per["std"] / per["mean"]; tok = g.groupby("task_id").out_tokens.nunique()
    print(f"{m.split('/')[-1]}: CV of total {100 * tot.std() / tot.mean():.1f}% | median per-task CV {100 * cv.median():.1f}% (P90 {100 * cv.quantile(.9):.1f}%) | identical token counts {100 * (tok == 1).mean():.0f}%")
