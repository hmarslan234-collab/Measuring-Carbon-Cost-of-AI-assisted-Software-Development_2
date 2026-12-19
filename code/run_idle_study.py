"""Idle power before and after generation, with temperature, clock and performance state (needs an NVIDIA GPU).
Example: python code/run_idle_study.py --models Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct --out data/results_idle.csv"""
import argparse, os, sys, time, gc
import pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__)); import exp
ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", default="data/results_idle.csv"); a = ap.parse_args()
BASE_W, BASE_S, POST_W, POST_S = 6, 30, 4, 15
def probe(g, seconds):
    nv, h = g.nv, g.h; e0, t0 = g._mj(), time.time(); time.sleep(seconds); w = (g._mj() - e0) / 1000 / (time.time() - t0)
    def safe(f):
        try: return f()
        except Exception: return None
    return dict(watts=w, temp_c=safe(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)), sm_mhz=safe(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)), pstate=safe(lambda: nv.nvmlDeviceGetPerformanceState(h)))
P = exp.load(); ids = [i for i in P if i not in exp.EXCLUDE][:5]; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
done = set(pd.read_csv(a.out).model) if os.path.exists(a.out) else set()
for model in a.models:
    if model in done: continue
    g = exp.HFGenerator(model, "fp16", max_new_tokens=768, idle_seconds=1); rows = []; session = time.strftime("%Y%m%d-%H%M")
    for k in range(BASE_W): rows.append(dict(model=model, session=session, phase="idle_before", window=k, **probe(g, BASE_S)))
    for tid in ids: g.generate([{"role": "user", "content": exp.first_prompt(P[tid])}], sample=False, seed=0)
    for k in range(POST_W): rows.append(dict(model=model, session=session, phase="idle_after", window=k, **probe(g, POST_S)))
    pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    del g; gc.collect(); torch.cuda.empty_cache()
