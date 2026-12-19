"""Run one model on the seeded 150-task MBPP+ subset (resumable). Needs an NVIDIA GPU.
Example: python code/run_mbpp.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out data/results_mbpp.csv"""
import argparse, os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import exp, exp_mbpp
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--precision", default="fp16", choices=["fp16", "int4"])
ap.add_argument("--out", default="data/results_mbpp.csv"); ap.add_argument("--limit", type=int, default=150)
ap.add_argument("--cap", type=int, default=768); ap.add_argument("--idle-seconds", type=int, default=20)
a = ap.parse_args(); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
g = exp.HFGenerator(a.model, a.precision, max_new_tokens=a.cap, idle_seconds=a.idle_seconds)
t0 = time.time(); exp_mbpp.run_config(g, a.model, a.precision, a.out, limit=a.limit)
d = pd.read_csv(a.out); d = d[(d.model == a.model) & (d.precision == a.precision)]; f1 = d[d.policy == "first"]
print(f"run took {(time.time() - t0) / 60:.1f} min; tasks {d.task_id.nunique()}; single-shot {100 * f1.passed.mean():.1f}%, {f1.energy_j.sum() / max(f1.passed.sum(), 1):.0f} J per solution")
