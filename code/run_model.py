"""Run the full experiment for one model on HumanEval+ (163 tasks). Resumable.
Needs an NVIDIA GPU (NVML energy counter). Example:
  python code/run_model.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out data/results_v3.csv
Note: the paper's data were produced with a 384-token limit first, then all attempts of the tasks that hit the limit
were re-run with 768. A fresh run with --cap 768 gives the same outputs for tasks that never reach 384 tokens
(decoding is seeded), up to GPU nondeterminism."""
import argparse, os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import exp

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--precision", default="fp16", choices=["fp16", "int4"])
ap.add_argument("--out", default="data/results_v3.csv")
ap.add_argument("--limit", type=int, default=163)
ap.add_argument("--cap", type=int, default=768, help="max new tokens per attempt")
ap.add_argument("--idle-seconds", type=int, default=20)
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

g = exp.HFGenerator(a.model, a.precision, max_new_tokens=a.cap, idle_seconds=a.idle_seconds)
t0 = time.time(); exp.run_config(g, a.model, a.precision, a.out, limit=a.limit)
print(f"run took {(time.time() - t0) / 60:.1f} min")
d = pd.read_csv(a.out); d = d[(d.model == a.model) & (d.precision == a.precision)]
f1 = d[d.policy == "first"]; n = d.task_id.nunique()
print(f"tasks finished: {n}; single-shot {f1.passed.sum()}/{n} solved ({100 * f1.passed.mean():.1f}%), "
      f"{f1.energy_j.sum() / max(f1.passed.sum(), 1):.0f} J per solution")
