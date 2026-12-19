"""Regenerates the paper figures from the final aggregate numbers (results/paper_numbers.json).
Usage: python code/make_figures.py   (writes PNG + PDF into figures/)"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(__file__), "..")
N = json.load(open(os.path.join(ROOT, "results", "paper_numbers.json")))
OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "savefig.dpi": 300})
C1, C2, C3 = "#4c72b0", "#dd8452", "#55a868"

def save(name):
    plt.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03); plt.close()

# ---- Fig 1: pipeline (vertical flow, two lanes) ----
fig, ax = plt.subplots(figsize=(3.45, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 10.6); ax.axis("off")
def box(cx, cy, w, h, t, fc="#f4f4f4", bold_first=True):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec="black", lw=0.7))
    ax.text(cx, cy, t, ha="center", va="center", fontsize=6.8, linespacing=1.15)
def arr(x0, y0, x1, y1, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, ls=ls, color="black",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
LX, LW = 3.55, 4.5          # left lane (generation loop)
RX, RW = 8.15, 3.5          # right lane (energy measurement)
H = 1.35
ys = {"task": 9.55, "prompt": 7.85, "llm": 6.15, "test": 4.45}
box(LX, ys["task"], LW, H, "(1) Benchmark task\nHumanEval+ or MBPP+")
box(LX, ys["prompt"], LW, H, "(2) Prompt builder\nfirst, resample, or repair")
box(LX, ys["llm"], LW, H, "(3) LLM generation\nopen code model, T4 GPU", "#dff0d8")
box(LX, ys["test"], LW, H, "(4) Test run\nbase and extended tests")
box(RX, ys["llm"], RW, H, "NVML energy counter\nread before and after", "#fbe3c8")
box(RX, ys["test"], RW, H, "Idle-power correction\nEq. (1)", "#fbe3c8")
box(5.6, 2.65, 8.6, 1.15, "(5) Per-attempt log: energy, tokens, pass or fail")
box(5.6, 0.85, 8.6, 1.15, "(6) JPP, retry tax, cascade design", "#dde8f5")
for a, b in [("task", "prompt"), ("prompt", "llm"), ("llm", "test")]:
    arr(LX, ys[a] - H / 2, LX, ys[b] + H / 2)
arr(LX + LW / 2, ys["llm"], RX - RW / 2, ys["llm"], ls="--")            # LLM -> counter
arr(RX, ys["llm"] - H / 2, RX, ys["test"] + H / 2)                         # counter -> idle correction
arr(LX, ys["test"] - H / 2, LX, 2.65 + 0.575)                              # test -> log
arr(RX, ys["test"] - H / 2, RX, 2.65 + 0.575)                              # energy -> log
arr(5.6, 2.65 - 0.575, 5.6, 0.85 + 0.575)                                  # log -> metrics
# retry loop on the left
ax.plot([LX - LW / 2, 0.75, 0.75], [ys["test"], ys["test"], ys["prompt"]], color="black", lw=0.8)
arr(0.75, ys["prompt"], LX - LW / 2, ys["prompt"])
ax.text(0.28, (ys["test"] + ys["prompt"]) / 2, "failed test: retry or repair (up to 3 attempts)", rotation=90, ha="center", va="center", fontsize=6, style="italic")
save("fig1_pipeline")

# ---- Fig 2: JPP by policy ----
import numpy as np
models = ["1.5B", "3B"]; w = 0.26; x = np.arange(2)
fig, ax = plt.subplots(figsize=(3.3, 2.2))
for j, (key, lab, col) in enumerate([("single", "Single-shot", C1), ("resample", "Resample (k=3)", C2), ("repair", "Repair (k=3)", C3)]):
    vals = [N["jpp"][m][key] for m in models]
    b = ax.bar(x + (j - 1) * w, vals, w, label=lab, color=col, edgecolor="black", lw=0.4)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v + 8, f"{v:.0f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([f"Qwen2.5-Coder-{m}" for m in models]); ax.set_ylabel("Joules per passing solution")
ax.set_ylim(0, 900); ax.legend(frameon=False, fontsize=6.5, loc="upper left"); save("fig2_jpp")

# ---- Fig 3: independence bound vs observed ----
fig, ax = plt.subplots(figsize=(3.3, 2.2)); w = 0.26
series = [("Single-shot (observed)", "single", C1), ("Up to 3 attempts, independence bound", "bound", "#bbbbbb"), ("Up to 3 attempts, observed", "observed", C2)]
for j, (lab, key, col) in enumerate(series):
    vals = [N["solved_share"][m][key] for m in models]
    b = ax.bar(x + (j - 1) * w, vals, w, label=lab, color=col, edgecolor="black", lw=0.4)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([f"Qwen2.5-Coder-{m}" for m in models]); ax.set_ylabel("Tasks solved (%)")
ax.set_ylim(0, 160); ax.legend(frameon=False, fontsize=6, loc="upper left"); save("fig3_independence")

# ---- Fig 4: energy vs solved ----
fig, ax = plt.subplots(figsize=(3.3, 2.4))
for m, col in [("1.5B", C1), ("3B", C2)]:
    p = N["frontier"][m]
    ax.plot([p["single"][0], p["resample"][0]], [p["single"][1], p["resample"][1]], "o-", color=col, ms=3.5, lw=1, label=f"{m} resample (1 to 3 attempts)")
    ax.plot([p["single"][0], p["repair"][0]], [p["single"][1], p["repair"][1]], "x--", color=col, ms=4, lw=1, label=f"{m} repair (1 to 3 attempts)")
c = N["frontier"]["cascade"]; ax.scatter([c[0]], [c[1]], marker="*", s=70, c="black", zorder=5, label="Cascade 1.5B to 3B")
ax.set_xlabel("Total benchmark energy (kJ)"); ax.set_ylabel("Tasks solved (%)"); ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.set_ylim(62, 92); save("fig4_frontier")
print("figures written to", OUT)
