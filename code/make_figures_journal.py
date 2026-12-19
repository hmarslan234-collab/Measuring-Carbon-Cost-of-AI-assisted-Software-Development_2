from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
"""Figures for the journal manuscript, drawn from the aggregate numbers printed by analyze_v3.py / extended_analysis.py."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "journal"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9,
                     "axes.linewidth": 0.7, "savefig.dpi": 300})
C1, C2, C3, G, R = "#4c72b0", "#dd8452", "#55a868", "#2e8b57", "#c0392b"
def save(n): plt.savefig(f"{OUT}/{n}.png", bbox_inches="tight", pad_inches=0.04); plt.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight", pad_inches=0.04); plt.close()


# ---------------- Fig 1: overview (three lanes) ----------------

def fig1(path_png, path_pdf=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 68); ax.axis("off")
    def lane(x0, y0, w, h, fc, title):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.8", fc=fc, ec="#b0b0b0", lw=0.6))
        ax.text(x0 + w / 2, y0 + h - 2.2, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#333333")
    def box(cx, cy, w, h, txt, fc="white", ec="#333333", fs=7.6):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.8, zorder=3))
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=fs, linespacing=1.25, zorder=4)
    def arr(p0, p1, ls="-", color="#222222", rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.9, ls=ls, color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))
    lane(5, 12, 31, 55, "#e7f2e3", "1  Generation loop")
    lane(39, 12, 29, 55, "#fdeedc", "2  Energy measurement")
    lane(71, 1.5, 28, 65.5, "#e5edf8", "3  Analysis and optimization")
    X1, X2 = 20.5, 53.5; W1, W2, H = 25, 24, 9
    box(X1, 56, W1, H, "Benchmark task\nHumanEval+ or MBPP+")
    box(X1, 43.5, W1, H, "Prompt builder\nfirst, resample, or repair")
    box(X1, 31, W1, H, "LLM generation\n0.5B to 3B code models\nTesla T4 GPU", fc="#cfe8c8")
    box(X1, 18.5, W1, H, "Test oracle\nEvalPlus base and\nextended tests")
    for a, b in [(56, 43.5), (43.5, 31), (31, 18.5)]: arr((X1, a - H / 2), (X1, b + H / 2))
    ax.plot([X1 - W1 / 2, 7.2, 7.2], [18.5, 18.5, 43.5], color="#222222", lw=0.9, zorder=2); arr((7.2, 43.5), (X1 - W1 / 2, 43.5))
    ax.text(2.6, 31, "failed test: retry, repair, or escalate", rotation=90, ha="center", va="center", fontsize=6.9, style="italic", color="#444444")
    box(X2, 31, W2, H, "NVML energy counter\nread before and after", fc="#fbd9b0")
    box(X2, 18.5, W2, H, r"Idle-power correction" + "\n" + r"$E = E_{gross} - P_{idle}\,\Delta t$", fc="#fbd9b0")
    arr((X1 + W1 / 2, 31), (X2 - W2 / 2, 31), ls="--"); arr((X2, 31 - H / 2), (X2, 18.5 + H / 2))
    ax.text(X2, 51.5, "Only the generation step is metered;\nmodel loading and warm-up are\nexcluded (Eq. 1)", ha="center", va="center", fontsize=7.0, style="italic", color="#444444")
    box(36, 5.7, 56, 7.6, "Per-attempt log\nmodel, task, policy, attempt, energy (J), tokens, pass or fail", fc="#eeeeee", fs=7.4)
    arr((X1, 18.5 - H / 2), (X1, 5.7 + 3.8)); arr((X2, 18.5 - H / 2), (X2, 5.7 + 3.8))
    ax.add_patch(FancyBboxPatch((73, 4), 24, 54, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#333333", lw=0.8, zorder=3))
    ax.text(74.5, 55.5, "Metrics", fontsize=8, fontweight="bold", va="top", zorder=4)
    ax.text(74.5, 52.0, "\u2022 joules per passing\n   solution (JPP)\n\u2022 retry tax and multiple\n\u2022 energy model of an\n   attempt", fontsize=7.3, va="top", linespacing=1.3, zorder=4)
    ax.text(74.5, 36.5, "Optimization", fontsize=8, fontweight="bold", va="top", zorder=4)
    ax.text(74.5, 33.0, "\u2022 exact cascade condition\n\u2022 ordering by JPP\n\u2022 exhaustive search and\n   Pareto frontier\n\u2022 cross-validated design\n\u2022 carbon-aware placement", fontsize=7.3, va="top", linespacing=1.3, zorder=4)
    ax.text(74.5, 17.6, "Design output", fontsize=8, fontweight="bold", va="top", zorder=4)
    ax.text(74.5, 14.3, "energy- and carbon-optimal\ncascade for a target\nsolve rate", fontsize=7.3, va="top", linespacing=1.3, zorder=4)
    arr((64, 5.7), (73, 5.7))
    plt.savefig(path_png, bbox_inches="tight", pad_inches=0.05)
    if path_pdf: plt.savefig(path_pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close()

# ---------------- Fig 2: JPP by policy ----------------
JPP = {"HumanEval+": {"models": ["Qwen-0.5B", "DS-1.3B", "Qwen-1.5B", "Qwen-3B"], "single": [154.5, 341.1, 348.8, 423.6],
                      "resample": [270.0, 495.9, 511.4, 567.8], "repair": [330.7, 645.0, 631.1, 632.9]},
       "MBPP+": {"models": ["Qwen-0.5B", "Qwen-1.5B", "Qwen-3B"], "single": [110.0, 173.1, 401.5],
                 "resample": [201.3, 329.5, 600.4], "repair": [258.8, 394.6, 779.3]}}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [4, 3]}, sharey=True)
w = 0.26
for ax, (bm, d) in zip(axes, JPP.items()):
    x = np.arange(len(d["models"]))
    for j, (k, lab, col) in enumerate([("single", "Single-shot", C1), ("resample", "Resample, 3 attempts", C2), ("repair", "Repair, 3 attempts", C3)]):
        b = ax.bar(x + (j - 1) * w, d[k], w, color=col, edgecolor="black", lw=0.4, label=lab)
        for r, v in zip(b, d[k]): ax.text(r.get_x() + r.get_width() / 2, v + 12, f"{v:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(d["models"], fontsize=8); ax.set_title(bm, fontsize=9); ax.set_ylim(0, 900)
axes[0].set_ylabel("Joules per passing solution"); axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
plt.tight_layout(); save("fig2_jpp")

# ---------------- Fig 3: break-even map ----------------
P = [("Q0.5 to DS", 0.436, 0.552, -11.1, "o"), ("Q0.5 to Q1.5", 0.410, 0.552, -12.6, "o"), ("Q0.5 to Q3", 0.284, 0.552, -23.7, "o"),
     ("DS to Q1.5", 0.921, 0.595, 30.5, "o"), ("DS to Q3", 0.639, 0.595, 4.1, "o"), ("Q1.5 to Q3", 0.730, 0.675, 5.2, "o"),
     ("Q0.5 to Q1.5", 0.614, 0.467, 11.45, "s"), ("Q0.5 to Q3", 0.252, 0.467, -18.1, "s"), ("Q1.5 to Q3", 0.473, 0.620, -13.8, "s")]
fig, (ax, kx) = plt.subplots(1, 2, figsize=(7.0, 3.9), gridspec_kw={"width_ratios": [3.3, 1.7]})
xs = np.linspace(0, 1, 50); ax.plot(xs, xs, color="black", lw=0.8); ax.fill_between(xs, xs, 1, color=G, alpha=0.07); ax.fill_between(xs, 0, xs, color=R, alpha=0.07)
ax.text(0.13, 0.95, "cascade saves energy", fontsize=8, color=G, va="top"); ax.text(0.60, 0.28, "cascade costs more", fontsize=8, color=R)
nudge = {1: (5, 6), 2: (-12, -14), 3: (-9, 5)}
for n, (lab, th, p, dE, mk) in enumerate(P, 1):
    col = G if dE < 0 else R
    ax.scatter([th], [p], marker=mk, s=44, color=col, edgecolor="black", lw=0.5, zorder=3)
    dx, dy = nudge.get(n, (6, 4)); ax.annotate(str(n), (th, p), xytext=(dx, dy), textcoords="offset points", fontsize=8, fontweight="bold")
ax.scatter([], [], marker="o", color="white", edgecolor="black", label="HumanEval+"); ax.scatter([], [], marker="s", color="white", edgecolor="black", label="MBPP+")
ax.set_xlim(0.1, 1.02); ax.set_ylim(0.2, 1.0); ax.set_xlabel("Break-even threshold  E_S / E_L|S-solved"); ax.set_ylabel("Pass rate of the small model, p_S")
ax.legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.03))
kx.axis("off"); kx.text(0.0, 1.0, "Cascade (energy change per task)", fontsize=8, fontweight="bold", va="top")
for n, (lab, th, p, dE, mk) in enumerate(P, 1):
    bm = "HumanEval+" if mk == "o" else "MBPP+"
    kx.text(0.0, 0.93 - (n - 1) * 0.088, f"{n}  {lab}  ({dE:+.0f}%)", fontsize=7.8, va="top", color=G if dE < 0 else R)
kx.text(0.0, 0.93 - 9 * 0.088 - 0.02, "1 to 6: HumanEval+\n7 to 9: MBPP+\nQ = Qwen2.5-Coder, DS = DeepSeek-Coder", fontsize=7, va="top", color="gray")
plt.tight_layout(); save("fig3_breakeven")

# ---------------- Fig 4: energy-accuracy frontier (exact Pareto frontier from exhaustive search) ----------------
def panel(ax, singles, resamp, casc, title, star, ylim, frontier):
    for k, (e, a) in singles.items(): ax.scatter(e, a, c=C1, s=30, zorder=3, edgecolor="black", lw=0.4); ax.annotate(k, (e, a), xytext=(5, -4), textcoords="offset points", fontsize=6.5, color=C1)
    for k, (e, a) in resamp.items():
        ax.scatter(e, a, marker="^", c=C2, s=34, zorder=3, edgecolor="black", lw=0.4); ax.plot([singles[k][0], e], [singles[k][1], a], "--", c=C2, lw=0.7, zorder=2)
    for k, (e, a) in casc.items(): ax.scatter(e, a, marker="*", c=G, s=70 if k != star else 140, zorder=4, edgecolor="black", lw=0.4)
    fe, fa = zip(*frontier); ax.step(fe, fa, where="post", c="gray", lw=0.9, zorder=1)
    ax.annotate(star, casc[star], xytext=(-9, -15), textcoords="offset points", fontsize=6.5, color=G, ha="right"); ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=9); ax.set_xlabel("Total benchmark energy (kJ)")
HE_s = {"Q0.5": (13.9, 55.2), "DS": (33.1, 59.5), "Q1.5": (38.4, 67.5), "Q3": (55.5, 80.4)}
HE_r = {"Q0.5": (28.4, 64.4), "DS": (58.5, 72.4), "Q1.5": (63.4, 76.1), "Q3": (79.5, 85.9)}
HE_c = {"Q0.5→DS": (29.4, 72.4), "Q0.5→Q1.5": (33.5, 74.2), "Q0.5→Q3": (42.3, 83.4), "Q0.5→DS→Q1.5": (41.3, 79.1), "Q0.5→DS→Q3": (46.7, 87.7),
        "DS→Q1.5": (50.1, 75.5), "DS→Q3": (57.8, 85.9), "Q1.5→Q3": (58.4, 85.3), "Q0.5→DS→Q1.5→Q3": (55.4, 88.9), "Q0.5→DS→Q3→Q1.5 (optimal)": (52.05, 88.96)}
HE_f = [(13.9, 55.2), (28.35, 64.4), (29.4, 72.4), (33.55, 74.2), (41.34, 79.1), (42.33, 83.4), (46.73, 87.7), (52.05, 89.0), (80, 89.0)]
MB_s = {"Q0.5": (7.7, 46.7), "Q1.5": (16.1, 62.0), "Q3": (36.1, 60.0)}
MB_r = {"Q0.5": (16.9, 56.0), "Q1.5": (33.9, 68.7), "Q3": (63.6, 70.7)}
MB_c = {"Q0.5→Q1.5": (17.9, 64.7), "Q0.5→Q3": (29.6, 65.3), "Q1.5→Q3": (31.1, 68.0), "Q0.5→Q1.5→Q3": (32.1, 70.0)}
MB_f = [(7.7, 46.7), (16.1, 62.0), (17.95, 64.7), (29.59, 65.3), (31.14, 68.0), (32.14, 70.0), (63.65, 70.7)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
panel(axes[0], HE_s, HE_r, HE_c, "HumanEval+ (163 tasks)", "Q0.5→DS→Q3→Q1.5 (optimal)", (52, 93), HE_f)
panel(axes[1], MB_s, MB_r, MB_c, "MBPP+ (150 tasks)", "Q0.5→Q1.5→Q3", (43, 75), MB_f)
axes[0].set_ylabel("Tasks solved (%)")
h = [plt.Line2D([], [], marker="o", ls="", c=C1, mec="black", label="single model, one attempt"), plt.Line2D([], [], marker="^", ls="--", c=C2, mec="black", label="same model, up to 3 attempts (resample)"),
     plt.Line2D([], [], marker="*", ls="", c=G, mec="black", ms=9, label="cascade (small to large on failure)"), plt.Line2D([], [], c="gray", label="Pareto frontier of all 64 / 15 cascades and retry policies")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
plt.tight_layout(); save("fig4_frontier")
fig1(f"{OUT}/fig1_pipeline.png", f"{OUT}/fig1_pipeline.pdf")
print("ok")
